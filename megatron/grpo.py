# CE + GRPO continued pretraining for GPT-NeoX v1.0 (see GRPO_DESIGN.md).
#
# One optimizer step of a GRPO run:
#   1. read this step's CE micro-batches from the normal data loader (unchanged data order),
#   2. cut prompts / true continuations from those samples (grpo_split 'chunks': several short
#      (prompt, truth) pairs per sample, reward = best of several generated windows, see grpo_windows),
#   3. copy the live NeoX weights into an HF GPTNeoX copy and sample G continuations per prompt
#      (HF generate: KV cache; GPT-NeoX v1.0's flash path cannot decode with a cache),
#   4. reward = cosine(encoder(sample), encoder(true continuation)), group-normalized advantages,
#   5. pack GRPO micro-batches; train_batch runs CE + GRPO micro-batches -> one gradient -> one update.
# The loss itself is computed in `combined_loss` (called by the pipeline engine for every micro-batch).

import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from megatron import mpu, print_rank_0

EOD_ID = 0

ENCODERS = {
    # name: (HF repo, max input length in the encoder's own tokens)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 256),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", 384),
}

# Label-tuple layout of a GRPO micro-batch (all tensors; see get_batch_pipe):
#   (labels, grpo_mask, grpo_adv[, grpo_ref])
GRPO_KEYS = ("grpo_mask", "grpo_adv", "grpo_ref")


# =========================================================================== loss
class _Stats:
    """Per-rank accumulators filled by combined_loss during train_batch (read by GRPOHelper)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ce_sum, self.ce_n = 0.0, 0
        self.grpo_sum, self.grpo_n = 0.0, 0
        self.kl_sum, self.kl_n = 0.0, 0
        self.nll_sum, self.nll_n = 0.0, 0
        # sampler/trainer mismatch: worst sampled token under the NeoX policy
        self.n_low, self.n_tok, self.d_max = 0, 0, 0.0
        self.nll_max, self.ref_at_max, self.tok_at_max, self.pos_at_max = 0.0, 0.0, -1, -1


STATS = _Stats()


def combined_loss(output, labels, _fp16=False, neox_args=None, _unscaled=False):
    """loss_fn of GPT2ModelPipe.

    2-element labels (labels, loss_mask) -> the original cross_entropy, unchanged.
    GRPO labels (labels, mask, adv[, ref]) -> GRPO term (mu=1, clipped ratio, optional KL) * scale.
    """
    from megatron.model.gpt2_model import cross_entropy

    if len(labels) == 2:
        loss = cross_entropy(output, labels, _fp16=_fp16)
        if neox_args is not None and neox_args.grpo_enabled:
            STATS.ce_sum += float(loss.detach())
            STATS.ce_n += 1
        return loss

    a = neox_args
    tgt, mask, adv = labels[0], labels[1].float(), labels[2].float()
    ref = labels[3] if len(labels) > 3 else None
    # rows may train different numbers of tokens (grpo_windows), but all start at the same position
    first = int(mask[0].nonzero()[0])  # label index of the first generated token

    # full-vocab log-probs at the generated positions (needed only for KL type 'full'; the generated tokens are
    # the last ref.shape[1] positions); computed before vocab_parallel_cross_entropy, which modifies its input in place.
    logq_full = None
    if a.grpo_kl_beta > 0 and a.grpo_kl_type == "full":
        logq_full = F.log_softmax(output[:, -ref.shape[1]:, :].float(), dim=-1)

    logits = output.float()
    if logits.data_ptr() == output.data_ptr():
        logits = logits.clone()  # never let the in-place CE kernel touch `output`
    logp = -mpu.vocab_parallel_cross_entropy(logits.contiguous(), tgt)  # [rows, s]

    # mu = 1: pi_old == pi_theta (detached) -> ratio == 1 in value, gradient = A * grad(logp)
    ratio = torch.exp(logp - logp.detach())
    A = adv.view(-1, 1)
    surr = torch.min(ratio * A, ratio.clamp(1.0 - a.grpo_clip_eps, 1.0 + a.grpo_clip_eps) * A)
    per_tok = -surr

    kl_tok = None
    if ref is not None:
        if a.grpo_kl_type == "full" and ref.dim() == 3:
            logp_ref = ref.float()  # [rows, L, V] reference log-probs at generated positions
            kl_gen = (logp_ref.exp() * (logp_ref - logq_full)).sum(-1)  # [rows, L]
            kl_tok = torch.zeros_like(logp)
            kl_tok[:, -kl_gen.shape[1]:] = kl_gen
        else:
            # log(pi_ref / pi_theta) at sampled tokens; 0 on prompt positions (ref holds no value there,
            # and exp() of a large -logp would overflow to inf, and inf * mask 0 = NaN)
            d = (ref.float() - logp) * mask
            kl_tok = torch.exp(d) - d - 1.0
        if a.grpo_kl_beta > 0:
            per_tok = per_tok + a.grpo_kl_beta * kl_tok

    if a.grpo_norm == "fixed":
        per_seq = (per_tok * mask).sum(1) / float(a.grpo_norm_len)  # every trained token weighs A / grpo_norm_len
    else:
        per_seq = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1.0)  # per-sample mean: weight A / its length
    grpo = per_seq.mean()

    # DeepSpeed divides every micro-batch loss by the configured gradient_accumulation_steps (C1).
    # Scale so the m GRPO micro-batches together contribute grpo_weight * mean(GRPO).
    scale = a.grpo_weight * a.gradient_accumulation_steps / max(a.grpo_microbatches, 1)

    with torch.no_grad():
        STATS.grpo_sum += float(grpo)
        STATS.grpo_n += 1
        STATS.nll_sum += float(((-logp) * mask).sum() / mask.sum())
        STATS.nll_n += 1
        if kl_tok is not None:
            STATS.kl_sum += float((kl_tok * mask).sum() / mask.sum())
            STATS.kl_n += 1
        nll_tok = (-logp) * mask  # 0 on prompt positions
        STATS.n_low += int((nll_tok > 20.0).sum())
        STATS.n_tok += int(mask.sum())
        j = int(nll_tok.argmax())  # flat index
        if float(nll_tok.view(-1)[j]) > STATS.nll_max:
            STATS.nll_max = float(nll_tok.view(-1)[j])
            STATS.ref_at_max = float(ref.float().view(-1)[j]) if ref is not None else 0.0
            STATS.tok_at_max = int(tgt.reshape(-1)[j])
            STATS.pos_at_max = j % mask.shape[1] - first  # 0 = first generated token
        if ref is not None:
            STATS.d_max = max(STATS.d_max, float(((ref.float() - logp) * mask).max()))
    return grpo if _unscaled else grpo * scale


# =========================================================================== text metrics
def _to_text(tok, ids, eod_mode):
    ids = [int(x) for x in ids]
    if eod_mode == "keep":
        return tok.decode(ids)
    segs, cur = [], []
    for t in ids:
        if t == EOD_ID:
            segs.append(cur)
            cur = []
        else:
            cur.append(t)
    segs.append(cur)
    sep = "\n" if eod_mode == "newline" else " "
    return sep.join(tok.decode(s) for s in segs if s).strip()


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _rouge_l(h, r):
    l = _lcs(h, r)
    return 0.0 if l == 0 else 2 * (l / len(h)) * (l / len(r)) / ((l / len(h)) + (l / len(r)))


def _unigram_f1(a, b):
    m = sum((Counter(a) & Counter(b)).values())
    if m == 0:
        return 0.0
    p, r = m / len(a), m / len(b)
    return 2 * p * r / (p + r)


def _bleu4(h, r):
    if not h or not r:
        return 0.0
    lp = 0.0
    for n in range(1, 5):
        hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        lp += math.log((sum((hc & rc).values()) + 1) / (max(len(h) - n + 1, 0) + 1)) / 4
    bp = 1.0 if len(h) > len(r) else math.exp(1 - len(r) / len(h))
    return bp * math.exp(lp)


def _distinct(ids, n):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def _repeat4(ids):
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1.0 - len(set(grams)) / max(len(grams), 1)


# =========================================================================== encoders
class RewardEncoder:
    def __init__(self, name, device, ref_lm=None, data_bin=None, L=None, n_center=256, seed=0):
        self.name = name
        self.device = device
        if name == "pythia_ref":
            assert ref_lm is not None, "pythia_ref needs the reference model"
            self.lm = ref_lm
            self.center = None
            if data_bin is not None and n_center > 0:
                data = np.memmap(data_bin, dtype=np.uint16, mode="r")
                rng = np.random.default_rng(seed)
                starts = rng.integers(0, len(data) - L, size=n_center)
                self.center = self._means([data[s:s + L].astype(np.int64) for s in starts]).mean(0)
        else:
            from transformers import AutoModel, AutoTokenizer

            repo, self.max_len = ENCODERS[name]
            self.tok = AutoTokenizer.from_pretrained(repo)
            self.model = AutoModel.from_pretrained(repo).to(device).eval()
            for p in self.model.parameters():
                p.requires_grad = False

    @torch.no_grad()
    def _means(self, id_lists, bs=32):
        out = []
        for i in range(0, len(id_lists), bs):
            batch = id_lists[i:i + bs]
            n_tok = [len(x) for x in batch]
            if min(n_tok) == max(n_tok):
                x = torch.tensor(np.stack(batch), dtype=torch.long, device=self.device)
                out.append(self.lm.gpt_neox(x).last_hidden_state.float().mean(1))
                continue
            # different lengths (grpo_stop_at_eod): pad at the end (causal, so earlier positions never see the
            # padding) and average each sample over its own tokens only
            m = max(n_tok)
            x = torch.tensor(np.stack([np.pad(np.asarray(s), (0, m - len(s)), constant_values=EOD_ID) for s in batch]),
                             dtype=torch.long, device=self.device)
            ln = torch.tensor(n_tok, device=self.device)
            keep = (torch.arange(m, device=self.device)[None, :] < ln[:, None]).float().unsqueeze(-1)
            h = self.lm.gpt_neox(x).last_hidden_state.float()
            out.append((h * keep).sum(1) / ln[:, None].float())
        return torch.cat(out)

    @torch.no_grad()
    def embed(self, texts=None, ids=None, bs=64):
        """Returns (normalized embeddings [n, d] on device, number of truncated inputs)."""
        if self.name == "pythia_ref":
            m = self._means(ids)
            if self.center is not None:
                m = m - self.center
            return F.normalize(m, dim=-1), 0
        out, n_trunc = [], 0
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            n_trunc += sum(len(x) > self.max_len for x in self.tok(batch, add_special_tokens=True)["input_ids"])
            t = self.tok(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
            h = self.model(**t).last_hidden_state.float()
            msk = t["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((h * msk).sum(1) / msk.sum(1).clamp(min=1e-9), dim=-1))
        return torch.cat(out), n_trunc


# =========================================================================== helper
class GRPOHelper:
    def __init__(self, neox_args, model):
        from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

        a = neox_args
        self.a = a
        assert a.is_pipe_parallel and a.pipe_parallel_size == 1, "GRPO assumes pipe-parallel-size 1"
        assert a.model_parallel_size == 1, "GRPO assumes model-parallel-size 1"
        assert a.no_weight_tying, "weight sync assumes untied embeddings (Pythia)"
        assert a.grpo_hf_dir, "set grpo_hf_dir (HF config + tokenizer dir, e.g. hf-eleuther-143000)"
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.rank = mpu.get_data_parallel_rank()
        self.dtype = torch.float16 if a.grpo_rollout_dtype == "fp16" else torch.float32

        # P = prompt length, T = true-continuation length, L = generated length,
        # windows = generated prefixes scored against the truth (reward = best window)
        S = a.seq_length + 1
        self.S = S
        self.chunks = a.grpo_split == "chunks"
        if self.chunks:
            self.P, self.T = a.grpo_prompt_len, a.grpo_truth_len
            self.windows = sorted(set(a.grpo_windows or [self.T]))
            self.L = max(self.windows)
            assert min(self.windows) >= a.grpo_min_gen_len, f"window {min(self.windows)} < grpo_min_gen_len"
            assert self.P >= 1 and self.P + self.T <= S and self.P + self.L <= S
            self.n_chunks = S // (self.P + self.T)  # non-overlapping (prompt, truth) pairs per sample
            assert not (a.grpo_pad_rows and a.grpo_kl_beta > 0 and a.grpo_kl_type == "full"), \
                "full KL assumes the generated tokens are the last positions of a row (no padding)"
        else:
            if a.grpo_split == "encoder":
                self.L = a.grpo_gen_len
            else:
                self.L = int(round((1.0 - a.grpo_prompt_frac) * S))
            assert self.L >= a.grpo_min_gen_len, f"L={self.L} < grpo_min_gen_len"
            self.P = S - self.L
            assert self.P >= 1 and self.P + self.L == S and self.P + self.L - 1 <= a.max_position_embeddings
            self.T, self.windows, self.n_chunks = self.L, [self.L], 1
        assert not a.grpo_stop_at_eod or (self.chunks and a.grpo_skip_eod_truth), \
            "grpo_stop_at_eod needs grpo_split 'chunks' + grpo_skip_eod_truth (truths never cross a document end)"
        assert a.grpo_norm != "fixed" or (a.grpo_norm_len or 0) >= 1, "grpo_norm 'fixed' needs grpo_norm_len >= 1"
        self.G = a.grpo_group_size
        self.n_prompts = a.grpo_microbatches * a.grpo_prompts_per_microbatch
        n_ce = a.gradient_accumulation_steps * a.train_micro_batch_size_per_gpu
        assert self.n_prompts <= n_ce * self.n_chunks, f"{self.n_prompts} prompts > {n_ce * self.n_chunks} candidates per GPU per step"

        # rollout copy: architecture from grpo_hf_dir, weights synced from the live model every step
        self.tok = AutoTokenizer.from_pretrained(a.grpo_hf_dir)
        cfg = GPTNeoXConfig.from_pretrained(a.grpo_hf_dir)
        assert cfg.vocab_size == a.padded_vocab_size and cfg.hidden_size == a.hidden_size
        assert cfg.num_hidden_layers == a.num_layers and cfg.use_parallel_residual == a.gpt_j_residual
        assert abs(cfg.rotary_pct - a.rotary_pct) < 1e-9
        self.hf = GPTNeoXForCausalLM(cfg).to(self.device, self.dtype).eval()
        self.hf.config.eos_token_id = None  # never stop early (EOD can appear mid-continuation)
        for p in self.hf.parameters():
            p.requires_grad = False
        self.suppress = list(range(len(self.tok), cfg.vocab_size))  # padded vocab ids

        # reference model (frozen step-143000): KL, pythia_ref encoder, KL monitoring
        monitors = list(a.grpo_monitor_encoders or [])
        need_ref = a.grpo_kl_beta > 0 or a.grpo_log_ref_kl or a.grpo_reward_encoder == "pythia_ref" or "pythia_ref" in monitors
        self.ref = None
        if need_ref:
            self.ref = GPTNeoXForCausalLM.from_pretrained(a.grpo_ref_load or a.grpo_hf_dir).to(self.device, self.dtype).eval()
            for p in self.ref.parameters():
                p.requires_grad = False

        data_bin = a.train_data_paths[0] + ".bin" if a.train_data_paths else None
        names = [a.grpo_reward_encoder] + [m for m in monitors if m != a.grpo_reward_encoder]
        self.encoders = {
            n: RewardEncoder(n, self.device, ref_lm=self.ref, data_bin=data_bin, L=self.T,
                             n_center=a.grpo_center_spans, seed=a.grpo_seed + 11)
            for n in names
        }
        print_rank_0(
            f"> GRPO: split={a.grpo_split}, P={self.P}, truth T={self.T}, generated L={self.L}, windows={self.windows}, "
            f"pairs/sample={self.n_chunks}, G={self.G}, prompts/step/GPU={self.n_prompts}, "
            f"GRPO micro-batches={a.grpo_microbatches}, reward={a.grpo_reward_encoder}, monitors={names[1:]}, "
            f"kl_beta={a.grpo_kl_beta} ({a.grpo_kl_type}), lambda={a.grpo_weight}, rollout dtype={a.grpo_rollout_dtype}"
        )

    # ------------------------------------------------------------------ weight sync
    @torch.no_grad()
    def sync_weights(self, module):
        """Copy the live NeoX weights (PipelineModule, pp=1, mp=1) into the HF rollout copy.
        Mapping = tools/convert_to_hf.py: layer 0 embedding, 2..n+1 blocks, n+3 final norm, n+4 output."""
        f = list(module.forward_funcs)
        n = self.a.num_layers
        hf = self.hf.gpt_neox
        hf.embed_in.weight.copy_(f[0].word_embeddings.weight)
        keys = [
            "attention.query_key_value.weight", "attention.query_key_value.bias",
            "attention.dense.weight", "attention.dense.bias",
            "mlp.dense_h_to_4h.weight", "mlp.dense_h_to_4h.bias",
            "mlp.dense_4h_to_h.weight", "mlp.dense_4h_to_h.bias",
            "input_layernorm.weight", "input_layernorm.bias",
            "post_attention_layernorm.weight", "post_attention_layernorm.bias",
        ]
        for i in range(n):
            src = f[i + 2].state_dict()
            dst = hf.layers[i].state_dict()
            for k in keys:
                dst[k].copy_(src[k])
        hf.final_layer_norm.weight.copy_(f[n + 3].norm.weight)
        hf.final_layer_norm.bias.copy_(f[n + 3].norm.bias)
        self.hf.embed_out.weight.copy_(f[n + 4].final_linear.weight)

    @torch.no_grad()
    def verify_sync(self, model, ce_item, n_rows=2, tol=0.05):
        """One-time check that the HF rollout copy computes the same function as the live NeoX model:
        CE loss of both on the same rows must agree (fp16 NeoX vs HF rollout dtype)."""
        from megatron.model.gpt2_model import cross_entropy

        item = {"text": ce_item["text"][:n_rows]}
        inputs, labels = model.batch_fn(item)
        inputs = tuple(x.to(self.device) for x in inputs)
        labels = tuple(x.to(self.device) for x in labels)
        neox_loss = float(cross_entropy(model.module(inputs), labels))
        ids = item["text"].to(self.device)
        hf_logits = self.hf(ids[:, :-1]).logits.float()
        hf_loss = float(F.cross_entropy(hf_logits.reshape(-1, hf_logits.shape[-1]), ids[:, 1:].reshape(-1)))
        diff = abs(neox_loss - hf_loss)
        print(f"> GRPO weight-sync check (rank {self.rank}): NeoX loss {neox_loss:.4f} | HF rollout copy {hf_loss:.4f} | diff {diff:.4f}", flush=True)
        assert diff < tol, "HF rollout copy does not match the NeoX model - weight sync is wrong"
        STATS.reset()

    # ------------------------------------------------------------------ rollouts
    @torch.no_grad()
    def _sample(self, prompts, seed):
        """prompts [k, P] -> samples [k*G, L] (each prompt's G samples consecutive)."""
        a = self.a
        with torch.random.fork_rng(devices=[self.device]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            out = self.hf.generate(
                prompts.to(self.device),
                do_sample=True,
                temperature=a.grpo_temperature,
                top_k=a.grpo_top_k,
                top_p=a.grpo_top_p,
                max_new_tokens=self.L,
                num_return_sequences=self.G,
                suppress_tokens=self.suppress,
                use_cache=True,
            )
        assert out.shape == (prompts.shape[0] * self.G, self.P + self.L), out.shape
        return out[:, self.P:]

    @torch.no_grad()
    def _ref_logprobs(self, rows):
        """Reference log-probs at the generated positions. k3: [r, s] (sampled tokens, 0 on the prompt);
        full: [r, L, V] (fp16 to save memory)."""
        a = self.a
        x = rows[:, :-1].to(self.device)
        tgt = rows[:, 1:].to(self.device)
        outs = []
        for i in range(0, x.shape[0], 8):
            h = self.ref.gpt_neox(x[i:i + 8]).last_hidden_state[:, -self.L:]
            lp = F.log_softmax(self.ref.embed_out(h).float(), dim=-1)  # [b, L, V]
            if a.grpo_kl_type == "full" and a.grpo_kl_beta > 0:
                outs.append(lp.half())
            else:
                tok = lp.gather(-1, tgt[i:i + 8, -self.L:].unsqueeze(-1)).squeeze(-1)
                full = torch.zeros(tok.shape[0], tgt.shape[1], device=self.device)
                full[:, -self.L:] = tok
                outs.append(full)
        return torch.cat(outs).cpu()

    def build_microbatches(self, model, ce_batches, iteration):
        """ce_batches: the step's CE items ({'text': LongTensor [b, S]}). Returns (grpo items, metrics)."""
        a, P, L, T, G = self.a, self.P, self.L, self.T, self.G
        t0 = time.time()
        texts_all = torch.cat([b["text"] for b in ce_batches], 0).long().cpu()
        rng = np.random.default_rng([a.grpo_seed, iteration, self.rank])
        if self.chunks:
            # candidate pairs (sample i, chunk c): prompt = [s, s+P), truth = [s+P, s+P+T), s = c * (P + T)
            starts = np.arange(self.n_chunks) * (P + T)
            truth_pos = torch.from_numpy(starts[:, None] + P + np.arange(T)[None, :])  # [n_chunks, T]
            ok = torch.ones(texts_all.shape[0], self.n_chunks, dtype=torch.bool)
            if a.grpo_skip_eod_truth:
                ok = ~(texts_all[:, truth_pos] == EOD_ID).any(-1)  # [N, n_chunks]
            cand = ok.nonzero().numpy()  # rows (i, c), ordered by sample then chunk
            assert len(cand) >= self.n_prompts, f"only {len(cand)} valid (prompt, truth) pairs"
            pick = cand[np.sort(rng.choice(len(cand), size=self.n_prompts, replace=False))]
            prompts = torch.stack([texts_all[i, starts[c]:starts[c] + P] for i, c in pick])
            truths = torch.stack([texts_all[i, starts[c] + P:starts[c] + P + T] for i, c in pick])
        else:
            idx = np.sort(rng.choice(texts_all.shape[0], size=self.n_prompts, replace=False))
            prompts, truths = texts_all[idx, :P], texts_all[idx, P:]

        self.sync_weights(model.module)
        if not getattr(self, "_verified", False):
            self.verify_sync(model, ce_batches[0])
            self._verified = True
        # HF 4.24 computes logits for every prompt position at prefill (num_return_sequences copies x P x V),
        # so generate a few prompts at a time (1 prompt x G=8 x P=1889 x V in fp32 ~ 3 GB peak).
        samples = []
        k = a.grpo_prompts_per_microbatch
        ch = max(1, a.grpo_gen_chunk)
        for c in range(0, self.n_prompts, ch):
            seed = (a.grpo_seed * 1000003 + iteration * 9973 + self.rank * 101 + c) % (2 ** 31 - 1)
            samples.append(self._sample(prompts[c:c + ch], seed).cpu())
        samples = torch.cat(samples).view(self.n_prompts, G, L)
        t_gen = time.time() - t0

        # rewards
        t1 = time.time()
        eod = a.grpo_eod_mode
        n = self.n_prompts
        t_ids = [truths[i].tolist() for i in range(n)]
        t_txt = [_to_text(self.tok, x, eod) for x in t_ids]
        # every sample is scored at each window (its first w tokens); monitors and text metrics use the
        # window w = T (same length as the truth) so they stay comparable across window settings
        lens = sorted(set(self.windows) | {T})
        # grpo_stop_at_eod: a sample ends at its first EOD (included); cut[k] = its length (L when it has none)
        cut = torch.full((n * G,), L, dtype=torch.long)
        if a.grpo_stop_at_eod:
            pos1 = torch.arange(1, L + 1).expand(n * G, L)  # 1-based position of each generated token
            cut = torch.where(samples.view(-1, L) == EOD_ID, pos1, torch.full_like(pos1, L)).min(1).values
        s_ids = {w: [samples[i, g, :min(w, int(cut[i * G + g]))].tolist() for i in range(n) for g in range(G)] for w in lens}
        s_txt = {w: [_to_text(self.tok, x, eod) for x in s_ids[w]] for w in lens}
        rewards, by_w, n_trunc = {}, {}, 0
        for name, enc in self.encoders.items():
            main = name == a.grpo_reward_encoder
            if name == "pythia_ref":
                et, _ = enc.embed(ids=[np.array(x) for x in t_ids])
            else:
                et, n2 = enc.embed(texts=t_txt)
            for w in (lens if main else [T]):
                if name == "pythia_ref":
                    es, _ = enc.embed(ids=[np.array(x) for x in s_ids[w]])
                else:
                    es, n1 = enc.embed(texts=s_txt[w])
                    if main and w == T:
                        n_trunc = n1 + n2
                r = (es.view(n, G, -1) * et.unsqueeze(1)).sum(-1).cpu()  # [n, G]
                if main:
                    by_w[w] = r
                if w == T:
                    rewards[name] = r
        R, win = torch.stack([by_w[w] for w in self.windows]).max(0)  # best window per sample: [n, G]
        w_row = torch.tensor(self.windows)[win.view(-1)]  # trained tokens per row: [n*G]
        w_row = torch.minimum(w_row, cut)  # grpo_stop_at_eod: nothing after the first EOD is trained
        std = R.std(1, unbiased=False, keepdim=True)
        adv = ((R - R.mean(1, keepdim=True)) / (std + 1e-4)).view(-1)
        t_rew = time.time() - t1

        # GRPO rows: prompt + sample; loss only on the generated tokens of the winning window
        rows = torch.cat([prompts.repeat_interleave(G, 0), samples.view(-1, L)], 1)  # [n*G, P+L]
        pos = torch.arange(rows.shape[1] - 1)
        # label j predicts token j+1 -> generated tokens P..P+w-1 are labels P-1..P+w-2
        mask = ((pos[None, :] >= P - 1) & (pos[None, :] < P - 1 + w_row[:, None])).float()
        assert torch.equal(mask.sum(1).long(), w_row)
        ref = self._ref_logprobs(rows) if self.ref is not None and (a.grpo_kl_beta > 0 or a.grpo_log_ref_kl) else None
        if self.chunks and a.grpo_pad_rows and rows.shape[1] < self.S:
            # fallback: full-length rows; the padding comes after the sample, so causal attention never sees it
            pad = self.S - rows.shape[1]
            rows = torch.cat([rows, torch.full((rows.shape[0], pad), EOD_ID, dtype=rows.dtype)], 1)
            mask = torch.cat([mask, torch.zeros(mask.shape[0], pad)], 1)
            if ref is not None:
                ref = torch.cat([ref, torch.zeros(ref.shape[0], pad, dtype=ref.dtype)], 1)

        rpm = k * G
        items = []
        for j in range(a.grpo_microbatches):
            sl = slice(j * rpm, (j + 1) * rpm)
            it = {"text": rows[sl].contiguous(), "grpo_mask": mask[sl].contiguous(), "grpo_adv": adv[sl].contiguous()}
            if ref is not None:
                it["grpo_ref"] = ref[sl].contiguous()
            items.append(it)

        # metrics (rank-local; averaged across data-parallel ranks by collect_metrics)
        m = {
            "grpo_reward": float(R.mean()), "grpo_reward_std": float(R.std()),
            "grpo_within_group_std": float(std.mean()), "grpo_frac_zero_std_groups": float((std < 1e-3).float().mean()),
            "grpo_truncated_frac": n_trunc / max(2 * len(s_txt[T]), 1),
            "grpo_eod_frac": float((samples == EOD_ID).float().mean()),
            "grpo_trained_len": float(w_row.float().mean()),  # mean trained tokens per sample
            "grpo_rollout_s": t_gen, "grpo_reward_s": t_rew,
        }
        if a.grpo_stop_at_eod:
            m["grpo_eod_cut_frac"] = float((cut < L).float().mean())  # share of samples that ended at an EOD
        if self.chunks:
            m["grpo_reward_fixed"] = float(by_w[T].mean())  # reward of the w = T window: comparable across runs
            if len(self.windows) > 1:
                for w in self.windows:
                    m[f"grpo_win_frac_{w}"] = float((w_row == w).float().mean())
        for name, r in rewards.items():
            if name != a.grpo_reward_encoder:
                m[f"grpo_monitor_{name}"] = float(r.mean())
        ov = {"rouge_l": [], "unigram_f1": [], "bleu4": [], "distinct1": [], "distinct2": [], "distinct3": [], "repeat4": []}
        for i in range(self.n_prompts):
            tw = t_txt[i].lower().split()
            for g in range(G):
                j = i * G + g
                sw = s_txt[T][j].lower().split()
                ids = s_ids[T][j]
                ov["rouge_l"].append(_rouge_l(sw, tw))
                ov["unigram_f1"].append(_unigram_f1(ids, t_ids[i]))
                ov["bleu4"].append(_bleu4(sw, tw))
                ov["distinct1"].append(_distinct(ids, 1))
                ov["distinct2"].append(_distinct(ids, 2))
                ov["distinct3"].append(_distinct(ids, 3))
                ov["repeat4"].append(_repeat4(ids))
        for kk, v in ov.items():
            m[f"grpo_{kk}"] = float(np.mean(v))
        torch.cuda.empty_cache()  # return the rollouts' cached blocks before training (410M: logits need 12 GiB in one piece)
        return items, m

    # ------------------------------------------------------------------ logging
    def collect_metrics(self, rollout_metrics):
        """Merge rollout metrics with the loss stats of this step; mean over data-parallel ranks.
        Returns a dict of CPU tensors (training_log needs .float() on skipped steps)."""
        s = STATS
        vals = dict(rollout_metrics)
        vals["lm_loss"] = s.ce_sum / max(s.ce_n, 1)
        vals["grpo_loss"] = s.grpo_sum / max(s.grpo_n, 1)
        vals["grpo_sample_nll"] = s.nll_sum / max(s.nll_n, 1)
        if s.kl_n:
            vals["grpo_kl_ref"] = s.kl_sum / s.kl_n
        if s.n_tok:
            vals["grpo_frac_nll_gt20"] = s.n_low / s.n_tok
            vals["grpo_nll_max"] = s.nll_max
        if s.d_max > 20.0:
            print(f"> GRPO mismatch (rank {self.rank}): worst sampled token nll {s.nll_max:.1f} | ref logp there "
                  f"{s.ref_at_max:.1f} | max d {s.d_max:.1f} | token {s.tok_at_max} at gen pos {s.pos_at_max}", flush=True)
        # report only what we use: CE, total loss, reward, the two monitor encoders, sharpness, diversity
        vals["total_loss"] = vals["lm_loss"] + self.a.grpo_weight * vals["grpo_loss"]
        keep = ("lm_loss", "total_loss", "grpo_reward", "grpo_monitor_minilm", "grpo_monitor_pythia_ref",
                "grpo_sample_nll", "grpo_distinct2")
        keep += ("grpo_reward_fixed",) + tuple(k for k in vals if k.startswith("grpo_win_frac_"))  # chunks mode only
        keep += ("grpo_eod_frac", "grpo_trained_len", "grpo_eod_cut_frac")  # EOD in samples / grpo_stop_at_eod
        vals = {k: vals[k] for k in keep if k in vals}
        keys = sorted(vals)
        t = torch.tensor([vals[k] for k in keys], dtype=torch.float64, device=self.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(t, group=mpu.get_data_parallel_group())
            t /= mpu.get_data_parallel_world_size()
        return {k: torch.tensor(float(v)) for k, v in zip(keys, t.tolist())}

    # ------------------------------------------------------------------ gradient diagnostic (experimental)
    def grad_diagnostic(self, model, ce_item, grpo_item):
        """||g_CE||, ||g_GRPO|| (unweighted mean losses) and cos(g_CE, g_GRPO) on one micro-batch each.
        Runs between steps (grads are zero after the optimizer step); never steps the optimizer."""
        module = model.module
        params = [p for p in module.parameters() if p.requires_grad]
        batch_fn = model.batch_fn
        k = 1024.0  # fixed scale against fp16 gradient underflow
        ch = 8  # rows per chunk: fp32 logits of 32 rows = 12 GB would not fit next to the cached step memory
        flats = []
        module.train()
        torch.cuda.empty_cache()
        for item in (ce_item, grpo_item):
            for p in params:
                p.grad = None
            n = item["text"].shape[0]
            for s in range(0, n, ch):
                # equal-size chunks, each weighted rows/n: accumulated gradient = gradient of the mean over all rows
                sub = {key: v[s:s + ch] for key, v in item.items()}
                w = sub["text"].shape[0] / n
                inputs, labels = batch_fn(sub)
                inputs = tuple(x.to(self.device) for x in inputs)
                labels = tuple(x.to(self.device) for x in labels)
                out = module(inputs)
                if len(labels) == 2:
                    loss = module.loss_fn(out, labels)
                else:
                    loss = combined_loss(out, labels, neox_args=self.a, _unscaled=True)  # mean GRPO, no lambda (works for lambda=0)
                (loss * k * w).backward()
                del out, loss, inputs, labels
            flats.append(torch.cat([(p.grad.float() / k).view(-1) for p in params if p.grad is not None]))
        for p in params:
            p.grad = None
        g1, g2 = flats
        n1, n2 = g1.norm(), g2.norm()
        cos = float((g1 @ g2) / (n1 * n2 + 1e-12))
        STATS.reset()  # the diagnostic forward passes must not leak into the next step's stats
        return {"grpo_diag_gnorm_ce": torch.tensor(float(n1)), "grpo_diag_gnorm_grpo": torch.tensor(float(n2)),
                "grpo_diag_cos": torch.tensor(cos),
                "grpo_diag_ratio": torch.tensor(float(self.a.grpo_weight * n2 / (n1 + 1e-12)))}
