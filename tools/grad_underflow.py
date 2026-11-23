# Measure fp16 gradient underflow on one real training micro-batch, at several loss-scale multipliers.
# The fp16 backward runs on (micro-batch mean loss) * multiplier, as NeoX does with loss / gas * loss_scale,
# so multiplier = loss_scale / gradient_accumulation_steps (ours: 1024/8 = 128; Pythia's: 1024/1 = 1024).
# Each fp16 gradient (divided back by the multiplier) is compared with an exact fp32 gradient.
# Run inside pythia:flash from /gpt-neox on 1 GPU (no training, nothing is saved except the printout):
#   PYTHONPATH=/gpt-neox python tools/grad_underflow.py --shuffle <..._train_0_..._shuffle_idx.npy> --step 143002
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPTNeoXForCausalLM

from megatron.data.indexed_dataset import make_dataset


def load_batch(shuffle_path, first, count):
    # same sample lookup as GPT2Dataset.__getitem__ (see tools/frozen_ref.py)
    stem = shuffle_path[: -len("_shuffle_idx.npy")]
    prefix = stem.split("_train_0_indexmap")[0]
    doc_idx = np.load(stem + "_doc_idx.npy", allow_pickle=True, mmap_mode="r")
    sample_idx = np.load(stem + "_sample_idx.npy", allow_pickle=True, mmap_mode="r")
    shuffle_idx = np.load(shuffle_path, allow_pickle=True, mmap_mode="r")
    data = make_dataset(prefix, "mmap", True)
    rows = []
    for g in range(first, first + count):
        i = shuffle_idx[g]
        doc_f, off_f = sample_idx[i]
        doc_l, off_l = sample_idx[i + 1]
        if doc_f == doc_l:
            s = data.get(doc_idx[doc_f], offset=off_f, length=off_l - off_f + 1)
        else:
            parts = [data.get(doc_idx[doc_f], offset=off_f)]
            for d in range(doc_f + 1, doc_l):
                parts.append(data.get(doc_idx[d]))
            parts.append(data.get(doc_idx[doc_l], length=off_l + 1))
            s = np.concatenate(parts)
        rows.append(np.array(s, dtype=np.int64))
    return torch.from_numpy(np.stack(rows))


def gradients(model, batch, mult, chunk):
    """Gradient of the micro-batch mean loss, computed in the model's dtype with the loss multiplied by mult,
    accumulated chunk by chunk in that dtype (like NeoX accumulating micro-batches in fp16), then divided by mult."""
    for p in model.parameters():
        p.grad = None
    n_tok = batch[:, 1:].numel()
    for c in range(0, batch.shape[0], chunk):
        x = batch[c:c + chunk].cuda()
        logits = model(x[:, :-1]).logits.float()  # NeoX computes the loss in fp32 too
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum") / n_tok
        (loss * mult).backward()
        del logits, loss
    return {n: p.grad.float() / mult for n, p in model.named_parameters()}


def group(name):
    if "embed_in" in name:
        return "embedding"
    if "embed_out" in name:
        return "unembedding"
    if "layernorm" in name or "layer_norm" in name:
        return "layernorm"
    if "attention" in name:
        return "attention"
    if "mlp" in name:
        return "mlp"
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shuffle", required=True, help="path to the train *_shuffle_idx.npy")
    p.add_argument("--hf-dir", default="hf-eleuther-143000")
    p.add_argument("--step", type=int, default=143002, help="training step whose first micro-batch is used")
    p.add_argument("--batch", type=int, default=1024, help="train_batch_size")
    p.add_argument("--micro", type=int, default=32, help="micro-batch size (sequences)")
    p.add_argument("--chunk", type=int, default=4, help="sequences per forward/backward")
    p.add_argument("--mults", default="32,128,256,512,1024,2048,4096")
    a = p.parse_args()

    batch = load_batch(a.shuffle, (a.step - 1) * a.batch, a.micro)  # rank 0's first micro-batch of that step

    model = GPTNeoXForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).cuda().eval()  # Pythia has no dropout; eval only fixes that
    ref = gradients(model, batch, 1.0, a.chunk)
    names = list(ref)
    groups = sorted({group(n) for n in names})
    model = model.half()

    print("multiplier = loss_scale / gas.  zeroed = share of nonzero fp32 gradient elements that are 0 in fp16;")
    print("norm_lost = share of the gradient norm in those zeroed elements; err50 = share of elements off by >50%;")
    print("rel_err = ||g16 - g32|| / ||g32||; cos = cosine(g16, g32).")
    for mult in [float(m) for m in a.mults.split(",")]:
        g16 = gradients(model, batch, mult, a.chunk)
        if any(not torch.isfinite(g16[n]).all() for n in names):
            print(f"\nmultiplier {mult:g}: OVERFLOW (inf/nan in fp16 gradients)")
            continue
        print(f"\nmultiplier {mult:g}")
        print(f"  {'group':12s} {'zeroed':>8s} {'norm_lost':>10s} {'err50':>8s} {'rel_err':>9s} {'cos':>9s}")
        for gname in groups + ["ALL"]:
            sel = [n for n in names if gname == "ALL" or group(n) == gname]
            r = torch.cat([ref[n].view(-1) for n in sel])
            h = torch.cat([g16[n].view(-1) for n in sel])
            nz = r != 0
            zeroed = (nz & (h == 0)).sum().item() / max(nz.sum().item(), 1)
            norm_lost = r[nz & (h == 0)].norm().item() / r.norm().item()
            err50 = (nz & ((h - r).abs() > 0.5 * r.abs())).sum().item() / max(nz.sum().item(), 1)
            rel_err = (h - r).norm().item() / r.norm().item()
            cos = (h @ r).item() / (h.norm().item() * r.norm().item() + 1e-30)
            print(f"  {gname:12s} {zeroed:8.4f} {norm_lost:10.4f} {err50:8.4f} {rel_err:9.4f} {cos:9.5f}")


if __name__ == "__main__":
    main()
