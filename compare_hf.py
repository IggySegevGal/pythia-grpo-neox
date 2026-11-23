import numpy as np, torch
from transformers import AutoModelForCausalLM

data = np.memmap("/pythia/pythia_pile_idxmaps/pile_0.87_deduped_text_document.bin", dtype=np.uint16, mode="r")
starts = np.linspace(0, len(data) - 2049, 8).astype(np.int64)
batch = torch.tensor(np.stack([data[s:s+2048] for s in starts]).astype(np.int64)).cuda()

def run(path):
    m = AutoModelForCausalLM.from_pretrained(path).cuda().float().eval()
    with torch.no_grad():
        out = m(batch, labels=batch)
    return out.loss.item(), out.logits

loss_ours, logits_ours = run("hf-eleuther-143000")
loss_ref,  logits_ref  = run("EleutherAI/pythia-160m-deduped")
print(f"our conversion : loss {loss_ours:.4f}")
print(f"official HF    : loss {loss_ref:.4f}")
print(f"max |logit difference| : {(logits_ours - logits_ref).abs().max().item():.4f}")
