import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("hf-smoke").cuda().float().eval()
tok = AutoTokenizer.from_pretrained("hf-smoke")

data = np.memmap("/pythia/pythia_pile_idxmaps/pile_0.87_deduped_text_document.bin", dtype=np.uint16, mode="r")
ids = torch.tensor(data[:2048].astype(np.int64)).unsqueeze(0).cuda()

with torch.no_grad():
    loss = model(ids, labels=ids).loss.item()
print(f"HF loss on 2048 real tokens: {loss:.3f}   (GPT-NeoX val loss at step 50 was ~9.06)")
print("decoded text:", repr(tok.decode(data[:40].astype(np.int64))))
