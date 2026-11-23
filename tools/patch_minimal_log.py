# One-off patch to megatron/grpo.py (our own file; NeoX's logging.py/utils.py stay identical to v1.0).
# Our GRPO step reports only the metrics we actually use, plus total_loss = lm_loss + grpo_weight * grpo_loss.
# Training is unchanged: everything is still computed, only fewer values are reported (W&B and the text log).
# The gradient diagnostic (grpo_diag_*) is untouched: it is still switched by grpo_diag_interval in the yml.
# Backs up grpo.py (*.bak-before-minimal-log), checks the anchor appears exactly once, inserts, prints sha256.
# Stdlib only. Run on the host from the gpt-neox folder:  python3 tools/patch_minimal_log.py
import hashlib
import shutil

GRPO = "megatron/grpo.py"
ANCHOR = "        keys = sorted(vals)\n"
NEW = '''        # report only what we use: CE, total loss, reward, the two monitor encoders, sharpness, diversity
        vals["total_loss"] = vals["lm_loss"] + self.a.grpo_weight * vals["grpo_loss"]
        keep = ("lm_loss", "total_loss", "grpo_reward", "grpo_monitor_minilm", "grpo_monitor_pythia_ref",
                "grpo_sample_nll", "grpo_distinct2")
        vals = {k: vals[k] for k in keep if k in vals}
'''


def main():
    src = open(GRPO).read()
    assert "total_loss" not in src, f"{GRPO}: already patched, nothing done"
    n = src.count(ANCHOR)
    assert n == 1, f"{GRPO}: anchor found {n} times, nothing done"
    shutil.copy(GRPO, GRPO + ".bak-before-minimal-log")
    with open(GRPO, "w") as f:
        f.write(src.replace(ANCHOR, NEW + ANCHOR))
    print(GRPO, hashlib.sha256(open(GRPO, "rb").read()).hexdigest())
    print("patched; backup is", GRPO + ".bak-before-minimal-log")


if __name__ == "__main__":
    main()
