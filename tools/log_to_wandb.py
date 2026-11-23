# Upload a finished NeoX training log (the `tee`'d text file) to W&B as one run.
# Usage (inside the pythia:flash container, WANDB_API_KEY set):
#   python tools/log_to_wandb.py pilot-l01.txt --project pythia-grpo --name pilot-l01 --group pilot
import argparse
import re

import wandb

ITER = re.compile(r"iteration +(\d+)/ *\d+ \|(.*)")
VAL = re.compile(r"validation results at iteration (\d+) \| lm_loss value: ([0-9.E+-]+)")
PAIR = re.compile(r"([A-Za-z_][A-Za-z0-9_ ()/]*?): +([-+0-9.Ee]+|INF|NaN|nan|inf)\s*(?:\||$)")


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--project", default="pythia-grpo")
    p.add_argument("--name", required=True)
    p.add_argument("--group", default=None)
    a = p.parse_args()

    rows = {}  # step -> metrics
    with open(a.log, errors="replace") as f:
        for line in f:
            m = ITER.search(line)
            if m:
                step = int(m.group(1))
                d = rows.setdefault(step, {})
                for k, v in PAIR.findall(m.group(2)):
                    k = k.strip()
                    key = k if k.startswith("grpo_") else k.replace(" ", "_")
                    d["train/" + key] = num(v)
                continue
            m = VAL.search(line)
            if m:
                rows.setdefault(int(m.group(1)), {})["val/lm_loss"] = num(m.group(2))

    run = wandb.init(project=a.project, name=a.name, group=a.group, config={"source_log": a.log})
    for step in sorted(rows):
        wandb.log(rows[step], step=step)
    run.finish()
    print(f"uploaded {len(rows)} steps from {a.log}")


if __name__ == "__main__":
    main()
