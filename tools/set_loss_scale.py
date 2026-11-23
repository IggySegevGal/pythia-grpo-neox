# Copy a DeepSpeed (ZeRO-1) checkpoint and change the fp16 loss scale saved inside the copy.
# The original folder is never modified. No GPU needed; run inside the pythia:flash container.
#
# Only print the saved loss-scaler state:
#   python tools/set_loss_scale.py checkpoints-eleuther
# Make a copy with loss scale 8192 (the scale-window counter restarts at the new scale):
#   python tools/set_loss_scale.py checkpoints-eleuther checkpoints-eleuther-s8192 --scale 8192
# Also tolerate one overflow before halving (DeepSpeed hysteresis):
#   python tools/set_loss_scale.py checkpoints-eleuther checkpoints-eleuther-s16384-h2 --scale 16384 --hysteresis 2
import argparse
import glob
import os
import shutil

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", help="checkpoint folder with a 'latest' file")
    p.add_argument("dst", nargs="?", help="new folder for the modified copy (must not exist)")
    p.add_argument("--scale", type=float, default=None, help="new loss scale (power of 2)")
    p.add_argument("--hysteresis", type=int, default=None, help="overflows tolerated before halving (cur_hysteresis)")
    a = p.parse_args()
    modify = a.scale is not None or a.hysteresis is not None

    if not modify:
        target = a.src
    else:
        assert a.dst, "give a destination folder"
        assert os.path.abspath(a.dst) != os.path.abspath(a.src), "destination must differ from source"
        assert not os.path.exists(a.dst), f"{a.dst} already exists"
        print(f"copying {a.src} -> {a.dst} ...", flush=True)
        shutil.copytree(a.src, a.dst)
        target = a.dst

    with open(os.path.join(target, "latest")) as f:
        tag = f.read().strip()
    files = sorted(glob.glob(os.path.join(target, tag, "*optim_states.pt")))
    assert files, f"no *optim_states.pt files in {os.path.join(target, tag)}"

    for i, path in enumerate(files):
        sd = torch.load(path, map_location="cpu")
        osd = sd["optimizer_state_dict"]
        scaler = osd["loss_scaler"]
        before = dict(vars(scaler))
        if a.scale is not None:
            scaler.cur_scale = a.scale
            if hasattr(scaler, "last_overflow_iter"):
                # as if an overflow happened on the previous step: DeepSpeed doubles when
                # (cur_iter - last_overflow_iter) % scale_window == 0, so cur_iter itself would double at once
                scaler.last_overflow_iter = scaler.cur_iter - 1
        if a.hysteresis is not None:
            assert hasattr(scaler, "cur_hysteresis"), "this loss scaler has no hysteresis"
            scaler.cur_hysteresis = a.hysteresis
        if modify:
            torch.save(sd, path)
        if i == 0:
            print(f"{os.path.basename(path)}  dynamic_loss_scale={osd.get('dynamic_loss_scale')}")
            print(f"  saved scaler: {before}")
            if modify:
                print(f"  new scaler:   {dict(vars(scaler))}")
    print(f"{len(files)} optimizer files {'updated' if modify else 'read'} in {os.path.join(target, tag)}")


if __name__ == "__main__":
    main()
