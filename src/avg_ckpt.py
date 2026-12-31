"""Average the weights of several saved checkpoints (e.g. the last two epochs of one run).

usage: avg_ckpt.py out_dir ckpt_dir1 ckpt_dir2 [...]
Tokenizer/config files are copied from the first checkpoint.
"""
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

out, dirs = sys.argv[1], sys.argv[2:]
assert len(dirs) >= 2, "need at least two checkpoints"
avg = None
for d in dirs:
    sd = load_file(os.path.join(d, "model.safetensors"))
    if avg is None:
        avg = {k: v.float() for k, v in sd.items()}
    else:
        assert sd.keys() == avg.keys()
        for k in avg:
            avg[k] += sd[k].float()
os.makedirs(out, exist_ok=True)
save_file({k: (v / len(dirs)).to(torch.bfloat16) for k, v in avg.items()}, os.path.join(out, "model.safetensors"),
          metadata={"format": "pt"})
for f in os.listdir(dirs[0]):
    if f != "model.safetensors" and os.path.isfile(os.path.join(dirs[0], f)):
        shutil.copy(os.path.join(dirs[0], f), out)
with open(os.path.join(out, "averaged_from.txt"), "w") as f:
    f.write("\n".join(dirs) + "\n")
print("averaged", dirs, "->", out)
