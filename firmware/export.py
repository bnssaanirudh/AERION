"""Generate flash-resident weights and a deterministic device self-test."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
with np.load(root.parent/"evidence/encoder.npz") as m, np.load(root.parent/"evidence/test_latents.npz") as z:
    with (root/"weights.h").open("w") as out:
        print("#pragma once",file=out)
        for name in ("w1","b1","w2","b2","w8","b8","mean","std"):
            a = m[name]
            if name=="w2": a=a[:,:8]
            if name=="b2": a=a[:8]
            print("static const float param_"+name+"[] = {",file=out)
            for chunk in np.array_split(a.flatten(),max(1,a.size//8)):
                print(",".join(f"{v:.9e}f" for v in chunk)+",",file=out)
            print("};",file=out)
        print("static const int8_t sample_code[] = {"+",".join(map(str,z["q"][0,:8]))+"};",file=out)
