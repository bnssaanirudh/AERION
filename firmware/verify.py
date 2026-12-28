"""Host parity check for the exported C++ encoder and head."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from aerion.model import Encoder

root=Path(__file__).resolve().parent
model,mean,std=Encoder.load("evidence/encoder.npz")
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/"verify"
    subprocess.run(["g++","-std=c++11","-O2","-I",str(root),"-x","c++","-","-o",str(exe)],
                   input=b"""
#include <cstdio>
#include "inference.h"
int main(int argc,char**) {
  int8_t q[8]; float f[258];
  while (argc==1 ? fread(q,8,1,stdin) : fread(f,sizeof(f),1,stdin)) {
    if (argc>1) { aerion::encode(f,q); fwrite(q,8,1,stdout); }
    putchar(aerion::classify(q));
  }
}
""",check=True)
    with np.load("evidence/test_latents.npz") as z:
        q=z["q"][:,:8]
    got=np.frombuffer(subprocess.check_output([exe],input=q.tobytes()),np.uint8)
    expected=model.predict_latent(q).argmax(1)
    np.testing.assert_array_equal(got,expected)
    x=(mean+std*np.random.default_rng(2026).normal(size=(256,258))).astype(np.float32)
    result=np.frombuffer(subprocess.check_output([exe,"features"],input=x.tobytes()),np.int8).reshape(-1,9)
    expected_q=model.encode(np.clip((x-mean)/std,-10,10))[:,:8]
    delta=np.abs(result[:,:8].astype(int)-expected_q).max()
    assert delta<=1
    np.testing.assert_array_equal(result[:,8],model.predict_latent(expected_q).argmax(1))
    print(json.dumps(dict(real_latent_labels_matched=len(got),synthetic_feature_labels_matched=len(x),
                          max_code_delta=int(delta))))
