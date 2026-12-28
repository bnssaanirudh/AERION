"""Select nested classifier mixtures on validation subjects only."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import load_har, split_subjects, features
from .model import Encoder, DIMS, macro_f1


def choose(probs, labels):
    weights = []
    for k in range(1, 4):
        candidates = [(i, j, 10-i-j) for i in range(11) for j in range(11-i)
                      if not any((i, j, 10-i-j)[k:])]
        def score(w):
            pred = sum(a*b for a,b in zip(w, probs)).argmax(1)
            return macro_f1(labels, pred), w[0], w[1]
        weights.append([a/10 for a in max(candidates, key=score)])
    return weights


def heads(model, q):
    return [model.predict_latent(q[:, :d]) for d in DIMS]


def report(probs, y, weights):
    return [dict(bytes=d, original_f1=macro_f1(y,p.argmax(1)),
                 mixed_f1=macro_f1(y,sum(a*b for a,b in zip(w,probs)).argmax(1)))
            for d,p,w in zip(DIMS,probs,weights)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    args = parser.parse_args()
    root = Path("evidence")
    meta = json.loads((root/"training.json").read_text())
    train, test, digest = load_har(args.archive)
    if digest != meta["archive_sha256"]:
        raise ValueError("unexpected archive")
    _, val, _ = split_subjects(train,test,meta["seed"])
    model, mean, std = Encoder.load(root/"encoder.npz")
    probs = heads(model,model.encode(np.clip((features(val[0])-mean)/std,-10,10)))
    weights = choose(probs,val[1])
    result = dict(weights=weights,validation=report(probs,val[1],weights))
    with np.load(root/"test_latents.npz") as z:
        result["exploratory_test"] = report(heads(model,z["q"]),z["y"],weights)
    (root/"mixture.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
