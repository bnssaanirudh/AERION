import argparse
import json
from pathlib import Path
import numpy as np
from .data import load_har,split_subjects,features,URL,DOI,CLASSES
from .model import Encoder,fit,macro_f1,DIMS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--output",default="evidence")
    p.add_argument("--epochs",type=int,default=70)
    p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args()
    if a.epochs<1: p.error("positive epochs required")
    out=Path(a.output); out.mkdir(exist_ok=True,parents=True)
    train,test,digest=load_har(a.archive)
    groups=split_subjects(train,test,a.seed)
    inputs=[features(g[0]) for g in groups]
    mean=inputs[0].mean(0); std=np.maximum(inputs[0].std(0),1e-4)
    x,xv,xt=[np.clip((f-mean)/std,-10,10) for f in inputs]
    y,yv,yt=[g[1] for g in groups]
    model=Encoder(x.shape[1],a.seed)
    history,best_epoch=fit(model,x,y,xv,yv,a.epochs,a.seed)
    model.save(out/"encoder.npz",mean,std)
    q=model.encode(xt)
    np.savez_compressed(out/"test_latents.npz",q=q,y=yt,subjects=groups[2][2])
    results=[]
    for d in DIMS:
        prob=model.predict_latent(q[:,:d]); pred=prob.argmax(1)
        matrix=np.zeros((6,6),int)
        np.add.at(matrix,(yt,pred),1)
        results.append({"prefix_bytes":d,"accuracy":float(np.mean(pred==yt)),
                        "macro_f1":macro_f1(yt,pred),"confusion_matrix":matrix.tolist()})
    manifest={"dataset":"UCI HAR","url":URL,"doi":DOI,"license":"CC BY 4.0",
              "archive_sha256":digest,"seed":a.seed,"classes":CLASSES,
              "splits":{k:{"windows":len(g[1]),"subjects":np.unique(g[2]).tolist()} for k,g in zip(("train","validation","test"),groups)},
              "architecture":"258 engineered temporal features -> 96 tanh -> 48 tanh/int8; learned 8/24/48 prefix heads",
              "n_features":x.shape[1],"epochs":a.epochs,"selected_epoch":best_epoch,
              "test_metrics":results,"history":history}
    (out/"training.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!="history"},indent=2))
if __name__=="__main__": main()
