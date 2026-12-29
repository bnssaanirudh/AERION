"""Small end-to-end learned nested latent encoder; NumPy, CPU, straight-through int8."""
import json
import numpy as np

DIMS=(8,24,48)
SIZES=(8,16,24)
N_CLASSES=6

def softmax(x):
    exp=np.exp(x-x.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)

def quantize(z):
    return np.rint(np.clip(z,-1,1)*127).astype(np.int8)

class Encoder:
    def __init__(self,n_features,seed=2026,hidden=96):
        rng=np.random.default_rng(seed)
        def w(n,m):
            return (rng.normal(size=(n,m))*np.sqrt(2/(n+m))).astype(np.float32)
        self.p={"w1":w(n_features,hidden),"b1":np.zeros(hidden,np.float32),
                "w2":w(hidden,DIMS[-1]),"b2":np.zeros(DIMS[-1],np.float32)}
        for d in DIMS:
            self.p[f"w{d}"]=w(d,N_CLASSES)
            self.p[f"b{d}"]=np.zeros(N_CLASSES,np.float32)

    def forward(self,x):
        p=self.p
        h=np.tanh(x@p["w1"]+p["b1"])
        z=np.tanh(h@p["w2"]+p["b2"])
        q=quantize(z).astype(np.float32)/127
        return h,z,q

    def encode(self,x):
        return quantize(self.forward(x)[1])

    def predict_latent(self,q):
        d=q.shape[1]
        if d not in DIMS:
            raise ValueError("unknown prefix")
        return softmax(q.astype(np.float32)/127@self.p[f"w{d}"]+self.p[f"b{d}"])

    def gradients(self,x,y):
        h,z,q=self.forward(x)
        p=self.p
        grad={}
        dz=np.zeros_like(z)
        loss=0.
        for d in DIMS:
            pred=self.predict_latent(quantize(z[:,:d]))
            loss-=float(np.log(np.clip(pred[np.arange(len(y)),y],1e-9,1)).mean())/len(DIMS)
            pred[np.arange(len(y)),y]-=1
            pred/=len(y)*len(DIMS)
            grad[f"w{d}"]=q[:,:d].T@pred
            grad[f"b{d}"]=pred.sum(0)
            dz[:,:d]+=pred@p[f"w{d}"].T
        # Straight-through gradient of quantization; differentiate tanh.
        dz*=1-z*z
        grad["w2"]=h.T@dz
        grad["b2"]=dz.sum(0)
        dh=(dz@p["w2"].T)*(1-h*h)
        grad["w1"]=x.T@dh
        grad["b1"]=dh.sum(0)
        return loss,grad

    def save(self,path,mean,std,metadata=None):
        extra={}
        if metadata is not None:
            extra["metadata"]=np.array(json.dumps(metadata,sort_keys=True))
        np.savez_compressed(path,mean=mean,std=std,**self.p,**extra)

    @classmethod
    def load(cls,path):
        obj,mean,std,_=cls.load_with_metadata(path)
        return obj,mean,std

    @classmethod
    def load_with_metadata(cls,path):
        with np.load(path,allow_pickle=False) as z:
            mean,std=z["mean"],z["std"]
            obj=cls(len(mean),hidden=z["b1"].shape[0])
            for k in obj.p:
                obj.p[k]=z[k].copy()
            metadata=json.loads(str(z["metadata"].item())) if "metadata" in z.files else {}
        return obj,mean,std,metadata

def macro_f1(y,p):
    vals=[]
    for c in range(N_CLASSES):
        tp=np.sum((y==c)&(p==c))
        fp=np.sum((y!=c)&(p==c))
        fn=np.sum((y==c)&(p!=c))
        vals.append(float(2*tp/max(1,2*tp+fp+fn)))
    return float(np.mean(vals))

def fit(model,x,y,xv,yv,epochs=60,seed=2026,lr=.002,batch=128,epoch_x_fn=None):
    rng=np.random.default_rng(seed)
    m={k:np.zeros_like(v) for k,v in model.p.items()}
    v={k:np.zeros_like(a) for k,a in model.p.items()}
    step=0
    best_score=-1
    best=None
    best_epoch=1
    history=[]
    for epoch in range(1,epochs+1):
        x_epoch=epoch_x_fn(epoch) if epoch_x_fn is not None else x
        order=rng.permutation(len(y))
        loss=0.
        for start in range(0,len(order),batch):
            idx=order[start:start+batch]
            l,g=model.gradients(x_epoch[idx],y[idx])
            step+=1
            loss+=l*len(idx)
            for k,p in model.p.items():
                m[k]=.9*m[k]+.1*g[k]
                v[k]=.999*v[k]+.001*g[k]**2
                p-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        q=model.encode(xv)
        scores=[macro_f1(yv,model.predict_latent(q[:,:d]).argmax(1)) for d in DIMS]
        avg=float(np.mean(scores))
        history.append({"epoch":epoch,"train_loss":loss/len(y),"val_macro_f1":scores})
        if avg>best_score:
            best_score=avg
            best={k:p.copy() for k,p in model.p.items()}
            best_epoch=epoch
        if epoch==1 or epoch%10==0:
            print(f"epoch {epoch}: loss={loss/len(y):.4f} val_f1={scores}",flush=True)
    model.p=best
    return history,best_epoch
