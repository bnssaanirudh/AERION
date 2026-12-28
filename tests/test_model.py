import tempfile
import unittest
from pathlib import Path
import numpy as np
from aerion.data import features,split_subjects
from aerion.model import Encoder, DIMS,quantize,fit
from aerion.udp import loopback

class ModelTests(unittest.TestCase):
    def test_shapes_and_quantization(self):
        x=features(np.zeros((3,6,128),np.float32))
        m=Encoder(x.shape[1])
        q=m.encode(x)
        self.assertEqual(q.shape,(3,48))
        self.assertEqual(q.dtype,np.int8)
        for d in DIMS:
            p=m.predict_latent(q[:,:d])
            np.testing.assert_allclose(p.sum(1),1,rtol=1e-6)

    def test_gradients_and_learning(self):
        rng=np.random.default_rng(2)
        x=np.repeat(np.eye(6,dtype=np.float32),40,axis=0)+rng.normal(0,.02,(240,6)).astype(np.float32)
        y=np.repeat(np.arange(6),40)
        m=Encoder(6,hidden=32)
        loss0,_=m.gradients(x,y)
        fit(m,x,y,x,y,epochs=20,lr=.01,batch=32)
        loss1,_=m.gradients(x,y)
        self.assertLess(loss1,loss0*.5)

    def test_save_load(self):
        m=Encoder(3)
        x=np.ones((1,3),np.float32)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz"
            m.save(p,np.zeros(3),np.ones(3))
            n,_,_=Encoder.load(p)
            np.testing.assert_array_equal(m.encode(x),n.encode(x))

    def test_subject_disjoint(self):
        def group(ids):
            s=np.repeat(ids,6)
            return np.zeros((len(s),6,128),np.float32),np.tile(np.arange(6),len(ids)),s
        a,b,c=split_subjects(group(np.arange(1,10)),group(np.arange(10,13)),n_val=3)
        self.assertFalse(set(a[2])&set(b[2]))
        self.assertFalse(set(a[2])&set(c[2]))

    def test_udp(self):
        m=Encoder(4)
        q=m.encode(np.ones((1,4),np.float32))[0]
        result=loopback(m,q,deadline_ms=1000)
        self.assertEqual([s["prediction"]["prefix_bytes"] for s in result["stages"]],list(DIMS))
        for s,d in zip(result["stages"],DIMS):
            self.assertEqual(s["prediction"]["class_id"],int(m.predict_latent(q[:d].reshape(1,-1)).argmax()))

if __name__=='__main__': unittest.main()
