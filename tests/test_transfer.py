import unittest
import numpy as np
from aerion.hhar import windows
from aerion.refine import choose


class TransferTests(unittest.TestCase):
    def samples(self, n):
        return np.column_stack([np.arange(n)*2e7,np.full((n,3),9.80665)])

    def test_interpolation_and_units(self):
        a = self.samples(256)
        out = list(windows(a,a))[0]
        self.assertEqual(out.shape,(2,6,128))
        np.testing.assert_allclose(out[:,:3],1)
        np.testing.assert_allclose(out[:,3:],9.80665)

    def test_gap_blocks_interpolation(self):
        a = self.samples(180)
        self.assertEqual(list(windows(a,np.delete(a,np.s_[80:100],axis=0))),[])

    def test_no_overlap(self):
        a = self.samples(128)
        b = a.copy()
        b[:,0] += 1e10
        self.assertEqual(list(windows(a,b)),[])

    def test_prefix_cannot_use_future_features(self):
        y = np.arange(6)
        good = np.eye(6)
        bad = good[::-1]
        weights = choose([bad,bad,good],y)
        self.assertEqual(weights[0],[1.,0.,0.])
        self.assertEqual(weights[1][2],0.)
        self.assertGreater(weights[2][2],0.)
