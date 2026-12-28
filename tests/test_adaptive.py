import unittest
import numpy as np
from aerion.adaptive import Policy,tune,max_prefix,make_packet
from aerion.model import Encoder
from aerion.transport import LinkEstimate
from aerion.protocol import Packet

class AdaptiveTests(unittest.TestCase):
    def test_link_budget(self):
        self.assertEqual(max_prefix(LinkEstimate(4000,20,5),150),0)
        self.assertEqual(max_prefix(LinkEstimate(8000,20,5),150),48)

    def test_policy_escalation(self):
        a=np.array([[.95,.05],[.55,.45],[.55,.45]])
        b=np.array([[.95,.05],[.95,.05],[.55,.45]])
        p=Policy(.9,.9,48)
        np.testing.assert_array_equal(p.select([a,b,b]),[8,24,48])

    def test_validation_prefers_cheap_when_equal(self):
        y=np.repeat(np.arange(6),2)
        probs=np.eye(6)[y]*.9+.1/6
        p,stats=tune([probs]*3,y,48)
        self.assertEqual(stats["mean_prefix_bytes"],8)
        self.assertEqual(stats["validation_macro_f1"],1)
        self.assertTrue((p.select([probs]*3)==8).all())

    def test_packet_roundtrip(self):
        m=Encoder(4)
        q=m.encode(np.ones((1,4),np.float32))[0]
        p=make_packet(m,q,Policy(0,0,48),1,3,10,160,LinkEstimate(8000,20))
        self.assertEqual(Packet.decode(p.encode()).payload,q[:8].tobytes())
        self.assertIsNone(make_packet(m,q,Policy(0,0,48),1,3,10,160,LinkEstimate(2000,20)))
if __name__=="__main__": unittest.main()
