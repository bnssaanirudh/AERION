import unittest
import numpy as np
from aerion.packed_gateway import PackedGateway
from aerion.model import Encoder
from aerion.transport import Receiver
from aerion.protocol import Packet

class PackedGatewayTests(unittest.TestCase):
    def test_all_prefixes(self):
        m=Encoder(4)
        q=m.encode(np.ones((1,4),np.float32))[0]
        g=PackedGateway(m,Receiver())
        for i,d in enumerate((8,24,48)):
            wire=Packet(1,i,0,100,q[:d].tobytes()).encode()
            result=g.ingest(wire,2)
            self.assertEqual(result["prefix_bytes"],d)
            self.assertEqual(result["class_id"],int(m.predict_latent(q[None,:d]).argmax()))
            self.assertEqual(g.ingest(wire,3)["status"],"duplicate")
    def test_invalid_and_expired(self):
        g=PackedGateway(Encoder(4),Receiver())
        self.assertEqual(g.ingest(b"bad",1)["status"],"invalid")
        self.assertEqual(g.ingest(Packet(1,1,0,10,b'a'*3).encode(),1)["status"],"invalid_representation")
        self.assertEqual(g.ingest(Packet(1,1,0,10,b'a'*8).encode(),11)["status"],"late")
if __name__=="__main__": unittest.main()
