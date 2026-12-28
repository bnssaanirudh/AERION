import unittest
from aerion.protocol import Packet
from aerion.transport import Receiver, LinkEstimate, schedule
from aerion.demo import run

class ProtocolTests(unittest.TestCase):
    def packet(self,layer=0,size=64,deadline=150):
        return Packet(1,2,layer,deadline,b'x'*size)

    def test_roundtrip(self):
        p=self.packet()
        self.assertEqual(Packet.decode(p.encode()),p)

    def test_corruption(self):
        wire=bytearray(self.packet().encode())
        wire[-5]^=1
        with self.assertRaises(ValueError):
            Packet.decode(wire)
        self.assertEqual(Receiver().receive(wire,1),"invalid")

    def test_truncation(self):
        with self.assertRaises(ValueError):
            Packet.decode(self.packet().encode()[:-1])

    def test_base_admission(self):
        sends=schedule([self.packet(0),self.packet(1,128)],0,LinkEstimate(8000,20))
        self.assertEqual(len(sends),1)

    def test_no_room(self):
        self.assertEqual(schedule([self.packet()],0,LinkEstimate(1000,20)),[])

    def test_late(self):
        self.assertEqual(Receiver().receive(self.packet().encode(),151),"late")

    def test_out_of_order_and_duplicate(self):
        r=Receiver()
        self.assertEqual(r.receive(self.packet(1).encode(),10),"accepted")
        self.assertIsNone(r.representation(1,2,10))
        self.assertEqual(r.receive(self.packet().encode(),11),"accepted")
        self.assertEqual(len(r.representation(1,2,12)),2)
        self.assertEqual(r.receive(self.packet().encode(),13),"duplicate")
        self.assertIsNone(r.representation(1,2,151))

    def test_missing_layer(self):
        r=Receiver()
        for i in (0,2):
            r.receive(self.packet(i).encode(),12)
        self.assertEqual(len(r.representation(1,2,20)),1)

    def test_conflicting_deadline(self):
        r=Receiver()
        r.receive(self.packet().encode(),1)
        self.assertEqual(r.receive(self.packet(1,deadline=160).encode(),2),"conflict")

    def test_capacity(self):
        r=Receiver(capacity=1)
        r.receive(self.packet().encode(),1)
        self.assertEqual(r.receive(Packet(1,3,0,150,b'x').encode(),2),"capacity")

    def test_reproducibility(self):
        self.assertEqual(run(),run())
        for row in run():
            self.assertLessEqual(row['full_on_time'],row['usable_on_time'])

if __name__=='__main__':
    unittest.main()
