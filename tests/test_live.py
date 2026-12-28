import unittest
import numpy as np

from aerion.live import acknowledgement, validate, trial
from aerion.model import Encoder
from aerion.protocol import Packet


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.p = Packet(1, 2, 0, 150, bytes(8))
        self.ack = acknowledgement(self.p, 10, 3)

    def test_ack_boundary(self):
        self.assertEqual(validate(self.ack, self.p, 0, 150), (10, 3))
        self.assertIsNone(validate(self.ack, self.p, 0, 151))
        self.assertIsNone(validate(self.ack, self.p, 0, 9))

    def test_ack_identity(self):
        for stream, window, deadline in [(2,2,150), (1,3,150), (1,2,151)]:
            other = Packet(stream, window, 0, deadline, bytes(8))
            self.assertIsNone(validate(self.ack, other, 0, 12))

    def test_bad_ack(self):
        for wire in [b'', self.ack[:-1], self.p.encode(), acknowledgement(self.p, 10, 6)]:
            self.assertIsNone(validate(wire, self.p, 0, 12))

    def experiment(self, fault, budget=500, retry=True):
        return trial(Encoder(4), np.zeros((1,48),np.int8), [0], fault, retry, budget)

    def test_data_recovery(self):
        r = self.experiment("drop_data")
        self.assertEqual((r["confirmed"],r["retries"],r["inferences"]), (1,1,1))

    def test_ack_recovery(self):
        r = self.experiment("drop_ack")
        self.assertEqual((r["confirmed"],r["duplicates"],r["inferences"]), (1,1,1))
        self.assertEqual(r["application_bytes"], 113)

    def test_no_retry_does_not_imply_no_inference(self):
        r = self.experiment("drop_ack", 150, False)
        self.assertEqual((r["confirmed"],r["inferences"]), (0,1))

    def test_blackout_bounded(self):
        r = self.experiment("blackout", 250)
        self.assertEqual((r["confirmed"],r["sent"],r["inferences"]), (0,2,0))

    def test_short_budget_suppresses_retry(self):
        r = self.experiment("blackout", 40)
        self.assertEqual((r["confirmed"],r["sent"]), (0,1))
