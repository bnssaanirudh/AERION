import unittest

from aerion.recovery import DelayEstimate, Window, trace, transmit


class RecoveryTests(unittest.TestCase):
    def send(self, w, mode="retry8", est=None):
        return transmit(0, b"abcdefgh", w, mode, est or DelayEstimate())

    def test_first_loss_recovered_once(self):
        self.assertEqual(self.send(Window(32000, 10, True, False)),
                         (b"abcdefgh", 110, 128, 36, 1))

    def test_no_feedback_no_retry(self):
        self.assertEqual(self.send(Window(32000, 10, True, False), "fixed8"),
                         (None, None, 64, 0, 0))

    def test_duplicate_does_not_replace_original(self):
        # Original arrives at 84 ms and ACK arrives after timeout.
        self.assertEqual(self.send(Window(8000, 20, False, False)),
                         (b"abcdefgh", 84, 128, 72, 1))

    def test_expiry_applies_to_both_attempts(self):
        self.assertEqual(self.send(Window(3000, 10, False, False)),
                         (None, None, 128, 72, 1))

    def test_deadline_boundary(self):
        self.assertEqual(self.send(Window(4000, 22, False, True), "fixed8")[1], 150)
        self.assertIsNone(self.send(Window(4000, 23, False, True), "fixed8")[1])

    def test_tight_budget_prevents_retry(self):
        self.assertEqual(self.send(Window(32000, 10, True, False),
                                   est=DelayEstimate(80, 100, 0))[2:], (64, 0, 0))

    def test_slow_link_reprobes_and_recovers(self):
        est = DelayEstimate(160, 200, 1)
        w = Window(32000, 10, False, False)
        for _ in range(4):
            self.assertEqual(self.send(w, est=est)[2], 0)
        self.assertEqual(self.send(w, est=est)[1], 26)
        self.assertTrue(est.admit(150))

    def test_loss_gives_no_timing_sample(self):
        est = DelayEstimate()
        self.send(Window(32000, 10, True, True), est=est)
        self.assertEqual(est, DelayEstimate())

    def test_trace_is_repeatable(self):
        self.assertEqual(list(trace("burst", 10, 100)), list(trace("burst", 10, 100)))
