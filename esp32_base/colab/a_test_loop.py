"""Test of a_driver.run_loop's termination (no Colab, no audio): a queue with skipped and already-done items, a
fake sequence model. Run: A_CODE=../host $PY a_test_loop.py   (prints OK)"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A_CODE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
import a_driver as D  # noqa: E402


class FakeSeq:
    def __init__(self, epochs, start=0):
        self.epoch, self.epochs = start, epochs

    @property
    def finished(self):
        return self.epoch >= self.epochs

    def one_epoch(self):
        assert not self.finished
        self.epoch += 1
        return 0.5


def run(queue, skipped=(), done=(), cap=None, epochs=5, start=0, rpe=3):
    seq = FakeSeq(epochs, start)
    log = {"render": [], "epochs": 0, "finished": 0}

    def capped():
        return cap is not None and len(log["render"]) >= cap

    def render(sid, i):
        log["render"].append(sid)
    n = D.run_loop(queue, lambda s: s in skipped, lambda s: s in done, capped, render, seq,
                   lambda a: log.__setitem__("epochs", log["epochs"] + 1),
                   lambda: log.__setitem__("finished", log["finished"] + 1), renders_per_epoch=rpe)
    return n, log, seq


class TestLoop(unittest.TestCase):
    def test_the_crash_case(self):
        # render, render, then a skipped and a done item while no epoch is due: the old loop stopped here
        q = ["a", "b", "x", "d", "c", "e", "f", "g"]
        n, log, seq = run(q, skipped={"x"}, done={"d"}, epochs=4)
        self.assertEqual(n, len(q))                          # the whole queue was consumed
        self.assertEqual(log["render"], ["a", "b", "c", "e", "f", "g"])
        self.assertTrue(seq.finished)
        self.assertEqual(log["finished"], 1)                 # scored exactly once

    def test_only_skipped_and_done(self):
        n, log, seq = run(["x", "y", "d"], skipped={"x", "y"}, done={"d"}, epochs=3)
        self.assertEqual((n, log["render"], seq.epoch, log["finished"]), (3, [], 3, 1))

    def test_queue_ends_before_training(self):
        n, log, seq = run(["a", "b"], epochs=10)
        self.assertEqual((log["render"], seq.epoch, log["finished"]), (["a", "b"], 10, 1))

    def test_training_ends_before_queue(self):
        q = [str(i) for i in range(50)]
        n, log, seq = run(q, epochs=2)
        self.assertEqual(len(log["render"]), 50)
        self.assertEqual((seq.epoch, log["finished"]), (2, 1))

    def test_cap(self):
        q = [str(i) for i in range(50)]
        n, log, seq = run(q, cap=7, epochs=3)
        self.assertEqual(len(log["render"]), 7)
        self.assertTrue(seq.finished)

    def test_resume_finished_model(self):
        n, log, seq = run(["a", "d"], done={"d"}, epochs=3, start=3)  # checkpoint already at the end
        self.assertEqual((log["render"], log["epochs"], log["finished"]), (["a"], 0, 0))

    def test_epochs_interleave(self):
        q = [str(i) for i in range(9)]
        n, log, seq = run(q, epochs=30, rpe=3)
        self.assertEqual(seq.epoch, 30)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=1, exit=True)
