"""A stalled engine is restarted once, however many requests notice it."""

import unittest

from ai_lab.gateway.progress import ProgressBook
from ai_lab.gateway.restart import StalledEngines
from tests.test_gateway import FakeOperations, quick, two_models


class StalledEnginesTests(unittest.TestCase):
    def test_the_first_report_restarts_and_the_rest_wait_for_it(self):
        restarted = []
        pending: list = []
        engines = StalledEngines(lambda instance, reason: restarted.append((instance, reason)),
                                 start=pending.append)
        self.assertTrue(engines.report("qwen", "engine stalled"))
        self.assertFalse(engines.report("qwen", "engine stalled"),
                         "a second request must not restart it again")
        self.assertTrue(engines.report("gemma", "engine stalled"), "another engine is its own")
        for work in pending:
            work()
        self.assertEqual(restarted, [("qwen", "engine stalled"), ("gemma", "engine stalled")])
        self.assertTrue(engines.report("qwen", "engine stalled"),
                        "once restarted, a later stall restarts it again")

    def test_a_restart_that_fails_does_not_block_the_next(self):
        def broken(instance, reason):
            raise RuntimeError("could not stop")

        pending: list = []
        engines = StalledEngines(broken, start=pending.append)
        engines.report("qwen", "engine stalled")
        with self.assertRaises(RuntimeError):
            pending.pop()()
        self.assertTrue(engines.report("qwen", "engine stalled"))

    def test_by_default_the_restart_runs_on_its_own_thread(self):
        import threading
        done = threading.Event()
        engines = StalledEngines(lambda instance, reason: done.set())
        engines.report("qwen", "engine stalled")
        self.assertTrue(done.wait(2.0))


class Refuses(FakeOperations):
    """The card's operations, whose stop fails."""

    def unload(self, instance_id):
        raise RuntimeError("systemd said no")


def in_flight(gateway) -> dict:
    """Requests in flight per loaded model, as the page reads them."""
    return {item["instance_id"]: item["in_flight"] for item in gateway.stats()["loaded"]}


class GatewayRestartTests(unittest.TestCase):
    def test_the_stalled_engine_is_stopped_and_its_watch_forgotten(self):
        operations = two_models(reviewer=True)
        gateway = quick(operations)
        book: ProgressBook = gateway.watches.book
        first = book.of("reviewer", 8083, dict)
        gateway.restart_stalled("reviewer", "engine stalled: it did no work for 61 s")
        self.assertEqual(operations.unloads, ["reviewer"])
        self.assertIsNot(book.of("reviewer", 8083, dict), first, "the counters start again")
        self.assertIn("reviewer restarted", gateway.stats()["last_error"])

    def test_only_the_stalled_engine_is_forgotten_the_others_keep_their_counts(self):
        # The line-by-line read's m2: a stall in one engine reset everything,
        # so a healthy model answering beside it lost its count and its place.
        gateway = quick(two_models(coder=True, reviewer=True))
        healthy, stalled = gateway.acquire("coder"), gateway.acquire("reviewer")
        self.assertEqual(in_flight(gateway), {"coder": 1, "reviewer": 1})
        gateway.restart_stalled("reviewer", "engine stalled")
        self.assertEqual(in_flight(gateway), {"coder": 1})
        stalled.release()                       # its place went with the restart
        self.assertEqual(in_flight(gateway), {"coder": 1})
        healthy.release()
        self.assertIsNotNone(gateway.replacements.since("reviewer", 0))
        self.assertIsNone(gateway.replacements.since("coder", 0))

    def test_a_stop_that_fails_is_said_and_the_queue_still_cleared(self):
        gateway = quick(Refuses(two_models(reviewer=True).instances()))
        stalled = gateway.acquire("reviewer")
        gateway.restart_stalled("reviewer", "engine stalled")
        self.assertIn("stopping reviewer failed", gateway.stats()["last_error"])
        # Its stop failed, so it is still on the card; the request's place went.
        self.assertEqual(in_flight(gateway), {"reviewer": 0})
        stalled.release()


if __name__ == "__main__":
    unittest.main()
