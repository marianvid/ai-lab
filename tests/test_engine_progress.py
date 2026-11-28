"""Telling a request parked in the engine from an engine that is stuck."""

import threading
import unittest

from ai_lab.engines.base import progress_reader
from ai_lab.gateway.progress import LONG_STEP_S, CardWatch, EngineProgress, EngineWatches, ProgressBook


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Reports:
    """The engine's `live` reports, one per reading; the last one repeats."""

    def __init__(self, *reports):
        self.reports = list(reports)
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.reports.pop(0) if len(self.reports) > 1 else self.reports[0]


def busy(work):
    return {"tokens_processed": work, "requests_running": 2, "requests_waiting": 5}


class EngineProgressTests(unittest.TestCase):
    def watch(self, *reports):
        clock = Clock()
        progress = EngineProgress(Reports(*reports), clock, read_every_s=2.0)
        return progress, clock

    def test_a_slow_engine_holds_up_only_the_caller_that_asked_it(self):
        # Audit m5: the reading happens outside the lock.
        asked, answer = threading.Event(), threading.Event()

        def slow():
            asked.set()
            answer.wait(5)
            return busy(100)

        progress = EngineProgress(slow, Clock(), read_every_s=2.0)
        first = threading.Thread(target=progress.idle_for)
        first.start()
        self.assertTrue(asked.wait(5))
        done = threading.Event()

        def second():
            progress.idle_for()
            done.set()

        other = threading.Thread(target=second)
        other.start()
        self.assertTrue(done.wait(2), "a second caller waited for the first one's reading")
        answer.set()
        first.join(5)
        other.join(5)

    def test_an_engine_that_keeps_working_is_never_idle(self):
        progress, clock = self.watch(busy(100), busy(200), busy(300), busy(400))
        for _ in range(4):
            self.assertLess(progress.idle_for(), 1.0)
            clock.now += 2.0

    def test_an_engine_with_work_and_no_progress_grows_idle(self):
        progress, clock = self.watch(busy(100))
        progress.idle_for()
        for _ in range(31):
            clock.now += 2.0
            idle = progress.idle_for()
        self.assertGreaterEqual(idle, 60.0)

    def test_an_engine_with_nothing_to_do_is_not_stuck(self):
        quiet = {"tokens_processed": 100, "requests_running": 0, "requests_waiting": 0}
        progress, clock = self.watch(quiet)
        for _ in range(40):
            clock.now += 2.0
            self.assertLess(progress.idle_for(), 1.0)

    def test_a_report_that_cannot_be_read_is_no_progress(self):
        progress, clock = self.watch(busy(100), {})
        progress.idle_for()
        for _ in range(31):
            clock.now += 2.0
            idle = progress.idle_for()
        self.assertGreaterEqual(idle, 60.0)

    def test_the_engine_is_read_at_most_every_few_seconds(self):
        reports = Reports(busy(100))
        clock = Clock()
        progress = EngineProgress(reports, clock, read_every_s=2.0)
        for _ in range(10):
            progress.idle_for()
            clock.now += 0.1
        self.assertEqual(reports.reads, 1)

    def test_a_watch_nobody_asked_for_a_while_starts_its_clock_again(self):
        # Idle for an hour with nobody asking, then a request arrives: the
        # engine has not processed it yet, which is not an hour of being stuck.
        progress, clock = self.watch(busy(100))
        progress.idle_for()
        clock.now += 3600.0
        self.assertLess(progress.idle_for(), 1.0)


class LongStepTests(unittest.TestCase):
    """24 November: a step of more than a minute at full power was taken for a stall."""

    def watch(self, working):
        clock, notes = Clock(), list[str]()
        card = CardWatch(lambda: working[0], notes.append, "qwen36-nvfp4")
        progress = EngineProgress(Reports(busy(100)), clock, read_every_s=2.0, card=card)
        progress.idle_for()
        return progress, clock, notes

    @staticmethod
    def wait(progress, clock, seconds):
        idle = 0.0
        for _ in range(int(seconds / 2.0)):
            clock.now += 2.0
            idle = progress.idle_for()
        return idle

    def test_a_working_card_is_a_long_step_said_once(self):
        progress, clock, notes = self.watch([True])
        self.assertLess(self.wait(progress, clock, 180), 3.0)
        self.assertEqual(len(notes), 1)
        self.assertIn("qwen36-nvfp4 counted no token for 60 s", notes[0])

    def test_an_idle_card_is_a_stall_as_before(self):
        progress, clock, notes = self.watch([False])
        self.assertGreaterEqual(self.wait(progress, clock, 62), 60.0)
        self.assertEqual(notes, [])

    def test_the_card_going_quiet_starts_the_stall_clock(self):
        working = [True]
        progress, clock, _ = self.watch(working)
        self.wait(progress, clock, 120)
        working[0] = False
        idle = self.wait(progress, clock, 62)
        self.assertGreaterEqual(idle, 60.0)
        self.assertLess(idle, 66.0)

    def test_a_step_past_the_ceiling_is_stuck_whatever_the_card_draws(self):
        progress, clock, _ = self.watch([True])
        self.assertLess(self.wait(progress, clock, LONG_STEP_S - 2), 3.0)
        self.assertGreaterEqual(self.wait(progress, clock, 62), 60.0)

    def test_a_counted_token_ends_the_long_step(self):
        reports = Reports(busy(100), busy(100), busy(200), busy(200))
        clock, notes = Clock(), list[str]()
        progress = EngineProgress(reports, clock, read_every_s=2.0,
                                  card=CardWatch(lambda: True, notes.append))
        progress.idle_for()
        clock.now += 2.0
        progress.idle_for()
        clock.now += 2.0
        self.assertLess(progress.idle_for(), 1.0)

    def test_the_watches_pass_the_card_on_to_every_engine(self):
        clock = Clock()
        watches = EngineWatches(lambda *_: None, clock)
        notes: list[str] = []
        watches.watch_card(lambda: True, notes.append)
        progress = watches.of({"id": "gemma26-nvfp4", "port": 8001}, Reports(busy(5)))
        assert progress is not None
        progress.idle_for()
        for _ in range(40):
            clock.now += 2.0
            self.assertLess(progress.idle_for(), 3.0)
        self.assertEqual(len(notes), 1)


class ProgressBookTests(unittest.TestCase):
    def test_one_watch_per_engine_port_shared_by_every_request(self):
        book = ProgressBook(Clock())
        first = book.of("qwen", 8141, dict)
        self.assertIs(book.of("qwen", 8141, dict), first)
        self.assertIsNot(book.of("qwen", 8142, dict), first)


class ProgressReaderTests(unittest.TestCase):
    def test_an_engine_without_counters_has_no_reader(self):
        self.assertIsNone(progress_reader(object(), 8141))

    def test_the_reader_never_raises(self):
        class Broken:
            def progress(self, port):
                raise OSError("refused")

        read = progress_reader(Broken(), 8141)
        assert read is not None
        self.assertEqual(read(), {})

    def test_the_reader_passes_the_engines_report_on(self):
        class Engine:
            def progress(self, port):
                return {"tokens_processed": port}

        read = progress_reader(Engine(), 8141)
        assert read is not None
        self.assertEqual(read(), {"tokens_processed": 8141})


if __name__ == "__main__":
    unittest.main()
