"""Starting the monitor where there is a card, and saying why not where there is none."""

import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
import unittest
from unittest import mock

from ai_lab.gpu_health.monitor import GpuHealthMonitor
from ai_lab.gpu_health.nvml import Nvml
from ai_lab.gpu_health.readings import Sample
from ai_lab.gpu_health.service import GpuHealth, log_channel

from .fakes import FakeLibrary


def no_driver():
    raise OSError("no library")


class Service(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_without_a_driver_it_only_says_so(self):
        health = GpuHealth.start({}, self.folder, lambda: ("", False), load=no_driver)
        self.assertEqual(health.status(), {"available": False, "reason": health.reason})
        self.assertEqual(health.summary()["health"], "unknown")
        self.assertIn("No NVIDIA driver", health.reason)
        with self.assertRaises(ValueError):
            health.report(7)
        health.stop()

    def test_switched_off(self):
        health = GpuHealth.start({"enabled": False}, self.folder, lambda: ("", False))
        self.assertIn("Switched off", health.status()["reason"])

    def test_a_bad_section_is_refused(self):
        with self.assertRaises(ValueError):
            GpuHealth.start({"sample": 1}, self.folder, lambda: ("", False))

    def test_with_a_card_every_call_answers(self):
        library = FakeLibrary()
        health = GpuHealth.start({"sample_s": 1}, self.folder, lambda: ("", False),
                                 load=lambda: Nvml(library))
        self.assertTrue(health.status()["available"])
        self.assertIn("points", health.history(1))
        self.assertIn("text", health.report(7))
        self.assertEqual(health.summary()["monitor"], "running")
        self.assertEqual(health.alerts(0)["alerts"], [])
        self.assertEqual(health.test_alarm()["events"][0]["message"],
                         "Test alarm from the GPU health page")
        with self.assertRaises(ValueError):
            health.reset_baseline("")
        self.assertIsNotNone(health.reset_baseline("new paste")["baseline_reset"])
        health.stop()
        assert health.monitor is not None
        self.assertFalse(health.monitor.running)

    def test_the_card_works_when_it_draws_near_its_limit(self):
        def health_with(sample: Any) -> GpuHealth:
            monitor = SimpleNamespace(steps=SimpleNamespace(last_sample=sample))
            return GpuHealth(cast(GpuHealthMonitor, monitor))

        now = time.time()
        # 24 November: one long step at 200 W of 200 W; the stuck engine at 60 W.
        self.assertTrue(health_with(Sample(ts=now, power_w=200.0, power_limit_w=200.0)).card_working())
        self.assertFalse(health_with(Sample(ts=now, power_w=60.0, power_limit_w=200.0)).card_working())
        # Nothing to tell from: an old reading, no power reading, no reading, no monitor.
        self.assertFalse(health_with(Sample(ts=now - 120, power_w=200.0,
                                            power_limit_w=200.0)).card_working())
        self.assertFalse(health_with(Sample(ts=now, power_limit_w=200.0)).card_working())
        self.assertFalse(health_with(None).card_working())
        self.assertFalse(GpuHealth(reason="no card").card_working())

    def test_the_newest_reading_is_kept_for_the_gateway(self):
        library = FakeLibrary()
        health = GpuHealth.start({"sample_s": 1}, self.folder, lambda: ("", False),
                                 load=lambda: Nvml(library))
        self.addCleanup(health.stop)
        assert health.monitor is not None
        health.monitor.steps.fast(time.time())
        self.assertIsNotNone(health.monitor.steps.last_sample)

    def test_the_log_channel_writes_one_line(self):
        with mock.patch("builtins.print") as printed:
            log_channel({"level": "critical", "kind": "event", "message": "Xid 79"})
        printed.assert_called_once_with("GPU health CRITICAL [event] Xid 79", flush=True)
