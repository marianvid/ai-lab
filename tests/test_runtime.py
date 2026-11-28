import time
import unittest
from typing import cast

from ai_lab.config.policy import RuntimeLimits
from ai_lab.config.store import Instance
from ai_lab.events import EventBus
from ai_lab.engines.text.llamacpp import LlamaCppEngine
from ai_lab.engines.text.vllm import VllmEngine
from ai_lab.hosts.base import Host
from ai_lab.runtime.core import Runtime
from ai_lab.types import (AcceleratorSnapshot, Format, ModelFile, ModelSet, Phase,
                          ProcessStatus, RuntimeEvent)

from tests.support import FakeEngine, FakeHost


def instance(identifier="qwen", port=8080):
    return Instance(id=identifier, engine="fake",
                    model_id="repo/qwen", port=port)


def model(name="qwen"):
    return ModelSet(id=f"repo/{name}", name=name, format=Format.GGUF,
                    entrypoint=f"/models/{name}.gguf",
                    files=(ModelFile(f"/models/{name}.gguf", 100),))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.subscription = self.bus.subscribe()

    def runtime(self, host):
        return Runtime(host, self.bus, sample_interval_s=0)

    def phases(self, operation):
        return [step.phase for step in operation.steps]

    def _load(self, host, engine=None, model_name="qwen"):
        engine = engine or FakeEngine(host=host)
        return self.runtime(host).load(instance(), model(model_name), engine)

    def test_a_load_walks_every_phase_in_order(self):
        operation = self._load(FakeHost())
        self.assertTrue(operation.ok)
        self.assertEqual(self.phases(operation),
                         [Phase.STARTING, Phase.PROCESS_UP, Phase.READY])

    def test_each_phase_carries_a_time(self):
        operation = self._load(FakeHost())
        times = [step.elapsed_ms for step in operation.steps]
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(operation.total_ms, times[-1])

    def test_the_engine_command_reaches_the_host(self):
        host = FakeHost()
        self._load(host)
        self.assertEqual(len(host.started), 1)
        self.assertIn("/models/qwen.gguf", host.started[0].argv)
        self.assertEqual(host.started[0].instance_id, "qwen")

    def test_ready_is_awaited_not_assumed(self):
        """The process being up is not the same as the weights being loaded."""
        host = FakeHost()
        engine = FakeEngine(ready_after=4, host=host)
        operation = self.runtime(host).load(instance(), model(), engine)
        self.assertTrue(operation.ok)
        self.assertGreaterEqual(engine.probes, 4)

    def test_a_failing_plan_is_reported_not_raised(self):
        class Broken(FakeEngine):
            def plan(self, model, port, params):
                raise ValueError("model is missing a shard")

        operation = self.runtime(FakeHost()).load(instance(), model(), Broken())
        self.assertFalse(operation.ok)
        self.assertEqual(operation.error, "model is missing a shard")
        self.assertEqual(self.phases(operation)[-1], Phase.FAILED)


class UnloadTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()

    def test_an_unload_waits_for_memory_to_settle(self):
        """A process exiting and its memory coming back are different moments."""
        host = FakeHost(memory_curve=[20000, 20000, 12000, 4000, 400, 400, 400, 400])
        host.running.add("qwen")
        runtime = Runtime(host, self.bus, sample_interval_s=0)
        operation = runtime.unload("qwen")
        self.assertTrue(operation.ok)
        self.assertEqual([step.phase for step in operation.steps],
                         [Phase.STOPPING, Phase.PROCESS_GONE, Phase.MEMORY_RELEASED])
        self.assertEqual(host.stopped, ["qwen"])


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()

    def test_a_swap_unloads_then_loads_and_reports_one_total(self):
        host = FakeHost(memory_curve=[20000, 1000, 1000, 1000, 1000, 8000, 16000])
        host.running.add("qwen")
        operation = Runtime(host, self.bus, sample_interval_s=0).swap(
            instance(), model("gemma"), FakeEngine(host=host))
        self.assertTrue(operation.ok)
        self.assertEqual(operation.kind, "swap")
        phases = [step.phase for step in operation.steps]
        self.assertEqual(phases[0], Phase.STOPPING)
        self.assertEqual(phases[-1], Phase.READY)
        self.assertEqual(host.stopped, ["qwen"])
        self.assertEqual(len(host.started), 1)

    def test_swapping_into_an_idle_slot_skips_the_unload(self):
        host = FakeHost()
        operation = Runtime(host, self.bus, sample_interval_s=0).swap(
            instance(), model(), FakeEngine(host=host))
        self.assertTrue(operation.ok)
        self.assertEqual(host.stopped, [])
        self.assertEqual([step.phase for step in operation.steps][0], Phase.STARTING)


class EventTests(unittest.TestCase):
    def test_memory_readings_are_published_while_loading(self):
        bus = EventBus()
        subscription = bus.subscribe()
        host = FakeHost(memory_curve=[0, 4000, 12000, 22000])
        Runtime(host, bus, sample_interval_s=0).load(
            instance(), model(), FakeEngine(ready_after=3, host=host))
        stream = subscription.events(timeout=0.01)
        readings = []
        while True:
            event = next(stream)
            if event is None:
                break
            if isinstance(event, RuntimeEvent):
                readings.append(event.memory_used_mb)
        self.assertGreater(len(readings), 3)
        self.assertGreater(max(readings), 0)

    def test_the_last_operation_is_remembered(self):
        bus = EventBus()
        host = FakeHost()
        runtime = Runtime(host, bus, sample_interval_s=0)
        self.assertIsNone(runtime.last("qwen"))
        runtime.load(instance(), model(), FakeEngine(host=host))
        last = runtime.last("qwen")
        assert last is not None
        self.assertEqual(last["kind"], "load")
        self.assertTrue(last["ok"])


class StrangerOnThePortTests(unittest.TestCase):
    """Something else answering the port must not be reported as a load.

    Found in real use: an engine left behind by a previous manager kept its
    port, the readiness probe said yes, and a load that never happened was
    reported as a 42 ms success.
    """

    def setUp(self):
        self.bus = EventBus()

    def test_a_load_over_a_stranger_is_refused(self):
        class AlwaysReady(FakeEngine):
            def ready(self, port):
                return True

        host = FakeHost()
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), model(), AlwaysReady())
        self.assertFalse(operation.ok)
        self.assertIn("already answering", operation.error)
        self.assertEqual(host.started, [])

    def test_our_own_running_instance_is_not_mistaken_for_a_stranger(self):
        host = FakeHost()
        host.running.add("qwen")
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), model(), FakeEngine(host=host))
        self.assertTrue(operation.ok, operation.error)


class PerInstanceMemoryTests(unittest.TestCase):
    """The bar must follow one model, not the whole card.

    Found in use: unloading Gemma while Qwen stayed resident left Gemma's bar
    sitting at 64%, because the readings were the card total and Qwen still
    held 21 GB of it.
    """

    def setUp(self):
        self.bus = EventBus()
        self.subscription = self.bus.subscribe()

    def drain(self):
        """Only the progress events; the stream also carries change notices."""
        stream = self.subscription.events(timeout=0.01)
        events = []
        while (event := next(stream)) is not None:
            if isinstance(event, RuntimeEvent):
                events.append(event)
        return events

    def test_unloading_one_model_ignores_what_another_still_holds(self):
        host = FakeHost(memory_curve=[3500, 0, 0, 0, 0, 0], other_models_mb=21000)
        host.running.add("qwen")
        operation = Runtime(host, self.bus, sample_interval_s=0).unload("qwen")
        self.assertTrue(operation.ok)
        final = self.drain()[-1]
        self.assertEqual(final.memory_used_mb, 0.0)          # this model: gone
        self.assertEqual(final.accelerator_used_mb, 21000)   # the other one: still there

    def test_a_load_reports_this_instance_rising(self):
        host = FakeHost(memory_curve=[0, 1000, 3500], other_models_mb=21000)
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), model(), FakeEngine(ready_after=3, host=host))
        self.assertTrue(operation.ok, operation.error)
        readings = [event.memory_used_mb for event in self.drain()]
        self.assertEqual(readings[0], 0.0)                   # before the process exists
        self.assertGreater(max(readings), 0)

    def test_the_whole_card_is_still_reported_for_context(self):
        host = FakeHost(memory_curve=[3500], other_models_mb=21000)
        host.running.add("qwen")
        Runtime(host, self.bus, sample_interval_s=0).unload("qwen")
        self.assertTrue(all(event.accelerator_used_mb >= 21000 for event in self.drain()))


class ModelThatDoesNotFitTests(unittest.TestCase):
    """A model too large for the free memory must fail quickly and explain why.

    Found in use: llama-server exited after two seconds with a clear message in
    its own log, and the manager sat waiting out its fifteen-minute timeout.
    """

    def setUp(self):
        self.bus = EventBus()

    def test_refused_before_anything_starts_when_the_weights_cannot_fit(self):
        host = FakeHost(total_mb=32000, other_models_mb=28000)
        big = ModelSet(id="r/big", name="big", format=Format.GGUF,
                       entrypoint="/models/big.gguf",
                       files=(ModelFile("/models/big.gguf", 20 * 1024**3),))
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), big, FakeEngine(host=host))
        self.assertFalse(operation.ok)
        self.assertIn("only", operation.error)
        self.assertIn("free on the card", operation.error)
        self.assertEqual(host.started, [], "nothing should have been started")

    def test_the_refusal_offers_the_split_as_a_way_out(self):
        host = FakeHost(total_mb=32000, other_models_mb=28000)
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), self.big(), FakeEngine(host=host))
        self.assertFalse(operation.ok)
        self.assertIn("choose a smaller one", operation.error)
        self.assertIn("system memory", operation.error)

    def test_a_deliberate_split_is_not_refused(self):
        """A model larger than the card runs when you asked for it to be split.

        It is slow — most of the weights sit in system memory and are reached
        over the link — but it is a choice, and refusing it would be answering
        a question nobody asked.
        """
        host = FakeHost(total_mb=32000, other_models_mb=28000)
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), self.big(),
            FakeEngine(host=host, splits_across_cpu=True))
        self.assertTrue(operation.ok, operation.error)
        self.assertEqual(len(host.started), 1)

    @staticmethod
    def big():
        return ModelSet(id="r/big", name="big", format=Format.GGUF,
                        entrypoint="/models/big.gguf",
                        files=(ModelFile("/models/big.gguf", 20 * 1024**3),))

    def test_an_engine_that_dies_mid_load_fails_at_once(self):
        class DiesOnStart(FakeHost):
            def start(self, spec):
                super().start(spec)
                self.running.discard(spec.instance_id)   # exits immediately

        host = DiesOnStart()
        host.log_lines = ["load_model: failed to load model, out of memory"]
        started = time.monotonic()
        runtime = Runtime(host, self.bus, sample_interval_s=0,
                          limits=RuntimeLimits(start_s=0.5, load_s=0.5))
        operation = runtime.load(instance(), model(), FakeEngine(host=host))
        self.assertFalse(operation.ok)
        self.assertLess(time.monotonic() - started, 5, "should not wait out the timeout")
        self.assertIn("out of memory", operation.error)

    def test_the_engines_own_error_line_is_reported(self):
        class DiesAfterStart(FakeHost):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._checks = 0

            def status(self, instance_id):
                self._checks += 1
                if self._checks > 2:
                    self.running.discard(instance_id)
                return super().status(instance_id)

        host = DiesAfterStart()
        host.log_lines = ["ggml_backend_cuda_buffer_type_alloc_buffer: "
                          "allocating 20480.00 MiB on device 0: cudaMalloc failed: out of memory"]
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), model(), FakeEngine(ready_after=99, host=host))
        self.assertFalse(operation.ok)
        self.assertIn("out of memory", operation.error)


class TimeoutTests(unittest.TestCase):
    """Starting a process and loading weights get separate limits."""

    def test_a_process_that_never_appears_gives_up_on_the_start_limit(self):
        class NeverStarts(FakeHost):
            def start(self, spec):
                self.started.append(spec)      # accepted, but never runs

        host = NeverStarts()
        host.log_lines = ["unit failed to execute: no such file"]
        started = time.monotonic()
        operation = Runtime(host, EventBus(), sample_interval_s=0,
                            limits=RuntimeLimits(start_s=0.3)).load(
            instance(), model(), FakeEngine(host=host))
        self.assertFalse(operation.ok)
        self.assertLess(time.monotonic() - started, 3)
        self.assertIn("no such file", operation.error)


class FailedLoadTests(unittest.TestCase):
    """A load that fails leaves nothing behind (the line-by-line read's m10, m11)."""

    def test_a_load_that_times_out_stops_its_process_and_claims_no_settings(self):
        host = FakeHost()
        runtime = Runtime(host, EventBus(), sample_interval_s=0,
                          limits=RuntimeLimits(load_s=0.2))
        operation = runtime.load(instance(), model(), FakeEngine(ready_after=10**12, host=host))
        self.assertFalse(operation.ok)
        self.assertEqual(host.stopped, ["qwen"], "the engine still filling the card")
        self.assertFalse(host.status("qwen").running)
        self.assertIsNone(runtime.started_with("qwen"))

    def test_an_engine_that_exits_during_the_readiness_wait_leaves_nothing_behind(self):
        # The reviewer's item 20: only the timeout branch was checked for this.
        class DiesWhileLoading(FakeHost):
            def __init__(self):
                super().__init__()
                self.checks = 0

            def status(self, instance_id):
                self.checks += 1
                if self.checks > 2:
                    self.running.discard(instance_id)     # the process exits on its own
                return super().status(instance_id)

        host = DiesWhileLoading()
        host.log_lines = ["error loading model"]
        runtime = Runtime(host, EventBus(), sample_interval_s=0)
        operation = runtime.load(instance(), model(), FakeEngine(ready_after=10**12, host=host))
        self.assertFalse(operation.ok)
        self.assertIn("error loading model", operation.error)
        self.assertEqual(host.stopped, ["qwen"], "its unit was not stopped after it exited")
        self.assertFalse(host.status("qwen").running)
        self.assertIsNone(runtime.started_with("qwen"))

    def test_a_load_that_answers_claims_the_settings_it_started_with(self):
        host = FakeHost()
        runtime = Runtime(host, EventBus(), sample_interval_s=0)
        operation = runtime.load(instance(), model(), FakeEngine(ready_after=0, host=host))
        self.assertTrue(operation.ok, operation.error)
        self.assertEqual(runtime.started_with("qwen"), instance().params)

    def test_a_refused_load_claims_no_settings(self):
        host = FakeHost()
        runtime = Runtime(host, EventBus(), sample_interval_s=0)
        # Something else already answers the port (an engine not tied to this
        # host answers at once): the load is refused before anything starts.
        engine = FakeEngine(ready_after=0)
        operation = runtime.load(instance(), model(), engine)
        self.assertFalse(operation.ok)
        self.assertIsNone(runtime.started_with("qwen"))
        self.assertEqual(host.started, [], "nothing was started")


class FailureMessageTests(unittest.TestCase):
    """The message must quote the engine, not the supervisor.

    systemd's own summary lines come last in the journal and say only that a
    process exited, which is exactly what the user already knows.
    """

    def load_with_logs(self, log_lines):
        class DiesAfterStart(FakeHost):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._checks = 0

            def status(self, instance_id):
                self._checks += 1
                if self._checks > 2:
                    self.running.discard(instance_id)
                return super().status(instance_id)

        host = DiesAfterStart()
        host.log_lines = log_lines
        return Runtime(host, EventBus(), sample_interval_s=0).load(
            instance(), model(), FakeEngine(ready_after=99, host=host))

    def test_the_supervisors_summary_is_skipped(self):
        operation = self.load_with_logs([
            "llama_model_load: error loading model: unable to allocate buffer",
            "ai-lab-engine@qwen.service: Main process exited, code=exited",
            "ai-lab-engine@qwen.service: Failed with result 'exit-code'.",
        ])
        self.assertIn("unable to allocate buffer", operation.error)
        self.assertNotIn("exit-code", operation.error)

    def test_an_unreadable_journal_says_how_to_fix_it(self):
        operation = self.load_with_logs([])
        self.assertIn("systemd-journal", operation.error)


class ProgressBarTests(unittest.TestCase):
    """The bar reports how far the operation has got, not how full the card is.

    Memory occupancy makes a poor bar: a 4 GB model on a 32 GB card would show
    13% while being completely loaded.
    """

    def setUp(self):
        self.bus = EventBus()
        self.subscription = self.bus.subscribe()

    def drain(self):
        """Only the progress events; the stream also carries change notices."""
        stream = self.subscription.events(timeout=0.01)
        events = []
        while (event := next(stream)) is not None:
            if isinstance(event, RuntimeEvent):
                events.append(event)
        return events

    def four_gb_model(self):
        return ModelSet(id="r/m", name="m", format=Format.GGUF,
                        entrypoint="/models/m.gguf",
                        files=(ModelFile("/models/m.gguf", 4 * 1024**3),))

    def test_a_load_runs_from_nearly_zero_to_one(self):
        host = FakeHost(memory_curve=[0, 1024, 2048, 4096], total_mb=32000)
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), self.four_gb_model(), FakeEngine(ready_after=4, host=host))
        self.assertTrue(operation.ok, operation.error)
        values = [event.progress for event in self.drain()]
        self.assertLess(values[0], 0.1)
        self.assertEqual(values[-1], 1.0)
        self.assertEqual(values, sorted(values), "progress must not go backwards")

    def test_a_small_model_still_reaches_a_hundred_percent(self):
        """The point of the change: occupancy would have stopped at 13%."""
        host = FakeHost(memory_curve=[0, 4096], total_mb=32000)
        Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), self.four_gb_model(), FakeEngine(ready_after=2, host=host))
        self.assertEqual(self.drain()[-1].progress, 1.0)

    def test_an_unload_also_runs_up_to_one_as_memory_falls(self):
        host = FakeHost(memory_curve=[4096, 2048, 0, 0, 0, 0], total_mb=32000)
        host.running.add("qwen")
        operation = Runtime(host, self.bus, sample_interval_s=0).unload("qwen")
        self.assertTrue(operation.ok)
        values = [event.progress for event in self.drain()]
        self.assertEqual(values[-1], 1.0)
        self.assertEqual(values, sorted(values))

    def test_a_swap_is_one_bar_across_both_halves(self):
        host = FakeHost(memory_curve=[4096, 0, 0, 0, 0, 0, 2048, 4096], total_mb=32000)
        host.running.add("qwen")
        operation = Runtime(host, self.bus, sample_interval_s=0).swap(
            instance(), self.four_gb_model(), FakeEngine(ready_after=8, host=host))
        self.assertTrue(operation.ok, operation.error)
        values = [event.progress for event in self.drain()]
        self.assertEqual(values[-1], 1.0)
        self.assertEqual(values, sorted(values), "one continuous bar, not two")

    def test_a_failure_leaves_the_bar_where_it_stopped(self):
        class DiesAfterStart(FakeHost):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._checks = 0

            def status(self, instance_id):
                self._checks += 1
                if self._checks > 2:
                    self.running.discard(instance_id)
                return super().status(instance_id)

        host = DiesAfterStart(total_mb=32000)
        host.log_lines = ["error loading model"]
        operation = Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), self.four_gb_model(), FakeEngine(ready_after=99, host=host))
        self.assertFalse(operation.ok)
        self.assertLess(self.drain()[-1].progress, 1.0)


class ChangeNoticeTests(unittest.TestCase):
    """The page is told when something moved, instead of asking every few seconds.

    Polling redrew the page whether or not anything had happened, which threw
    away whatever was half-typed or selected at the time.
    """

    def setUp(self):
        self.bus = EventBus()
        self.subscription = self.bus.subscribe()

    def notices(self):
        from ai_lab.types import ChangeEvent
        stream = self.subscription.events(timeout=0.01)
        topics = []
        while (event := next(stream)) is not None:
            if isinstance(event, ChangeEvent):
                topics.append(event.topic)
        return topics

    def test_a_finished_load_says_the_instances_moved(self):
        host = FakeHost()
        Runtime(host, self.bus, sample_interval_s=0).load(
            instance(), model(), FakeEngine(host=host))
        self.assertIn("instances", self.notices())

    def test_a_failed_load_says_so_too(self):
        """A failure changes the list as much as a success does."""
        class Broken(FakeEngine):
            def plan(self, model, port, params):
                raise ValueError("nope")

        Runtime(FakeHost(), self.bus, sample_interval_s=0).load(
            instance(), model(), Broken())
        self.assertIn("instances", self.notices())

    def test_an_unload_says_so(self):
        host = FakeHost()
        host.running.add("qwen")
        Runtime(host, self.bus, sample_interval_s=0).unload("qwen")
        self.assertIn("instances", self.notices())


class WhenTheWeightsWillNotFit(unittest.TestCase):
    """An engine that can split is let split; one that cannot is refused.

    llama.cpp measures the card at startup and puts on as many layers as fit.
    It knows something nothing outside it can: the weights are only the floor,
    and the cache on top varies by architecture — measured at 32k on the
    container, the gap between file size and card usage ran from -476 MiB to
    +6,663 across four models.
    """

    class Card:
        """A card with almost nothing free."""

        def __init__(self, free_mb=1000.0):
            self.free_mb = free_mb
            self.started = []

        def accelerator(self, pid=None):
            return AcceleratorSnapshot(
                available=True, name="Fake", kind="cuda",
                memory_kind="dedicated", memory_used_mb=32000.0 - self.free_mb,
                memory_total_mb=32000.0)

        def start(self, spec):
            self.started.append(spec)

        def status(self, instance_id):
            return ProcessStatus(running=True, pid=1)

        def stop(self, instance_id):
            pass

        def statuses(self, ids):
            return {name: ProcessStatus(running=True, pid=1) for name in ids}

    def _runtime(self, free_mb=1000.0):
        card = self.Card(free_mb)
        return card, Runtime(cast(Host, card), EventBus(), sample_interval_s=0)

    def _instance(self, **params):
        return Instance(id="big", engine="llamacpp", model_id="gguf/big/big",
                        port=8080, params={"gpu_layers": -1, **params})

    def _model(self, gigabytes=20):
        return ModelSet(id="gguf/big/big", name="big", format=Format.GGUF,
                        entrypoint="/models/gguf/big/big.gguf",
                        files=(ModelFile(path="big.gguf",
                                         size_bytes=gigabytes * 1024 ** 3),))

    def test_llama_cpp_is_told_to_split_rather_than_refused(self):
        card, runtime = self._runtime(free_mb=1000.0)
        params = runtime.checks.split_if_it_will_not_fit(
            self._instance(), self._model(), LlamaCppEngine(binary="/bin/true"))
        self.assertEqual(params["gpu_layers"], -2,
                         "it refused instead of letting llama.cpp fit it")

    def test_a_model_that_fits_is_left_exactly_as_configured(self):
        card, runtime = self._runtime(free_mb=30000.0)
        params = runtime.checks.split_if_it_will_not_fit(
            self._instance(), self._model(), LlamaCppEngine(binary="/bin/true"))
        self.assertEqual(params["gpu_layers"], -1,
                         "it split a model that would have fitted whole")

    def test_a_deliberate_layer_count_is_not_overridden(self):
        # Somebody who set 20 meant 20.
        card, runtime = self._runtime(free_mb=1000.0)
        params = runtime.checks.split_if_it_will_not_fit(
            self._instance(gpu_layers=20), self._model(),
            LlamaCppEngine(binary="/bin/true"))
        self.assertEqual(params["gpu_layers"], 20)

    def test_vllm_is_left_alone_because_it_cannot_split(self):
        # It either fits or it does not, and it says so itself, naming the
        # largest context that would have fitted.
        card, runtime = self._runtime(free_mb=1000.0)
        instance = Instance(id="big", engine="vllm", model_id="nvfp4/big/big",
                            port=8080, params={"gpu_memory_fraction": 0.9})
        params = runtime.checks.split_if_it_will_not_fit(
            instance, self._model(), VllmEngine(binary="/bin/true"))
        self.assertEqual(params, {"gpu_memory_fraction": 0.9})


class EditorPortTests(unittest.TestCase):
    """The model list says where each engine's own page listens."""

    def row(self, engine):
        runtime = Runtime(FakeHost(), EventBus(), sample_interval_s=0)
        return runtime.status(instance(port=8093), engine, ProcessStatus(running=False))

    def test_a_page_engine_is_its_port_plus_the_machines_offset(self):
        from ai_lab.engines.images.comfyui import ComfyUiEngine
        engine = ComfyUiEngine()
        self.assertEqual(self.row(engine)["editor_port"], 18093)
        engine.editor_port_offset = 2000
        self.assertEqual(self.row(engine)["editor_port"], 10093)

    def test_any_other_engine_is_its_own_port(self):
        self.assertEqual(self.row(FakeEngine(host=FakeHost()))["editor_port"], 8093)

    def test_the_row_says_whether_the_engine_serves_a_page(self):
        from ai_lab.engines.images.comfyui import ComfyUiEngine
        self.assertTrue(self.row(ComfyUiEngine())["has_page"])
        self.assertFalse(self.row(FakeEngine(host=FakeHost()))["has_page"])


if __name__ == "__main__":
    unittest.main()
