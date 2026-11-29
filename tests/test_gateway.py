"""The gateway, from an agent's side.

Each test names something an agent workflow would hit. The card is faked: what
matters is which entry gets loaded, what gets unloaded first, and that a request
in progress cannot have its model pulled out from under it.

The design being tested shares the card: each engine says how much its model
needs (`needs_mb`), models that fit beside what is loaded are loaded beside it,
and when room is short the ones used longest ago, idle before busy, make room
(`gateway/eviction.py`). The fake card here follows that arithmetic: each entry
has a size (20 GB unless a test says otherwise, so on the 32 GB fake card two
do not fit), and the card reads what the running entries hold.
"""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock
from typing import Any, cast

from ai_lab import budget
from ai_lab.engines.base import (ANTHROPIC_PATHS, OPENAI_PATHS, ParamSpec,
                                 validate)
from ai_lab.gateway.core import (CardBusyError, CouldNotLoadError, Gateway, GatewayLimits, NotConfiguredError,
                            ShapeNotServedError)
from ai_lab.gateway import loading
from ai_lab.gateway.resources import GatewayResources
from ai_lab.gateway.admission.scheduler import WillNotFitError
from ai_lab.gateway.stats import shapes_offered
from ai_lab.runtime.core import Operation
from ai_lab.types import AcceleratorSnapshot, Task


def loaded_names(gateway) -> list:
    """What is on the machine, as the page reads it.

    A list even while exactly one model is held, because that is the shape the
    report has: what is loaded is a set, and a test asserting on a single name
    would have to be rewritten when the set can hold two.
    """
    return [item["instance_id"] for item in gateway.stats()["loaded"]]


def until(condition, timeout=3.0):
    """Wait for `condition()`, polling; fail if it never holds (in place of a guessed sleep)."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the expected state never came")
        time.sleep(0.005)


def places(gateway) -> int:
    """How many requests the loaded model serves at once. Zero when none is."""
    loaded = gateway.stats()["loaded"]
    return loaded[0]["places"] if loaded else 0


# What an entry's model needs of the card unless a test says otherwise
# (`size_mb` on the entry): two do not fit on the 32 GB fake card.
SIZE_MB = 20000.0
CARD_MB = 32000.0


class FakeHost:
    """A card whose memory reading follows what is loaded, model by model.

    It reads what the running entries hold (their sizes, added up), so one
    model's memory coming back while another stays can be seen. Real hardware
    returns the memory a moment after a process exits. `lag` reproduces that:
    the first few readings after an unload still show what was there, so the
    gateway has something real to wait for.
    """

    def __init__(self, operations, lag=0):
        self.operations = operations
        self.lag = lag
        self.readings = 0
        self._last_used = 2.0

    def system_memory(self):
        """A machine with a separate pool, so the page has something to draw."""
        return 8000.0, 64000.0

    def accelerator(self):
        self.readings += 1
        held = sum(float(e.get("size_mb", SIZE_MB))
                   for e in self.operations.instances() if e["running"])
        used = min(CARD_MB, 2.0 + held)
        if self.lag > 0:
            # Still showing what was there before the unload.
            self.lag -= 1
            used = max(used, self._last_used)
        self._last_used = used
        return AcceleratorSnapshot(available=True, name="Fake", kind="cuda",
                                   memory_kind="dedicated",
                                   memory_used_mb=used, memory_total_mb=CARD_MB)


# The settings a fake engine takes. Few, but real ParamSpecs checked by the
# real `validate`, so a test about refusing a bad setting is testing the rule
# the interface uses rather than a stand-in for it.
FAKE_PARAMS = (
    ParamSpec("context_size", "Context size", "int", 32768,
              minimum=512, maximum=1048576, group="memory", help="How much."),
    ParamSpec("parallel", "Slots", "int", 1, minimum=1, maximum=64,
              group="memory", help="How many."),
)


class FakeEngine:
    """An engine that answers a stated set of request shapes, and nothing else."""

    def __init__(self, shapes):
        self._shapes = shapes

    def api_paths(self, task=None):
        return self._shapes

    def params(self):
        return FAKE_PARAMS

    def concurrency(self, params):
        """The real engines each spell this differently; the fake uses one name.

        What matters here is that the number comes from the engine rather than
        from the gateway guessing at a setting name.
        """
        return max(1, int(validate(FAKE_PARAMS, params)["parallel"]))

    def needs_mb(self, model, params, card_total_mb):
        """What the model needs, as every real engine answers: never "cannot say"."""
        return float(model.size_mb)


class FakeRegistry:
    """The two engines as they really differ: only one speaks both shapes."""

    ENGINES = {
        "llamacpp": FakeEngine(OPENAI_PATHS),
        "vllm": FakeEngine(OPENAI_PATHS + ANTHROPIC_PATHS),
    }

    def get(self, engine_id):
        try:
            return self.ENGINES[engine_id]
        except KeyError:
            raise KeyError(f"Unknown engine: {engine_id}") from None


class FakeOperations:
    """Just enough of Operations to drive the gateway."""

    def __init__(self, entries, lag=0):
        self.engines = FakeRegistry()
        self._entries = {e["id"]: dict(e) for e in entries}
        self.loads = []
        self.cheap_reads = 0
        self.load_settings = []
        self.unloads = []
        self.load_delay_s = 0.0
        self.host = FakeHost(self, lag=lag)
        # How much of the machine is held back for the machine. A number in
        # configuration, which is what Operations is the gateway's window onto.
        self.reserve = 0.0

    def reserve_mb(self) -> float:
        return self.reserve

    def engine(self, engine_id):
        return self.engines.get(engine_id)

    def accelerator(self):
        return self.host.accelerator()

    def machine_budget(self, card=None):
        return budget.of(self.host, self.reserve, card=card)

    def instances(self):
        return [dict(entry) for entry in self._entries.values()]

    def model_for(self, instance_id):
        """The entry's model, as the real Operations finds it: its size, and what it can do."""
        entry = self._entries[instance_id]
        return SimpleNamespace(size_mb=float(entry.get("size_mb", SIZE_MB)),
                               capabilities=frozenset(entry.get("capabilities", ())))

    def load(self, instance_id, settings=None):
        self.loads.append(instance_id)
        self.load_settings.append(settings)
        if self.load_delay_s:
            time.sleep(self.load_delay_s)
        entry = self._entries[instance_id]
        # What it is running with, when that is not what it is configured with
        # — the same thing the real runtime reports.
        active = {} if settings is None else {
            key: value for key, value in settings.items()
            if entry["params"].get(key) != value}
        entry.update(running=True, ready=True, active_params=active)
        return Operation(instance_id=instance_id, kind="load", ok=True, total_ms=1200)

    def configured(self):
        """Every entry, configuration only — no supervisor, no probe.

        Counted apart from `instances`, because the point of it is that it is
        the cheap question and the front door asks it on every request.
        """
        self.cheap_reads += 1
        return [{key: entry[key] for key in
                 ("id", "engine", "model_id", "port", "params")}
                for entry in self._entries.values()]

    def instance(self, instance_id):
        """One entry, configuration only — no supervisor, no probe.

        The real one reads the configuration file; this reads the same
        dictionary the fake keeps. Counted separately from `instances`, because
        the whole point of it is that it is the cheap question.
        """
        self.cheap_reads += 1
        entry = self._entries[instance_id]
        return {key: entry[key] for key in
                ("id", "engine", "model_id", "port", "params")}

    def effective_params(self, instance_id, settings):
        entry = self._entries[instance_id]
        engine = self.engines.get(entry["engine"])
        return validate(engine.params(), {**entry["params"], **settings})

    def unload(self, instance_id):
        self.unloads.append(instance_id)
        self._entries[instance_id].update(running=False, ready=False,
                                          active_params={})
        return Operation(instance_id=instance_id, kind="unload", ok=True)


def entry(identifier, model_id, port, running=False, engine="llamacpp"):
    """One configured entry, as the operations layer lists it."""
    return {"id": identifier, "model_id": model_id, "port": port,
            "engine": engine, "running": running, "ready": running,
            "params": {"context_size": 32768, "parallel": 1},
            "active_params": {},
            "enabled": True, "pid": None, "web_ui": False,
            "last_operation": None}


def two_models(lag=0, **running):
    return FakeOperations([
        entry("coder", "gguf/qwen/Qwen3.6-35B", 8080,
              running.get("coder", False)),
        entry("reviewer", "nvfp4/qwopus-27b", 8083,
              running.get("reviewer", False)),
    ], lag=lag)


QUICK = GatewayLimits(quiet_timeout_s=1.0, poll_s=0.001)


def quick(operations):
    """A gateway that does not sit through real waits in a test."""
    return Gateway(operations, QUICK)


class LazyWeights(GatewayResources):
    """The machine's own memory, every model needing 15 GB, and one stale reading.

    Some servers load their weights only on the first inference, so the
    reading taken right after such a load (the third reading of a first
    switch: before choosing, after the card goes quiet, after the load) still
    shows the card nearly empty.
    """

    STALE_READING = 3

    def __init__(self, operations):
        super().__init__(operations, QUICK.quiet_mb, QUICK.quiet_timeout_s, QUICK.poll_s)
        self.reads = 0

    def needs_mb(self, shape, card_total_mb):
        return 15000.0

    def read_pools(self):
        self.reads += 1
        pools = super().read_pools()
        if self.reads == self.STALE_READING:
            pools["card"]["available_mb"] = 31998.0
        return pools


class FullMachine(GatewayResources):
    """A machine with no room for anything, so every request is refused for the same reason.

    The one being asked for is far too big; what is already there is small, so
    taking it off frees nothing worth having. Both numbers matter: an earlier
    version of this test made every model want 30 GB, so unloading the loaded
    one appeared to free 30 GB and the refusal never happened.
    """

    def __init__(self, operations):
        super().__init__(operations, QUICK.quiet_mb, QUICK.quiet_timeout_s, QUICK.poll_s)

    def read_pools(self):
        return {"card": {"name": "card", "available_mb": 100.0,
                         "for_models_mb": 200.0, "total_mb": 32000.0}}

    def needs_mb(self, shape, card_total_mb):
        return 30000.0 if shape.instance_id == "reviewer" else 50.0


class NamingTests(unittest.TestCase):
    """One name, and it is the entry's id.

    It used to answer to four — the id, the label a person gave it, the model's
    path, and the file at the end of that path — and the first match won. Two
    entries pointing at one model with different settings is not a strange
    thing to want; it is what settings in a request are for. Both would have
    answered to the file's name, one would have won silently, and the request
    would have been served by the wrong entry.
    """

    def setUp(self):
        self.gateway = quick(two_models())

    def test_a_model_answers_to_its_id(self):
        self.assertEqual(self.gateway.resolve("coder")["id"], "coder")

    def test_the_id_is_matched_regardless_of_case(self):
        self.assertEqual(self.gateway.resolve("CODER")["id"], "coder")
        self.assertEqual(self.gateway.resolve("  coder ")["id"], "coder")

    def test_the_label_is_for_reading_and_is_not_a_name_to_send(self):
        with self.assertRaises(NotConfiguredError):
            self.gateway.resolve("Coding")

    def test_the_model_file_is_not_a_name_to_send(self):
        # The one that would have collided.
        with self.assertRaises(NotConfiguredError):
            self.gateway.resolve("Qwen3.6-35B")
        with self.assertRaises(NotConfiguredError):
            self.gateway.resolve("gguf/qwen/Qwen3.6-35B")

    def test_an_unknown_name_says_which_ones_are_known(self):
        with self.assertRaises(NotConfiguredError) as caught:
            self.gateway.resolve("gpt-4")
        message = str(caught.exception)
        self.assertIn("coder", message)
        self.assertIn("reviewer", message)
        self.assertNotIn("Coding", message, "it offered a name that will not work")

    def test_the_catalogue_lists_models_that_are_not_loaded(self):
        rows = self.gateway.catalogue()
        self.assertEqual([row["id"] for row in rows], ["coder", "reviewer"])
        self.assertFalse(any(row["loaded"] for row in rows))

    def test_the_catalogue_carries_no_second_name(self):
        # There is one name and it is the id. A label beside it became a second
        # way of saying the same thing, kept in step by hand.
        self.assertNotIn("name", self.gateway.catalogue()[0])


class DescribingTests(unittest.TestCase):
    """What a client can learn about a model without trying it."""

    class Model:
        def __init__(self, capabilities):
            self.capabilities = frozenset(capabilities)

    def operations(self, **params):
        operations = two_models()
        operations._entries["coder"]["task"] = "text-generation"
        operations._entries["coder"]["params"].update(params)
        operations._entries["coder"]["speech_form"] = {"not": "for text"}
        able = {"coder": {"images", "tools"}}
        operations.model_for = lambda instance_id: self.Model(able[instance_id])
        return operations

    def test_the_listing_says_what_each_model_can_do(self):
        rows = {row["id"]: row for row in quick(self.operations()).catalogue()}
        self.assertEqual(rows["coder"]["capabilities"], ["images", "tools"])
        self.assertEqual(rows["coder"]["task"], "text-generation")

    def test_a_model_whose_files_cannot_be_read_lists_nothing(self):
        # "reviewer" has no model in the fake: the listing must still come back.
        rows = {row["id"]: row for row in quick(self.operations()).catalogue()}
        self.assertEqual(rows["reviewer"]["capabilities"], [])

    class Withholding(FakeEngine):
        """An engine that says what it will not do, as vLLM and mlx-lm do."""

        def __init__(self, rule):
            super().__init__(OPENAI_PATHS)
            self.rule = rule

        def withholds(self, params):
            return self.rule(params)

    def with_engine(self, rule, **params):
        operations = self.operations(**params)
        engine = self.Withholding(rule)
        operations.engines = type("Registry", (), {
            "get": staticmethod(lambda engine_id: engine)})()
        return operations

    def test_text_only_takes_pictures_away(self):
        # vLLM's rule: "Text only" drops the picture reader.
        def rule(params):
            return {"images"} if params.get("language_model_only") else set()
        rows = {row["id"]: row for row in
                quick(self.with_engine(rule, language_model_only=True)).catalogue()}
        self.assertEqual(rows["coder"]["capabilities"], ["tools"])
        rows = {row["id"]: row for row in quick(self.with_engine(rule)).catalogue()}
        self.assertEqual(rows["coder"]["capabilities"], ["images", "tools"])

    def test_an_engine_that_never_reads_pictures_takes_them_away(self):
        # mlx-lm's rule: text only, whatever the model's files say.
        gateway = quick(self.with_engine(lambda params: {"images"}))
        rows = {row["id"]: row for row in gateway.catalogue()}
        self.assertEqual(rows["coder"]["capabilities"], ["tools"])

    def test_the_real_engines_say_what_they_withhold(self):
        from ai_lab.engines.base import withheld
        from ai_lab.engines.text.llamacpp import LlamaCppEngine
        from ai_lab.engines.text.mlxlm import MlxLmEngine
        from ai_lab.engines.text.vllm import VllmEngine
        self.assertEqual(withheld(MlxLmEngine(binary="python"), {}), {"images"})
        self.assertEqual(withheld(VllmEngine(binary="vllm"),
                                  {"language_model_only": True}), {"images"})
        self.assertEqual(withheld(VllmEngine(binary="vllm"), {}), frozenset())
        self.assertEqual(withheld(LlamaCppEngine(binary="llama-server"), {}),
                         frozenset())

    def test_what_an_engine_refuses_is_asked_of_the_engine(self):
        from ai_lab.engines.base import refused
        from ai_lab.engines.text.llamacpp import LlamaCppEngine

        class Broken:
            def refuses(self, params):
                raise RuntimeError("no answer")

        self.assertEqual(refused(LlamaCppEngine(binary="llama-server"), {}), frozenset())
        self.assertEqual(refused(Broken(), {}), frozenset(),
                         "an engine that cannot answer refuses nothing")

    def test_the_catalogue_names_the_refused_fields_of_an_entry(self):
        from ai_lab.engines.text.vllm import VllmEngine
        from ai_lab.gateway.catalogue import Catalogue

        class Operations:
            def engine(self, engine_id):
                if engine_id != "vllm":
                    raise KeyError(engine_id)
                return VllmEngine(binary="vllm")

        catalogue = Catalogue(cast(Any, Operations()))
        self.assertEqual(catalogue.refused_fields({"engine": "vllm"},
                                                  {"tokenizer_mode": "mistral"}),
                         {"chat_template_kwargs"})
        self.assertEqual(catalogue.refused_fields({"engine": "gone"}, {}), frozenset())

    def test_the_catalogue_knows_how_to_watch_an_entrys_engine(self):
        from ai_lab.engines.text.llamacpp import LlamaCppEngine
        from ai_lab.engines.text.vllm import VllmEngine
        from ai_lab.gateway.catalogue import Catalogue

        class Operations:
            def engine(self, engine_id):
                engines = {"vllm": VllmEngine(binary="vllm"),
                           "llamacpp": LlamaCppEngine(binary="llama-server")}
                return engines[engine_id]

        catalogue = Catalogue(cast(Any, Operations()))
        self.assertIsNotNone(catalogue.progress_reader({"engine": "vllm", "port": 9}))
        self.assertIsNone(catalogue.progress_reader({"engine": "llamacpp", "port": 9}))
        self.assertIsNone(catalogue.progress_reader({"engine": "gone", "port": 9}))
        self.assertTrue(Catalogue.writes_text({}))
        self.assertFalse(Catalogue.writes_text({"task": "speech-synthesis"}))

    def test_live_state_is_asked_of_the_engine_and_never_raises(self):
        from ai_lab.engines.base import live_state

        class Broken:
            def live(self, port):
                raise RuntimeError("no answer")

        self.assertEqual(live_state(object(), 1), {})
        self.assertEqual(live_state(Broken(), 1), {})

    def test_a_loaded_model_describes_its_pool_and_an_idle_one_does_not(self):
        from ai_lab.gateway.catalogue import Catalogue

        class Engine:
            def api_paths(self, task):
                return OPENAI_PATHS

            def live(self, port):
                return {"kv_cache_tokens": 130389, "kv_cache_used": 0.5, "port": port}

        class Operations:
            def __init__(self, running):
                self.entry = {"id": "q", "model_id": "nvfp4/q", "engine": "vllm",
                              "port": 8141, "running": running, "ready": running,
                              "params": {}}

            def instances(self):
                return [self.entry]

            def engine(self, engine_id):
                if engine_id != "vllm":
                    raise KeyError(engine_id)
                return Engine()

            def model_for(self, instance_id):
                raise KeyError(instance_id)

        loaded = Catalogue(cast(Any, Operations(True))).describe("q")
        self.assertEqual(loaded["live"], {"kv_cache_tokens": 130389,
                                          "kv_cache_used": 0.5, "port": 8141})
        idle = Catalogue(cast(Any, Operations(False))).describe("q")
        self.assertNotIn("live", idle)
        gone = Operations(True)
        gone.entry["engine"] = "gone"
        self.assertNotIn("live", Catalogue(cast(Any, gone)).describe("q"))

    def test_one_model_carries_its_settings_and_forms(self):
        row = quick(self.operations()).describe("CODER")
        self.assertEqual(row["id"], "coder")
        self.assertEqual(row["params"]["context_size"], 32768)
        self.assertIn("speech_form", row)

    def test_an_unknown_model_is_not_configured(self):
        with self.assertRaises(NotConfiguredError):
            quick(self.operations()).describe("gpt-4")

    def test_the_route_keeps_the_openai_shape(self):
        from ai_lab.api.routes.gateway import one_model
        gateway = quick(self.operations())
        listed = one_model(gateway.catalogue()[0])
        self.assertEqual(listed["object"], "model")
        self.assertEqual(listed["ai_lab"]["capabilities"], ["images", "tools"])
        self.assertNotIn("params", listed["ai_lab"], "the listing stays short")
        one = one_model(gateway.describe("coder"), detailed=True)
        self.assertIn("params", one["ai_lab"])
        self.assertEqual(one["ai_lab"]["model_id"], "gguf/qwen/Qwen3.6-35B")


class LoadingTests(unittest.TestCase):
    def test_asking_for_a_loaded_model_does_not_reload_it(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.port, 8080)
        self.assertEqual(operations.loads, [])
        self.assertEqual(operations.unloads, [])

    def test_asking_for_a_stopped_model_loads_it(self):
        operations = two_models()
        gateway = quick(operations)
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.port, 8080)
        self.assertEqual(operations.loads, ["coder"])

    def test_when_room_is_short_a_different_model_takes_the_loaded_ones_place(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(operations.unloads, ["coder"])
        self.assertEqual(operations.loads, ["reviewer"])

    def test_when_both_fit_both_stay(self):
        # Its mate: 10 GB each on the 32 GB card, so nothing has to go.
        operations = two_models(coder=True)
        for entry_id in ("coder", "reviewer"):
            operations._entries[entry_id]["size_mb"] = 10000.0
        gateway = quick(operations)
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(operations.unloads, [])
        self.assertEqual(operations.loads, ["reviewer"])
        self.assertEqual(sorted(loaded_names(gateway)), ["coder", "reviewer"])

    def test_switch_refreshes_memory_after_lazy_weight_load(self):
        operations = two_models()
        memory = LazyWeights(operations)
        gateway = Gateway(operations, QUICK, memory=memory)
        with gateway.acquire("coder"):
            pass
        # The server initially appeared to use almost no memory, then loaded
        # its weights during inference without a process change: the reading
        # taken right after its load (the third) said the card was nearly empty.
        self.assertEqual(memory.reads, LazyWeights.STALE_READING)
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(operations.unloads, ["coder"])
        self.assertEqual(operations.loads, ["coder", "reviewer"])

    def test_when_room_is_short_only_the_new_model_is_left_running(self):
        # Two left running (a manager restart) and a third that needs 20 GB:
        # not "one fewer than before" — one, full stop.
        operations = two_models(coder=True, reviewer=True)
        gateway = quick(operations)
        operations._entries["third"] = entry("third", "gguf/x/third", 8085)
        with gateway.acquire("third"):
            pass
        running = {i["id"] for i in operations.instances() if i["running"]}
        self.assertEqual(running, {"third"})

    def test_when_room_is_short_every_model_in_the_way_is_unloaded(self):
        # A manager restart can leave more than one engine up, holding more
        # than the card. Loading on top of what is left would not fit.
        operations = two_models(coder=True, reviewer=True)
        gateway = quick(operations)
        operations._entries["third"] = entry("third", "gguf/x/third", 8085)
        with gateway.acquire("third"):
            pass
        self.assertEqual(sorted(operations.unloads), ["coder", "reviewer"])

    def test_when_all_three_fit_none_is_unloaded(self):
        # The mate: 10 GB each, two running, the third fits beside them.
        operations = two_models(coder=True, reviewer=True)
        operations._entries["third"] = entry("third", "gguf/x/third", 8085)
        for entry_id in ("coder", "reviewer", "third"):
            operations._entries[entry_id]["size_mb"] = 10000.0
        gateway = quick(operations)
        with gateway.acquire("third"):
            pass
        self.assertEqual(operations.unloads, [])
        running = {i["id"] for i in operations.instances() if i["running"]}
        self.assertEqual(running, {"coder", "reviewer", "third"})

    def test_the_load_waits_until_the_card_has_actually_gone_quiet(self):
        # The driver hands memory back after the process exits, not with it.
        operations = two_models(lag=3, coder=True)
        gateway = quick(operations)
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(operations.loads, ["reviewer"])
        # It polled rather than loading straight into memory still held.
        self.assertGreater(operations.host.readings, 2)

    def test_a_card_that_never_goes_quiet_fails_with_a_readable_reason(self):
        operations = two_models(lag=10_000, coder=True)
        gateway = quick(operations)
        with self.assertRaises(CouldNotLoadError) as caught:
            gateway.acquire("reviewer")
        self.assertIn("still holds", str(caught.exception))
        self.assertEqual(operations.loads, [])

    def test_unified_memory_is_not_waited_on(self):
        # On an M3 Max there is no separate pool to come back.
        operations = two_models(coder=True)
        operations.host.accelerator = lambda: AcceleratorSnapshot(
            available=True, name="M3 Max", kind="metal", memory_kind="unified",
            memory_used_mb=48000.0, memory_total_mb=96000.0)
        gateway = quick(operations)
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(operations.loads, ["reviewer"])

    def test_a_model_that_will_not_start_raises_rather_than_hanging(self):
        operations = two_models()

        def refuse(instance_id, settings=None):
            operations.loads.append(instance_id)
            return Operation(instance_id=instance_id, kind="load", ok=False,
                             error="engine died during startup")
        operations.load = refuse
        gateway = quick(operations)
        with self.assertRaises(CouldNotLoadError) as caught:
            gateway.acquire("coder")
        self.assertIn("engine died", str(caught.exception))

    def test_a_failed_load_does_not_leave_the_gateway_blocked(self):
        # A switch that raises must release the card, or every later request
        # waits forever on a switch that already gave up.
        operations = two_models()
        original = operations.load
        operations.load = lambda i, s=None: Operation(instance_id=i, kind="load",
                                              ok=False, error="boom")
        gateway = quick(operations)
        with self.assertRaises(CouldNotLoadError):
            gateway.acquire("coder")
        operations.load = original
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.port, 8080)


class SequenceTests(unittest.TestCase):
    def test_a_switch_waits_for_the_request_that_is_still_running(self):
        # An agent streaming a long answer must not have its model unloaded
        # underneath it.
        operations = two_models(coder=True)
        gateway = quick(operations)
        order = []

        lease = gateway.acquire("coder")

        def switch():
            with gateway.acquire("reviewer"):
                order.append("switched")

        thread = threading.Thread(target=switch)
        thread.start()
        until(lambda: gateway.stats()["waiting"] == 1)       # the switch is queued
        order.append("first request still going")
        lease.__exit__()
        thread.join(timeout=5)

        self.assertEqual(order, ["first request still going", "switched"])

    def test_with_one_place_two_requests_for_the_same_model_take_turns(self):
        # The entry serves one request at a time (`parallel` is 1, so the
        # engine has one place): the second waits for the first, even though
        # no switch is needed.
        operations = two_models(coder=True)
        gateway = quick(operations)
        order = []
        first = gateway.acquire("coder")

        def second():
            with gateway.acquire("coder"):
                order.append("second")

        thread = threading.Thread(target=second)
        thread.start()
        until(lambda: gateway.stats()["waiting"] == 1)       # the second is queued
        order.append("first")
        first.__exit__()
        thread.join(timeout=5)
        self.assertEqual(order, ["first", "second"])

    def test_several_requests_arriving_together_load_the_model_once(self):
        operations = two_models()
        operations.load_delay_s = 0.02
        gateway = quick(operations)

        def ask():
            with gateway.acquire("coder"):
                time.sleep(0.01)

        threads = [threading.Thread(target=ask) for _ in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(operations.loads, ["coder"])
        self.assertEqual(operations.unloads, [])


class ReportingTests(unittest.TestCase):
    def test_switches_are_counted_so_thrashing_can_be_seen(self):
        operations = two_models()
        gateway = quick(operations)
        for wanted in ("coder", "reviewer", "coder"):
            with gateway.acquire(wanted):
                pass
        stats = gateway.stats()
        self.assertEqual(stats["switches"], 3)
        self.assertGreaterEqual(stats["requests_per_minute"], 3)

    def test_a_lifetime_total_of_requests_is_not_reported(self):
        # It grows while you watch it and means the same at 40 as at 40,000.
        # A rate stays comparable to itself.
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"):
            pass
        self.assertNotIn("requests", gateway.stats())

    def test_the_share_of_working_time_spent_loading(self):
        # Against the wall clock, a machine idle overnight reports a
        # flattering number for a workflow that spends its life swapping. This
        # is of the time it was working — answering or loading.
        gateway = quick(two_models())
        with gateway.acquire("coder"):
            pass
        share = gateway.stats()["switching_share"]
        self.assertGreater(share, 0.0)
        self.assertLessEqual(share, 100.0)

    def test_nothing_working_is_reported_as_no_share_rather_than_a_crash(self):
        self.assertEqual(quick(two_models()).stats()["switching_share"], 0.0)

    def test_time_to_the_first_token_is_averaged_per_model(self):
        # Never across models. A 3B and a 35B differ by an order of magnitude,
        # so one average over both describes neither — with a single model on
        # the machine it was right by accident.
        gateway = quick(two_models(coder=True))
        gateway.first_token(0.4, "coder")
        gateway.first_token(0.6, "coder")
        gateway.first_token(9.0, "reviewer")
        loaded = gateway.stats()["loaded"][0]
        self.assertEqual(loaded["instance_id"], "coder")
        self.assertEqual(loaded["first_token_s"], 0.5,
                         "the other model's 9 seconds leaked into this average")

    def test_no_streamed_request_yet_reports_nothing_rather_than_dividing(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"):
            pass
        self.assertEqual(gateway.stats()["loaded"][0]["first_token_s"], 0.0)

    def test_the_request_rate_is_reported_per_model_as_well_as_in_total(self):
        # The total answers "how busy is this machine"; the split answers
        # "which of these is carrying it", which is what decides which one is
        # worth keeping loaded.
        gateway = quick(two_models(coder=True))
        for _ in range(3):
            with gateway.acquire("coder"):
                pass
        stats = gateway.stats()
        self.assertEqual(stats["requests_per_minute"], 3)
        self.assertEqual(stats["loaded"][0]["requests_per_minute"], 3)

    def test_there_is_no_average_switch_any_more(self):
        # It said nothing anybody acted on: a number that mixes a load with an
        # unload, over runs that differ by a factor of ten.
        self.assertNotIn("average_switch_s", quick(two_models()).stats())

    def test_a_run_with_no_switching_reports_none(self):
        gateway = quick(two_models(coder=True))
        for _ in range(3):
            with gateway.acquire("coder"):
                pass
        self.assertEqual(gateway.stats()["switches"], 0)

    def test_what_is_on_the_card_is_forgotten_when_it_is_taken_off(self):
        """The page can stop a model, and then the card is not what it was.

        This used to be answered by reading the world on every call, which cost
        the expensive question each time the page refreshed. The routes behind
        those buttons say so instead, which is cheaper and cannot be stale for
        anything this manager did itself.
        """
        operations = two_models()
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(loaded_names(gateway), ["coder"])

        operations.unload("coder")              # straight past the gateway
        gateway.card_changed()                  # which the routes report
        self.assertEqual(loaded_names(gateway), [])

    def test_the_current_model_is_reported(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("reviewer"):
            pass
        self.assertEqual(loaded_names(gateway), ["reviewer"])

    def test_recent_history_says_what_was_unloaded_for_what(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("reviewer"):
            pass
        recent = gateway.stats()["recent"]
        self.assertEqual(recent[0]["loaded"], "reviewer")
        self.assertEqual(recent[0]["unloaded"], ["coder"])

    def test_handing_a_place_back_twice_does_not_free_somebody_else_s(self):
        # A request that fails while being forwarded gives its place back
        # twice: once from the code that noticed, once from the reader's
        # cleanup. Each lease keeps its own answer to "have I given it back",
        # because several are held at once now and one flag could not.
        operations = two_models(coder=True)
        gateway = quick(operations)
        lease = gateway.acquire("coder")
        lease.release()
        lease.release()
        self.assertEqual(gateway.stats()["in_flight"], 0)

    def test_the_card_reads_busy_while_a_model_is_still_loading(self):
        # Loading is when someone is most likely to look at this, and reporting
        # "not busy" then is the one answer that is certainly wrong.
        operations = two_models()
        operations.load_delay_s = 0.2
        gateway = quick(operations)
        seen = []

        def ask():
            with gateway.acquire("coder"):
                pass

        thread = threading.Thread(target=ask)
        thread.start()
        until(lambda: operations.loads == ["coder"])         # the load has begun
        seen.append(gateway.stats()["busy"])
        thread.join(timeout=5)
        self.assertEqual(seen, [True])
        self.assertFalse(gateway.stats()["busy"])

    def test_the_card_is_reported_free_between_requests(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"):
            self.assertTrue(gateway.stats()["busy"])
        self.assertFalse(gateway.stats()["busy"])


class TakingUpWhatIsAlreadyThere(unittest.TestCase):
    """What the gateway makes of models it did not load itself.

    systemd keeps the engines across a manager restart, which is the reason for
    using it, and the buttons on the Models page load and unload without asking
    the gateway. So it has to be able to look at the machine and believe what
    it sees.
    """

    def test_two_models_answering_are_both_taken_up(self):
        # Found reported as "nothing loaded" while two models were serving on
        # the container. This used to insist on finding exactly one and give up
        # otherwise — with a memory budget, two is the ordinary state.
        operations = two_models(coder=True, reviewer=True)
        gateway = quick(operations)
        self.assertEqual(sorted(loaded_names(gateway)), ["coder", "reviewer"])

    def test_neither_is_unloaded_to_serve_the_other(self):
        operations = two_models(coder=True, reviewer=True)
        gateway = quick(operations)
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.port, 8080)
        self.assertEqual(operations.unloads, [])
        self.assertEqual(operations.loads, [])
        running = sorted(e["id"] for e in operations.instances() if e["running"])
        self.assertEqual(running, ["coder", "reviewer"])

    def test_a_request_ending_on_one_leaves_the_other_answering(self):
        # The line-by-line read's M1: the lease forgot its model, so B's
        # request ending lowered A's count and A looked idle mid-answer.
        operations = two_models(coder=True, reviewer=True)
        gateway = quick(operations)
        coder = gateway.acquire("coder")
        with gateway.acquire("reviewer"):
            pass
        counts = {item["shape"].instance_id: item["in_flight"]
                  for item in gateway._scheduler.state()["loaded"]}
        self.assertEqual(counts, {"coder": 1, "reviewer": 0})
        coder.release()
        coder.release()                         # a second give-back takes nothing
        counts = {item["shape"].instance_id: item["in_flight"]
                  for item in gateway._scheduler.state()["loaded"]}
        self.assertEqual(counts, {"coder": 0, "reviewer": 0})

    def test_one_still_coming_up_is_left_for_later(self):
        # Adopting it would send requests to a port with nothing behind it.
        # Giving up on it for good would leave it invisible until something
        # else changed, so the question is asked again.
        operations = two_models(coder=True, reviewer=True)
        operations._entries["reviewer"]["ready"] = False
        gateway = quick(operations)
        self.assertEqual(loaded_names(gateway), [])
        operations._entries["reviewer"]["ready"] = True
        self.assertEqual(sorted(loaded_names(gateway)), ["coder", "reviewer"])

    def test_a_card_with_one_model_answering_is_taken_up_as_it_is(self):
        # The ordinary case on Linux: systemd keeps the engines across a
        # manager restart. Reloading would be a minute of work to arrive where
        # it already was, and would take the card from whoever was using it.
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.loads, [])
        self.assertEqual(operations.unloads, [])

    def test_a_clean_card_is_left_alone(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.unloads, [])
        self.assertEqual(gateway.stats()["recent"], [])

    def test_the_card_is_read_once_and_then_believed(self):
        # After the first look, the scheduler is the authority. Reading again
        # on every request is the expensive question, and the answer is one it
        # already knows.
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        operations._entries["reviewer"].update(running=True, ready=True)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.unloads, [],
                         "it went looking again when it had been told")


class BusyGuardTests(unittest.TestCase):
    """What the buttons on the page are told while a request is in progress."""

    def test_nothing_is_refused_while_the_card_is_free(self):
        gateway = quick(two_models(coder=True))
        self.assertIsNone(gateway.busy())
        gateway.guard("unload", "coder")        # does not raise

    def test_stopping_a_model_that_is_answering_is_refused(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"), self.assertRaises(CardBusyError) as caught:
            gateway.guard("unload", "coder")
        self.assertIn("coder", str(caught.exception))
        self.assertTrue(caught.exception.detail["busy"]["answering"])

    def test_the_refusal_names_who_holds_the_card(self):
        # The page cannot offer a useful choice without knowing which model is
        # working — the one being stopped may not be the one that is busy.
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"), self.assertRaises(CardBusyError) as caught:
            gateway.guard("load", "reviewer")
        self.assertEqual(caught.exception.detail["busy"]["instance_id"], "coder")

    def test_the_card_is_free_again_once_the_answer_is_finished(self):
        gateway = quick(two_models(coder=True))
        with gateway.acquire("coder"):
            pass
        self.assertIsNone(gateway.busy())
        gateway.guard("unload", "coder")        # does not raise

    def test_a_model_still_loading_counts_as_busy(self):
        # The card is taken and no answer is being written yet, but a request
        # is already waiting on that load. Interrupting it is still an
        # interruption.
        operations = two_models()
        operations.load_delay_s = 0.2
        gateway = quick(operations)
        seen = []

        def request():
            with gateway.acquire("coder"):
                pass

        thread = threading.Thread(target=request)
        thread.start()
        time.sleep(0.05)
        try:
            gateway.guard("unload", "coder")
        except CardBusyError as error:
            seen.append(error.detail["busy"])
        thread.join(timeout=5)

        self.assertEqual(len(seen), 1, "a load in progress should be refused")
        self.assertFalse(seen[0]["answering"],
                         "it is loading, not answering, and should say so")

    def test_a_failed_request_does_not_leave_the_card_looking_busy(self):
        operations = two_models()

        def refuse(instance_id, settings=None):
            return Operation(instance_id=instance_id, kind="load", ok=False,
                             error="no")
        operations.load = refuse

        gateway = quick(operations)
        with self.assertRaises(CouldNotLoadError):
            gateway.acquire("coder")
        self.assertIsNone(gateway.busy())
        gateway.guard("unload", "coder")        # does not raise


class OverheadTests(unittest.TestCase):
    """How many times one request asks what the instances are doing.

    Measured on the container: that question costs about 125 ms and 28
    processes, because it asks the supervisor about every configured instance
    and probes each one that is up. A request to an engine that answers in
    17 ms was taking 500 ms to get there, all of it spent asking the same
    question over and over.

    The count is asserted rather than the milliseconds: a timing test on a
    laptop measures the laptop.
    """

    def counting(self, **running):
        operations = two_models(**running)
        operations.reads = 0
        original = operations.instances

        def counted():
            operations.reads += 1
            return original()
        operations.instances = counted
        return operations

    def test_a_warm_request_never_asks_the_supervisor(self):
        """The expensive question is not asked on the ordinary path at all.

        It was three reads, then two, then one, and now none. Everything the
        front door needs to route a request — which entry answers to a name,
        which engine runs it, what settings it has — is the configuration file,
        at 0.05 ms. What every instance is *doing* costs 73 ms on the container,
        and that is only needed when something outside may have moved a model.
        """
        operations = self.counting(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass                                 # the first look adopts the card
        before = operations.reads
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.reads, before,
                         "it asked the supervisor for a request that needed nothing")
        self.assertGreater(operations.cheap_reads, 0)

    def test_the_first_request_looks_once_so_it_can_take_up_what_is_there(self):
        # systemd keeps engines across a manager restart, so a manager coming
        # back finds its model still answering. One look, then it is believed.
        operations = self.counting(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.reads, 1)
        self.assertEqual(operations.loads, [], "it reloaded what was already up")

    def test_the_engine_name_costs_no_extra_read(self):
        # It is pure configuration, and the lease carries it. Asking for it
        # afterwards meant asking the expensive question again for an answer
        # that was already in hand.
        operations = self.counting(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.model_name, "Qwen3.6-35B")
        self.assertEqual(operations.reads, 1)

    def test_how_many_places_a_shape_has_is_a_cheap_question(self):
        # Asked on every admission. It is configuration — how many slots the
        # engine was started with — so it must not cost the expensive read.
        operations = self.counting(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.reads, 1)
        self.assertGreater(operations.cheap_reads, 0)


def mixed_engines(**running):
    """One entry on each engine, which is the whole point of these tests."""
    return FakeOperations([
        entry("coder", "gguf/qwen/Qwen3.6-35B", 8080,
              running.get("coder", False), engine="llamacpp"),
        entry("fast", "nvfp4/qwen3-coder-30b", 8082,
              running.get("fast", False), engine="vllm"),
    ])


class RequestShapeTests(unittest.TestCase):
    """Two ways of writing the same request, and not every engine reads both.

    Nearly everything speaks the OpenAI shape. A client written against
    Anthropic's own library sends `/v1/messages` instead. vLLM answers that
    one; llama.cpp does not.

    The engine says which it answers, so nothing above has to know one engine
    from another — and adding a third shape, or an engine that speaks it, is a
    line in that engine's file.
    """

    def test_the_usual_shape_works_on_either_engine(self):
        gateway = quick(mixed_engines(coder=True))
        with gateway.acquire("coder", shape="/v1/chat/completions") as lease:
            self.assertEqual(lease.port, 8080)

    def test_the_other_shape_works_where_the_engine_answers_it(self):
        gateway = quick(mixed_engines(fast=True))
        with gateway.acquire("fast", shape="/v1/messages") as lease:
            self.assertEqual(lease.port, 8082)

    def test_the_other_shape_is_refused_where_it_is_not_answered(self):
        gateway = quick(mixed_engines(coder=True))
        with self.assertRaises(ShapeNotServedError) as caught:
            gateway.acquire("coder", shape="/v1/messages")
        self.assertIn("llamacpp", str(caught.exception))

    def test_the_refusal_names_the_models_that_would_have_worked(self):
        # A client does not know which of its models is on which engine, and a
        # refusal that only says no leaves it with nowhere to go.
        gateway = quick(mixed_engines(coder=True))
        with self.assertRaises(ShapeNotServedError) as caught:
            gateway.acquire("coder", shape="/v1/messages")
        self.assertIn("fast", str(caught.exception))

    def test_it_says_so_plainly_when_nothing_answers_the_shape(self):
        operations = FakeOperations([
            entry("only", "gguf/a/a", 8080, True, engine="llamacpp")])
        gateway = quick(operations)
        with self.assertRaises(ShapeNotServedError) as caught:
            gateway.acquire("only", shape="/v1/messages")
        self.assertIn("No configured model answers it", str(caught.exception))

    def test_nothing_is_loaded_for_a_shape_that_will_be_refused(self):
        # The refusal happens before the card is touched. Loading a model for
        # forty seconds and then saying no would be the worst of both.
        operations = mixed_engines()
        gateway = quick(operations)
        with self.assertRaises(ShapeNotServedError):
            gateway.acquire("coder", shape="/v1/messages")
        self.assertEqual(operations.loads, [])
        self.assertEqual(operations.unloads, [])

    def test_a_refused_shape_does_not_leave_the_card_taken(self):
        operations = mixed_engines(coder=True)
        gateway = quick(operations)
        with self.assertRaises(ShapeNotServedError):
            gateway.acquire("coder", shape="/v1/messages")
        self.assertIsNone(gateway.busy())
        with gateway.acquire("coder", shape="/v1/chat/completions"):
            pass

    def test_no_shape_given_means_no_check(self):
        # The card can be taken for reasons that are not a forwarded request.
        gateway = quick(mixed_engines(coder=True))
        with gateway.acquire("coder") as lease:
            self.assertEqual(lease.instance_id, "coder")           # the card was held

    def test_the_listing_says_which_shapes_each_entry_answers(self):
        gateway = quick(mixed_engines())
        rows = {row["id"]: row for row in gateway.catalogue()}
        self.assertIn("/v1/messages", rows["fast"]["shapes"])
        self.assertNotIn("/v1/messages", rows["coder"]["shapes"])
        self.assertIn("/v1/chat/completions", rows["coder"]["shapes"])


class StartupSettingsTests(unittest.TestCase):
    """A request asking for the model started a particular way.

    Some settings go in a request; others decide how the process starts, and
    those cannot. Context size is the one that matters in practice: an agent
    needs room for its own instructions, and the entry may be configured for
    less. Sending it in the body would reach the engine, which does not know
    it and would ignore it without a word.

    So it travels in a field of ours. If the model is already running that way,
    nothing happens. If not, it is reloaded — which never interrupts anything,
    because the card is taken first and only handed over after the request in
    front has had its last byte.
    """

    def test_a_stopped_model_starts_with_what_was_asked_for(self):
        operations = two_models()
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        self.assertEqual(operations.load_settings[-1]["context_size"], 65536)

    def test_a_model_already_running_that_way_is_left_alone(self):
        # Reloading for settings it already has would cost the wait for
        # nothing, on every request.
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        self.assertEqual(len(operations.loads), 1)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        self.assertEqual(len(operations.loads), 1, "it was reloaded for nothing")

    def test_asking_for_something_else_reloads_it(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        with gateway.acquire("coder", settings={"context_size": 98304}):
            pass
        self.assertEqual(len(operations.loads), 2)
        self.assertEqual(operations.load_settings[-1]["context_size"], 98304)

    def test_asking_for_what_it_is_configured_with_changes_nothing(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 32768}):
            pass
        self.assertEqual(operations.loads, [])

    def test_settings_are_not_saved_to_the_entry(self):
        # One request must not quietly rewrite what somebody chose in the page.
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        stored = next(item["params"] for item in operations.instances()
                      if item["id"] == "coder")
        self.assertEqual(stored["context_size"], 32768)

    def test_the_difference_is_visible_afterwards(self):
        # Otherwise the page shows a configured value the running model is not
        # using, and there is no way to tell.
        operations = two_models(coder=True)
        gateway = quick(operations)
        with gateway.acquire("coder", settings={"context_size": 65536}):
            pass
        row = next(item for item in operations.instances() if item["id"] == "coder")
        self.assertEqual(row["active_params"], {"context_size": 65536})

    def test_a_setting_the_engine_does_not_have_is_refused(self):
        gateway = quick(two_models(coder=True))
        with self.assertRaises(ValueError) as caught:
            gateway.acquire("coder", settings={"gpu_layers": 20})
        self.assertIn("gpu_layers", str(caught.exception))

    def test_a_value_out_of_range_is_refused(self):
        gateway = quick(two_models(coder=True))
        with self.assertRaises(ValueError):
            gateway.acquire("coder", settings={"context_size": 10})

    def test_a_bad_setting_is_refused_before_anything_is_loaded(self):
        # And before queueing: a misspelling should come back at once, not
        # after waiting behind somebody else's answer.
        operations = two_models()
        gateway = quick(operations)
        with self.assertRaises(ValueError):
            gateway.acquire("coder", settings={"nonsense": 1})
        self.assertEqual(operations.loads, [])
        self.assertIsNone(gateway.busy())

    def test_no_settings_means_the_entry_is_used_as_configured(self):
        # The full configured settings, not an empty answer. A request naming
        # none and one naming exactly the configured values are asking for the
        # same thing, and they have to compare equal or every other request
        # reloads for nothing.
        operations = two_models()
        gateway = quick(operations)
        with gateway.acquire("coder"):
            pass
        self.assertEqual(operations.load_settings,
                         [{"context_size": 32768, "parallel": 1}])


def busy_models(**running):
    """Two entries whose engines serve several requests at once."""
    operations = two_models(**running)
    for entry in operations._entries.values():
        entry["params"] = {"context_size": 32768, "parallel": 4}
    return operations


class TogetherTests(unittest.TestCase):
    """Requests to the model on the card do not take turns.

    They used to, and the comment in this file said an agent workflow was a
    sequence so nothing was lost. That stopped being true the moment subagents
    fanned out over one model — the commonest shape there is — and vLLM's whole
    advantage is that it interleaves requests rather than queueing them.
    """

    def test_two_requests_to_the_loaded_model_run_at_once(self):
        gateway = quick(busy_models(coder=True))
        first = gateway.acquire("coder")
        second = gateway.acquire("coder")
        self.assertEqual(gateway.stats()["in_flight"], 2)
        first.release()
        second.release()

    def test_the_number_of_places_is_the_engine_s_own(self):
        gateway = quick(busy_models())          # nothing running
        self.assertEqual(places(gateway), 0, "nothing loaded yet")
        with gateway.acquire("coder"):
            self.assertEqual(places(gateway), 4)

    def test_one_slot_still_means_one_at_a_time(self):
        # The GGUF entries are configured that way, and llama.cpp divides the
        # context between slots rather than sharing it. Respecting the number
        # is the point: it was chosen.
        operations = two_models(coder=True)          # parallel: 1
        gateway = quick(operations)
        first = gateway.acquire("coder")
        blocked = threading.Thread(
            target=lambda: gateway.acquire("coder").release(), daemon=True)
        blocked.start()
        until(lambda: gateway.stats()["waiting"] == 1)
        self.assertEqual(gateway.stats()["in_flight"], 1)
        self.assertEqual(gateway.stats()["waiting"], 1)
        first.release()
        blocked.join(timeout=2)

    def test_a_request_for_another_model_waits_and_closes_the_door(self):
        operations = busy_models(coder=True)
        gateway = quick(operations)
        held = gateway.acquire("coder")
        waiting = threading.Thread(
            target=lambda: gateway.acquire("reviewer").release(), daemon=True)
        waiting.start()
        until(lambda: gateway.stats()["waiting"] == 1)
        # Now one for the loaded model, which would have walked in a moment ago.
        later = threading.Thread(
            target=lambda: gateway.acquire("coder").release(), daemon=True)
        later.start()
        until(lambda: gateway.stats()["waiting"] == 2)
        held.release()
        waiting.join(timeout=3)
        later.join(timeout=3)
        self.assertIn("reviewer", operations.loads)

    def test_the_page_can_see_who_is_waiting_and_for_what(self):
        operations = busy_models(coder=True)
        gateway = quick(operations)
        held = gateway.acquire("coder")
        self.addCleanup(gateway.reset, "the test is over")      # turns the waiters away
        for _ in range(2):
            threading.Thread(
                target=lambda: _ignore(gateway.acquire, "reviewer"),
                daemon=True).start()
        until(lambda: gateway.stats()["waiting"] == 2)
        summary = gateway.stats()["waiting_for"]
        self.assertEqual([row["instance_id"] for row in summary], ["reviewer"])
        self.assertEqual(summary[0]["waiting"], 2)
        held.release()

    def test_the_settings_asked_for_split_a_model_into_two_shapes(self):
        # Two requests for one entry wanting different context sizes are not
        # requests for the same thing: one of them needs a reload.
        operations = busy_models(coder=True)
        gateway = quick(operations)
        held = gateway.acquire("coder", settings={"context_size": 65536})
        self.addCleanup(gateway.reset, "the test is over")
        other = threading.Thread(
            target=lambda: _ignore(gateway.acquire, "coder"), daemon=True)
        other.start()
        until(lambda: gateway.stats()["waiting"] == 1 or gateway.stats()["in_flight"] == 2)
        self.assertEqual(gateway.stats()["waiting"], 1,
                         "it shared a card with a different context size")
        held.release()


class BusyMessageTests(unittest.TestCase):
    """What the page is told before it interrupts anything."""

    def test_it_counts_the_answers_in_progress(self):
        gateway = quick(busy_models(coder=True))
        for lease in (gateway.acquire("coder"), gateway.acquire("coder")):
            self.addCleanup(lease.release)
        with self.assertRaises(CardBusyError) as caught:
            gateway.guard("unload", "coder")
        self.assertIn("2 requests", str(caught.exception))

    def test_it_counts_the_ones_waiting_too(self):
        # One answer being written is a different thing from forty requests
        # waiting for a model, and the difference decides whether to go ahead.
        gateway = quick(two_models(coder=True))          # one place
        self.addCleanup(gateway.reset, "the test is over")
        self.addCleanup(gateway.acquire("coder").release)
        for _ in range(3):
            threading.Thread(target=lambda: _ignore(gateway.acquire, "reviewer"),
                             daemon=True).start()
        until(lambda: gateway.stats()["waiting"] == 3)
        with self.assertRaises(CardBusyError) as caught:
            gateway.guard("unload", "coder")
        self.assertIn("3 more are waiting", str(caught.exception))

    def test_an_idle_card_is_not_busy(self):
        gateway = quick(busy_models(coder=True))
        with gateway.acquire("coder"):
            pass
        self.assertIsNone(gateway.busy())
        gateway.guard("unload", "coder")             # does not raise


class ForcedResetTests(unittest.TestCase):
    """A forced stop leaves a clean slate, not a partly true one."""

    def test_everyone_waiting_is_turned_away(self):
        gateway = quick(two_models(coder=True))
        held = gateway.acquire("coder")
        refused = []
        for _ in range(3):
            threading.Thread(
                target=lambda: refused.append(_ignore(gateway.acquire, "reviewer")),
                daemon=True).start()
        until(lambda: gateway.stats()["waiting"] == 3)
        self.assertEqual(gateway.reset("stopped by hand"), 3)
        until(lambda: len(refused) == 3)
        held.release()

    def test_nothing_is_running_or_waiting_afterwards(self):
        operations = busy_models(coder=True)
        gateway = quick(operations)
        gateway.acquire("coder")
        gateway.acquire("coder")
        gateway.reset("stopped by hand")
        # Whoever forced it also stopped the engine, which is what forcing is.
        operations._entries["coder"].update(running=False, ready=False)
        stats = gateway.stats()
        self.assertEqual(stats["in_flight"], 0)
        self.assertEqual(stats["waiting"], 0)
        self.assertEqual([item["instance_id"] for item in stats["loaded"]], [])


def _ignore(function, *args, **kwargs):
    try:
        lease = function(*args, **kwargs)
        lease.release()
        return None
    except Exception as error:
        return error


class LiveSettingsTests(unittest.TestCase):
    """Changing a limit reaches the next request, not the next restart."""

    def test_the_waits_are_read_from_the_gateway_each_time(self):
        gateway = quick(two_models())
        gateway.apply_settings({"first_byte_s": 300, "between_bytes_s": 45})
        self.assertEqual(gateway.first_byte_s, 300.0)
        self.assertEqual(gateway.between_bytes_s, 45.0)
        self.assertEqual(gateway.stats()["first_byte_s"], 300.0)

    def test_the_queue_length_reaches_the_scheduler(self):
        gateway = quick(two_models())
        gateway.apply_settings({"max_waiting": 7})
        self.assertEqual(gateway.stats()["max_waiting"], 7)

    def test_settings_left_out_are_left_alone(self):
        gateway = quick(two_models())
        before = gateway.between_bytes_s
        gateway.apply_settings({"first_byte_s": 200})
        self.assertEqual(gateway.between_bytes_s, before)

    def test_the_patience_for_engines_that_report_progress_changes_too(self):
        gateway = quick(two_models())
        gateway.apply_settings({"stall_s": 90, "default_max_tokens": 2048})
        self.assertEqual(gateway.patience.stall_s, 90)
        self.assertEqual(gateway.patience.default_max_tokens, 2048)
        self.assertEqual(gateway.patience.safety_s, 1800.0, "left out, left alone")
        stats = gateway.stats()
        self.assertEqual((stats["stall_s"], stats["safety_s"], stats["default_max_tokens"]),
                         (90, 1800.0, 2048))

    def test_a_loaded_model_is_found_without_taking_a_place(self):
        from ai_lab.gateway.core import ModelNotLoadedError
        gateway = quick(two_models())
        lease = gateway.acquire("coder")
        lease.release()
        in_flight = gateway.stats()["in_flight"]
        port, _ = gateway.where_loaded("coder", "/v1/chat/completions")
        self.assertEqual(port, 8080)
        self.assertEqual(gateway.stats()["in_flight"], in_flight, "no place may be taken")
        with self.assertRaises(ModelNotLoadedError) as caught:
            gateway.where_loaded("reviewer", "/v1/chat/completions")
        self.assertEqual(caught.exception.detail["ai_lab"]["loaded"], ["coder"])

    def test_a_lease_says_whether_it_writes_text_and_how_to_watch_its_engine(self):
        gateway = quick(two_models())
        lease = gateway.acquire("coder")
        try:
            self.assertTrue(lease.text)
            # The fake engines keep no work counters: the plain waits apply.
            self.assertIsNone(lease.progress)
        finally:
            lease.release()


class ShapesOfferedTests(unittest.TestCase):
    """What the page tells a client it may send, and to which models."""

    def test_the_usual_shape_is_answered_by_everything(self):
        gateway = quick(mixed_engines())
        rows = {row["path"]: row["models"] for row in gateway.stats()["shapes"]}
        self.assertEqual(rows["/v1/chat/completions"], ["coder", "fast"])

    def test_the_other_shape_names_only_the_engines_that_read_it(self):
        gateway = quick(mixed_engines())
        rows = {row["path"]: row["models"] for row in gateway.stats()["shapes"]}
        self.assertEqual(rows["/v1/messages"], ["fast"])

    def test_it_costs_only_the_configuration(self):
        # Asked every few seconds by the page. Working out which engine answers
        # what is the configuration; asking the supervisor what every instance
        # is doing would undo the reason the page is cheap.
        operations = mixed_engines()
        reads = {"n": 0}
        original = operations.instances

        def counted():
            reads["n"] += 1
            return original()
        operations.instances = counted
        shapes_offered(operations)
        self.assertEqual(reads["n"], 0)


class QueueRunsTests(unittest.TestCase):
    """The queue reported as the order it will be served in.

    It is served in order and requests next to each other wanting the same
    model go in together, so it is a list of turns rather than a list of
    requests. Grouped the same way the scheduler groups them, the page shows
    the model changes that are about to happen.
    """

    def queued(self, *shapes):
        operations = busy_models(coder=True)
        gateway = quick(operations)
        held = gateway.acquire("coder")
        self.addCleanup(gateway.reset, "the test is over")      # turns the waiters away
        for count, shape in enumerate(shapes, start=1):
            name, settings = shape if isinstance(shape, tuple) else (shape, None)
            threading.Thread(target=lambda n=name, s=settings: _ignore(gateway.acquire, n,
                                                                       settings=s),
                             daemon=True).start()
            until(lambda c=count: gateway.stats()["waiting"] == c)
        stats = gateway.stats()
        self.waiting_for = [(row["instance_id"], row["waiting"]) for row in stats["waiting_for"]]
        held.release()
        return [(run["instance_id"], run["requests"]) for run in stats["queue_runs"]]

    def test_requests_next_to_each_other_are_one_turn(self):
        self.assertEqual(self.queued("reviewer", "reviewer", "reviewer"),
                         [("reviewer", 3)])

    def test_a_different_model_starts_a_new_turn(self):
        self.assertEqual(self.queued("reviewer", "reviewer", "coder"),
                         [("reviewer", 2), ("coder", 1)])

    def test_the_same_model_after_another_is_a_separate_turn(self):
        # Which is the ordering rule made visible: those two reviewers are not
        # served with the first two, because a request for coder arrived
        # between them.
        self.assertEqual(self.queued("reviewer", "coder", "reviewer"),
                         [("reviewer", 1), ("coder", 1), ("reviewer", 1)])

    def test_one_entry_with_other_settings_reads_as_one_turn_and_one_model(self):
        # Grouped by entry on the page; the scheduler groups by entry and
        # settings, so those two are two runs there (audit L3).
        runs = self.queued("reviewer", ("reviewer", {"context_size": 65536}), "coder")
        self.assertEqual(runs, [("reviewer", 2), ("coder", 1)])
        self.assertEqual(self.waiting_for, [("reviewer", 2), ("coder", 1)])

    def test_an_empty_queue_has_no_turns(self):
        gateway = quick(busy_models(coder=True))
        self.assertEqual(gateway.stats()["queue_runs"], [])


class CardReadingTests(unittest.TestCase):
    """What the accelerator reports, on the page that watches it."""

    def test_memory_is_reported_as_a_budget(self):
        # Not as a raw card reading: the page and the thing that refuses a
        # model have to give the same answer, so both read the budget.
        found = quick(two_models()).stats()["memory"]
        card = next(pool for pool in found["pools"] if pool["name"] == "card")
        self.assertEqual(card["total_mb"], 32000)
        self.assertIn("available_mb", card)
        self.assertEqual(card["reserve_mb"], 0,
                         "a dedicated card is used whole")

    def test_the_temperature_is_still_reported_beside_it(self):
        self.assertIn("temperature_c", quick(two_models()).stats()["card"])

    def test_a_card_that_cannot_be_read_reports_nothing_rather_than_zero(self):
        # Zero of zero would read as an empty card, which is a different thing
        # from a card nobody could ask.
        operations = two_models()

        def refuse():
            raise RuntimeError("nvidia-smi is not here")
        operations.host.accelerator = refuse
        self.assertEqual(quick(operations).stats()["card"], {})


class WhatThePageSeesTests(unittest.TestCase):
    """The page must not report an empty card that has a model on it.

    Found on the machine: after a deployment the manager restarts, systemd
    keeps the engine running, and the gateway does not look at the card until
    a request arrives — so the page said "nothing loaded" for as long as
    nobody sent anything, which is exactly when somebody is watching it.
    """

    def test_it_reports_a_model_nobody_has_asked_for_yet(self):
        gateway = quick(two_models(coder=True))
        self.assertEqual(loaded_names(gateway), ["coder"])

    def test_looking_costs_the_expensive_read_once(self):
        operations = two_models(coder=True)
        reads = {"n": 0}
        original = operations.instances

        def counted():
            reads["n"] += 1
            return original()
        operations.instances = counted
        gateway = quick(operations)
        # The fake accelerator asks what is running to decide what to report,
        # which the real one does not. Counting its reads would count the
        # fake's habits rather than the gateway's.
        operations.host.accelerator = lambda pid=None: _no_card()
        gateway.stats()
        gateway.stats()
        gateway.stats()
        self.assertEqual(reads["n"], 1, "it looked again on every refresh")

    def test_it_looks_again_after_a_button_moves_a_model(self):
        operations = two_models(coder=True)
        gateway = quick(operations)
        self.assertEqual(loaded_names(gateway), ["coder"])
        operations.unload("coder")
        operations._entries["reviewer"].update(running=True, ready=True)
        gateway.card_changed()
        self.assertEqual(loaded_names(gateway), ["reviewer"])

    def test_two_models_up_are_both_reported(self):
        # The page said "nothing loaded" while two were serving.
        gateway = quick(two_models(coder=True, reviewer=True))
        self.assertEqual(sorted(loaded_names(gateway)), ["coder", "reviewer"])


def _no_card():
    from ai_lab.types import AcceleratorSnapshot
    return AcceleratorSnapshot(available=True, name="Fake", kind="cuda",
                               memory_kind="dedicated",
                               memory_used_mb=2.0, memory_total_mb=32000.0)


class RefusingWhatCannotFit(unittest.TestCase):
    """A model too big for the machine, said before anything is disturbed.

    Emptying the machine to load something that was never going to fit is the
    worst of both: what was working is gone and the load fails anyway.
    """

    def _gateway(self):
        operations = two_models(coder=True)
        gateway = Gateway(operations, QUICK, memory=FullMachine(operations))
        return operations, gateway

    def test_it_is_refused_rather_than_attempted(self):
        operations, gateway = self._gateway()
        before = list(operations.loads)
        with self.assertRaises(WillNotFitError):
            gateway.acquire("reviewer")
        self.assertEqual(operations.loads, before, "it tried to load it anyway")
        self.assertEqual(operations.unloads, [],
                         "it unloaded a working model for nothing")

    def test_the_refusal_carries_numbers_a_client_can_act_on(self):
        _, gateway = self._gateway()
        with self.assertRaises(WillNotFitError) as caught:
            gateway.acquire("reviewer")
        found = caught.exception.detail["ai_lab"]
        self.assertEqual(found["model"], "reviewer")
        self.assertEqual(found["needed_mb"], 30000)
        self.assertEqual(found["available_mb"], 100)
        self.assertEqual(found["capacity_mb"], 200)
        self.assertIn("context_size", found["asked"])

    def test_it_says_which_shape_of_error_this_is(self):
        # So a client behind an OpenAI library can branch on the code instead
        # of matching words in a sentence.
        _, gateway = self._gateway()
        with self.assertRaises(WillNotFitError) as caught:
            gateway.acquire("reviewer")
        self.assertEqual(caught.exception.kind, "insufficient_memory")
        self.assertEqual(caught.exception.code, "model_does_not_fit")


class TaskTimeoutTests(unittest.TestCase):
    """A slow image or OCR job must not force a text client onto its clock."""

    def test_an_unconfigured_task_gets_the_machine_defaults(self):
        gateway = Gateway(two_models(), GatewayLimits(first_byte_s=120.0, between_bytes_s=30.0))
        self.assertEqual(gateway.timeouts_for(Task.TEXT_GENERATION), (120.0, 30.0))

    def test_a_configured_task_overrides_the_defaults(self):
        gateway = Gateway(two_models(), GatewayLimits(
            first_byte_s=120.0, between_bytes_s=30.0,
            task_timeouts={"ocr": {"first_byte_s": 60.0, "between_bytes_s": 15.0}}))
        self.assertEqual(gateway.timeouts_for(Task.OCR), (60.0, 15.0))
        # Unrelated tasks are unaffected by another task's override.
        self.assertEqual(gateway.timeouts_for(Task.TEXT_GENERATION), (120.0, 30.0))

    def test_a_partial_override_falls_back_for_the_missing_half(self):
        gateway = Gateway(two_models(), GatewayLimits(
            first_byte_s=120.0, between_bytes_s=30.0,
            task_timeouts={"ocr": {"first_byte_s": 60.0}}))
        self.assertEqual(gateway.timeouts_for(Task.OCR), (60.0, 30.0))

    def test_apply_settings_replaces_task_timeouts_at_once(self):
        gateway = quick(two_models())
        gateway.apply_settings({"task_timeouts": {"ocr": {"first_byte_s": 45.0,
                                                           "between_bytes_s": 20.0}}})
        self.assertEqual(gateway.timeouts_for(Task.OCR), (45.0, 20.0))


class AlreadyUpTests(unittest.TestCase):
    """23 November 17:31:45: after the page's Apply, the first request loaded the model again."""

    def setUp(self):
        patch = mock.patch.object(loading, "STARTING_POLL_S", 0.01)
        patch.start()
        self.addCleanup(patch.stop)
        self.operations = FakeOperations([entry("qwen38", "nvfp4/qwen", 8001, running=True)])
        self.model = self.operations._entries["qwen38"]

    def ask(self):
        gateway = quick(self.operations)
        gateway.card_changed()                  # what the Apply route reports
        with gateway.acquire("qwen38"):
            pass
        return gateway

    def test_an_engine_still_starting_is_waited_for_not_started_again(self):
        self.model["ready"] = False
        threading.Timer(0.2, lambda: self.model.update(ready=True)).start()
        gateway = self.ask()
        self.assertEqual((self.operations.loads, self.operations.unloads), ([], []))
        self.assertEqual(loaded_names(gateway), ["qwen38"])

    def test_settings_written_in_another_spelling_are_the_same_shape(self):
        for written in ({"context_size": 32768}, {"context_size": "32768", "parallel": 1}):
            with self.subTest(written=written):
                self.model["params"] = written
                self.ask()
                self.assertEqual((self.operations.loads, self.operations.unloads), ([], []))

    def test_an_engine_running_other_settings_is_still_reloaded(self):
        self.model["active_params"] = {"context_size": 65536}
        self.model["ready"] = False             # a load the adoption cannot take up yet
        self.ask()
        self.assertEqual(self.operations.unloads, ["qwen38"])
        self.assertEqual(self.operations.loads, ["qwen38"])

    def test_an_engine_that_never_answers_is_started_again(self):
        self.model["ready"] = False
        gateway = Gateway(self.operations, GatewayLimits(quiet_timeout_s=1.0, poll_s=0.001,
                                                         load_s=0.05))
        gateway.card_changed()
        with gateway.acquire("qwen38"):
            pass
        self.assertEqual(self.operations.loads, ["qwen38"])


if __name__ == "__main__":
    unittest.main()
