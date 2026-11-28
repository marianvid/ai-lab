import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_lab.providers import (
    ProviderCallCancelledError,
    ProviderLoginExpiredError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    ProviderVendorLimitedError,
)
from ai_lab.providers.dialects import Outcome
from ai_lab.providers.pool import ProviderPool
from ai_lab.providers.settings import ProvidersConfig
from ai_lab.providers.usage import UsageLog

ANTHROPIC = {"dialect": "claude", "binary": "/opt/cli/claude",
             "launch_spacing_s": 0, "rate_limit_waits_s": [0],
             "rate_limit_retries": 2, "network_waits_s": [5, 15]}
MODELS = {"claude/sonnet": {"vendor": "anthropic", "model": "sonnet"}}
RAW = {"vendors": {"anthropic": ANTHROPIC}, "models": MODELS, "machine": "ai-lab-test"}


def with_default(effort):
    """The same configuration, with a default reasoning effort."""
    return {"vendors": {"anthropic": {**ANTHROPIC, "default_effort": effort}},
            "models": MODELS}


CHAT = "/v1/chat/completions"
REQUEST = {"model": "claude/sonnet", "messages": [{"role": "user", "content": "Hi"}],
           "reasoning_effort": "low"}


def ok(text="Hello"):
    return Outcome(returncode=0, answer=text, errors="")


def failed(errors):
    return Outcome(returncode=1, answer="", errors=errors)


class ScriptedRunner:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, dialect, vendor, ask):
        self.calls.append((type(dialect).__name__, vendor.id, ask.model, ask.prompt, ask.effort))
        self.still_wanted = ask.still_wanted
        return self.outcomes.pop(0)


class ProviderPoolTests(unittest.TestCase):
    def setUp(self):
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.slept = []

    def pool(self, *outcomes):
        self.runner = ScriptedRunner(*outcomes)
        return ProviderPool(ProvidersConfig.from_mapping(RAW),
                            UsageLog(Path(self._temporary.name)),
                            runner=self.runner, sleep=self.slept.append)

    def test_a_name_is_answered_in_the_openai_shape(self):
        pool = self.pool(ok("Hello"))
        answer = pool.complete(CHAT, REQUEST)
        self.assertEqual(answer["choices"][0]["message"]["content"], "Hello")
        self.assertEqual(self.runner.calls[0][:3], ("ClaudeCli", "anthropic", "sonnet"))
        self.assertEqual(self.runner.calls[0][4], "low")
        self.assertTrue(pool.serves("claude/sonnet"))
        self.assertFalse(pool.serves("qwen36-nvfp4"))

    def test_a_rate_limit_is_retried_on_the_same_model(self):
        pool = self.pool(failed("usage limit reached"), ok())
        pool.complete(CHAT, REQUEST)
        self.assertEqual(len(self.runner.calls), 2)
        today = pool.stats()["anthropic"]["today"]
        self.assertEqual((today["requests"], today["ok"]), (2, 1))
        self.assertEqual(today["failures"], {"usage limit": 1})

    def test_a_rate_limit_that_lasts_is_refused_with_429_meaning(self):
        pool = self.pool(*[failed("429 Too Many Requests")] * 3)
        with self.assertRaisesRegex(ProviderRateLimitError, "allowance is spent"):
            pool.complete(CHAT, REQUEST)
        self.assertEqual(len(self.runner.calls), 3)

    def test_a_fatal_error_is_answered_at_once(self):
        pool = self.pool(failed("error: unknown model sonnet-9"))
        with self.assertRaisesRegex(ProviderUnavailableError, "unknown model"):
            pool.complete(CHAT, REQUEST)
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(pool.stats()["anthropic"]["login"], {"state": "unknown"})

    def test_a_dead_login_is_answered_at_once_with_its_own_error(self):
        dead = failed("Failed to authenticate: OAuth session expired and could not be "
                      "refreshed sk-made-up-ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        pool = self.pool(dead, ok())
        with self.assertRaises(ProviderLoginExpiredError) as caught:
            pool.complete(CHAT, REQUEST)
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(self.slept, [])
        error = caught.exception
        self.assertEqual((error.kind, error.code), ("authentication_error",
                                                    "vendor_login_expired"))
        self.assertEqual(error.detail, {"vendor": "anthropic", "machine": "ai-lab-test"})
        self.assertIn("The anthropic login on ai-lab-test has expired", str(error))
        self.assertNotIn("ABCDEFGHIJKLMNOP", str(error))
        login = pool.stats()["anthropic"]["login"]
        self.assertEqual((login["state"], login["model"]), ("expired", "sonnet"))
        self.assertNotIn("ABCDEFGHIJKLMNOP", login["said"])
        self.assertEqual(pool.stats()["anthropic"]["today"]["failures"], {"login expired": 1})
        # The next call that answers says the login works again.
        pool.complete(CHAT, REQUEST)
        self.assertEqual(pool.stats()["anthropic"]["login"]["state"], "ok")

    def test_other_failures_say_nothing_about_the_login(self):
        pool = self.pool(ok(), failed("error: unknown model x"),
                         *[Outcome(returncode=-1, answer="", errors="timeout",
                                   timed_out=True)] * 3)
        pool.complete(CHAT, REQUEST)
        for _ in range(2):
            with self.assertRaises(ProviderUnavailableError):
                pool.complete(CHAT, REQUEST)
        self.assertEqual(pool.stats()["anthropic"]["login"]["state"], "ok")

    def test_an_expired_login_is_remembered_across_a_restart(self):
        first = self.pool(failed("Not logged in · Please run /login"))
        with self.assertRaises(ProviderLoginExpiredError):
            first.complete(CHAT, REQUEST)
        again = self.pool()
        self.assertEqual(again.stats()["anthropic"]["login"]["state"], "expired")

    def test_a_call_whose_client_left_is_counted_cancelled_and_not_retried(self):
        cancelled = Outcome(returncode=-1, answer="", errors="cancelled: the client left",
                            cancelled=True)
        pool = self.pool(cancelled, ok())
        with self.assertRaises(ProviderCallCancelledError):
            pool.complete(CHAT, REQUEST, still_wanted=lambda: True)
        self.assertEqual(len(self.runner.calls), 1)
        stats = pool.stats()["anthropic"]
        self.assertEqual(stats["today"]["failures"], {"cancelled": 1})
        self.assertEqual(stats["paused_for_s"], 0)
        self.assertEqual(stats["rate_limit_strikes"], 0)

    def test_the_client_check_reaches_the_cli(self):
        pool = self.pool(ok())
        wanted = lambda: True  # noqa: E731
        pool.complete(CHAT, REQUEST, still_wanted=wanted)
        self.assertIs(self.runner.still_wanted, wanted)

    def test_a_client_that_leaves_during_a_retry_wait_is_not_retried(self):
        network = failed("error sending request for url")
        answers = iter([True, True, False])
        pool = self.pool(network, ok())
        with self.assertRaises(ProviderCallCancelledError):
            pool.complete(CHAT, REQUEST, still_wanted=lambda: next(answers, False))
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(sum(self.slept), 1.0)

    def test_a_usage_limit_is_shown_at_once_and_cleared_by_an_answer(self):
        pool = self.pool(failed("Claude AI usage limit reached|1764158400"), ok())
        self.assertEqual(pool.stats()["anthropic"]["limit"], {"state": "unknown"})
        pool.complete(CHAT, REQUEST)
        # The retry answered: no band any more.
        self.assertEqual(pool.stats()["anthropic"]["limit"]["state"], "ok")
        again = self.pool(failed("Claude AI usage limit reached|1764158400"),
                          *[failed("Claude AI usage limit reached|1764158400")] * 2)
        with self.assertRaises(ProviderRateLimitError):
            again.complete(CHAT, REQUEST)
        limit = again.stats()["anthropic"]["limit"]
        self.assertEqual((limit["state"], limit["kind"], limit["model"]),
                         ("limited", "usage", "sonnet"))
        self.assertEqual(limit["resets_at"], "2025-11-26T12:00:00Z")
        self.assertIn("usage limit reached", limit["said"])

    def test_one_short_rate_refusal_does_not_light_the_band_two_do(self):
        pool = self.pool(failed("429 Too Many Requests"), ok())
        pool.complete(CHAT, REQUEST)
        self.assertNotEqual(pool.stats()["anthropic"]["limit"].get("state"), "limited")
        pool = self.pool(*[failed("429 Too Many Requests")] * 3)
        with self.assertRaises(ProviderRateLimitError):
            pool.complete(CHAT, REQUEST)
        limit = pool.stats()["anthropic"]["limit"]
        self.assertEqual((limit["state"], limit["kind"]), ("limited", "rate"))

    def test_a_call_that_may_not_be_held_is_refused_at_the_first_limit(self):
        pool = self.pool(failed("Claude AI usage limit reached|1764158400"), ok())
        with self.assertRaises(ProviderVendorLimitedError) as caught:
            pool.complete(CHAT, {**REQUEST, "ai_lab": {"hold": False}})
        self.assertEqual(len(self.runner.calls), 1)
        error = caught.exception
        self.assertEqual((error.kind, error.code), ("rate_limit_error", "vendor_limited"))
        detail = error.detail["ai_lab"]
        self.assertEqual(detail["reason"], "vendor_limited")
        self.assertEqual({key: detail["detail"][key] for key in ("vendor", "machine", "kind")},
                         {"vendor": "anthropic", "machine": "ai-lab-test", "kind": "usage"})
        self.assertEqual(detail["detail"]["resets_at"], "2025-11-26T12:00:00Z")
        self.assertIn("anthropic is at its usage limit on ai-lab-test", str(error))

    def test_a_call_that_may_not_be_held_never_waits_through_a_pause(self):
        raw = {**RAW, "vendors": {"anthropic": {**ANTHROPIC, "rate_limit_waits_s": [300]}}}
        self.runner = ScriptedRunner(failed("429 Too Many Requests"), ok())
        pool = ProviderPool(ProvidersConfig.from_mapping(raw),
                            UsageLog(Path(self._temporary.name)), runner=self.runner)
        unheld = {**REQUEST, "ai_lab": {"hold": False}}
        with self.assertRaises(ProviderVendorLimitedError):
            pool.complete(CHAT, unheld)         # refused once: the vendor pauses 300 s
        self.assertEqual(len(self.runner.calls), 1)
        with self.assertRaises(ProviderVendorLimitedError) as caught:
            pool.complete(CHAT, unheld)
        self.assertEqual(len(self.runner.calls), 1, "a call ran through the pause")
        self.assertTrue(caught.exception.detail["ai_lab"]["detail"]["retry_at"])

    def test_hold_must_be_true_or_false(self):
        pool = self.pool(ok())
        with self.assertRaisesRegex(ValueError, "ai_lab.hold"):
            pool.complete(CHAT, {**REQUEST, "ai_lab": {"hold": "no"}})
        with self.assertRaisesRegex(ValueError, "ai_lab must be an object"):
            pool.complete(CHAT, {**REQUEST, "ai_lab": "no"})

    def test_network_failures_are_retried_after_each_wait(self):
        network = failed("error sending request for url")
        pool = self.pool(network, network, ok())
        pool.complete(CHAT, REQUEST)
        self.assertEqual(self.slept, [5, 15])

    def test_network_failures_that_outlast_the_waits_fail(self):
        pool = self.pool(*[Outcome(returncode=-1, answer="", errors="timeout",
                                   timed_out=True)] * 3)
        with self.assertRaisesRegex(ProviderUnavailableError, "timeout"):
            pool.complete(CHAT, REQUEST)

    def test_only_the_chat_path_without_streaming(self):
        pool = self.pool()
        with self.assertRaises(ValueError):
            pool.complete("/v1/messages", REQUEST)
        with self.assertRaises(NotImplementedError):
            pool.complete(CHAT, {**REQUEST, "stream": True})

    def test_an_effort_claude_does_not_know_is_refused_before_any_call(self):
        pool = self.pool()
        with self.assertRaisesRegex(ValueError, "low, medium, high, xhigh, max"):
            pool.complete(CHAT, {**REQUEST, "reasoning_effort": "bogus"})
        self.assertEqual(self.runner.calls, [])

    def test_every_effort_claude_knows_reaches_the_cli(self):
        pool = self.pool(*[ok()] * 5)
        for effort in ("low", "medium", "high", "xhigh", "max"):
            pool.complete(CHAT, {**REQUEST, "reasoning_effort": effort})
        self.assertEqual([call[4] for call in self.runner.calls],
                         ["low", "medium", "high", "xhigh", "max"])

    def test_a_request_with_no_effort_gets_the_vendor_default(self):
        self.runner = ScriptedRunner(ok(), ok())
        pool = ProviderPool(ProvidersConfig.from_mapping(with_default("medium")),
                            UsageLog(Path(self._temporary.name)), runner=self.runner)
        without = {key: value for key, value in REQUEST.items() if key != "reasoning_effort"}
        pool.complete(CHAT, without)
        pool.complete(CHAT, {**REQUEST, "reasoning_effort": "high"})
        self.assertEqual([call[4] for call in self.runner.calls], ["medium", "high"])
        self.assertEqual(pool.stats()["anthropic"]["default_effort"], "medium")

    def test_no_default_and_no_effort_leaves_the_choice_to_the_cli(self):
        pool = self.pool(ok())
        pool.complete(CHAT, {key: value for key, value in REQUEST.items()
                             if key != "reasoning_effort"})
        self.assertEqual(self.runner.calls[0][4], "")

    def test_a_default_claude_does_not_know_stops_the_start(self):
        with self.assertRaisesRegex(ValueError, "default_effort"):
            ProviderPool(ProvidersConfig.from_mapping(with_default("medum")),
                         UsageLog(Path(self._temporary.name)))

    def test_a_default_effort_must_be_text(self):
        with self.assertRaisesRegex(ValueError, "must be text"):
            ProvidersConfig.from_mapping(with_default(3))

    def test_a_fenced_json_answer_comes_back_plain_only_when_json_was_asked(self):
        fenced = '```json\n{"answers": []}\n```'
        pool = self.pool(ok(fenced), ok(fenced))
        asked = pool.complete(CHAT, {**REQUEST, "response_format": {"type": "json_object"}})
        plain = pool.complete(CHAT, REQUEST)
        self.assertEqual(asked["choices"][0]["message"]["content"], '{"answers": []}')
        self.assertEqual(plain["choices"][0]["message"]["content"], fenced)

    def test_an_opencode_variant_is_left_to_opencode(self):
        raw = {"vendors": {"cloud": {"dialect": "opencode", "binary": "/opt/cli/opencode",
                                     "launch_spacing_s": 0}},
               "models": {"oc/kimi": {"vendor": "cloud", "model": "moonshot/kimi"}}}
        self.runner = ScriptedRunner(ok())
        pool = ProviderPool(ProvidersConfig.from_mapping(raw),
                            UsageLog(Path(self._temporary.name)), runner=self.runner)
        pool.complete(CHAT, {**REQUEST, "model": "oc/kimi", "reasoning_effort": "turbo"})
        self.assertEqual(self.runner.calls[0][4], "turbo")

    def test_catalogue_and_stats_name_every_model(self):
        pool = self.pool()
        self.assertEqual([row["id"] for row in pool.catalogue()], ["claude/sonnet"])
        self.assertEqual(pool.stats()["anthropic"]["models"], ["claude/sonnet"])
        self.assertEqual(pool.stats()["anthropic"]["sign_in"], {"credential": "login"})

    def test_stats_say_the_token_is_used_but_never_show_it(self):
        token_file = Path(self._temporary.name) / "claude-token.env"
        token_file.write_text("CLAUDE_CODE_OAUTH_TOKEN=stand-in-token\n")
        token_file.chmod(0o600)
        raw = {"vendors": {"anthropic": {**ANTHROPIC, "env_file": str(token_file)}},
               "models": MODELS}
        pool = ProviderPool(ProvidersConfig.from_mapping(raw), UsageLog(Path(self._temporary.name)))
        sign_in = pool.stats()["anthropic"]["sign_in"]
        self.assertEqual(sign_in["credential"], "token")
        self.assertNotIn("stand-in-token", repr(pool.stats()))

    def test_the_catalogue_shows_the_limits_written_down(self):
        raw = {"vendors": {"openai": {"dialect": "codex", "binary": "/opt/cli/codex",
                                      "concurrency": 3}},
               "models": {"codex/gpt-5.6-sol": {"vendor": "openai", "model": "gpt-5.6-sol",
                                                "context_size": 258400},
                          "codex/out": {"vendor": "openai", "model": "x",
                                        "context_size": 1000, "max_output_tokens": 200},
                          "codex/bare": {"vendor": "openai", "model": "y"}}}
        pool = ProviderPool(ProvidersConfig.from_mapping(raw), UsageLog(Path(self._temporary.name)))
        rows = {row["id"]: row["ai_lab"] for row in pool.catalogue()}
        self.assertEqual(rows["codex/gpt-5.6-sol"]["params"],
                         {"context_size": 258400, "max_sequences": 3,
                          "max_sequences_shared_by": "openai"})
        self.assertEqual(rows["codex/out"]["params"]["max_output_tokens"], 200)
        # Places are known for every model, also one with no limits written down.
        self.assertEqual(rows["codex/bare"]["params"],
                         {"max_sequences": 3, "max_sequences_shared_by": "openai"})

    def test_built_from_configuration(self):
        pool = ProviderPool.from_config(RAW, Path(self._temporary.name))
        self.assertTrue(pool.serves("claude/sonnet"))


if __name__ == "__main__":
    unittest.main()
