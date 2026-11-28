"""Whether an engine is still getting work done, read from the engine's own counters.

A request that waits is not stuck. vLLM parks requests when its context pool
is full and serves them as others finish; from outside, a parked request and a
stuck one look the same — no answer yet. What tells them apart is the engine:
while it keeps processing tokens for somebody, everything waiting in it will
get its turn. Only an engine that has work and does none at all is stuck.

vLLM counts every token it processes, prompt and answer, step by step
(`tokens_processed` in its `live` report, from `vllm:iteration_tokens_total`).
`EngineProgress` reads that report at most every few seconds, however many
requests are asking, and says how long the engine has gone without any.

An engine that does not report (`live` empty) cannot be judged this way; the
gateway then keeps its two plain waits (`passthrough.Waits`).

The counters move once per engine step, and one step can be long. On 23 and
24 November four engines were restarted as stalled; the card's own readings
(`gpu-health.sqlite`) tell two kinds apart:
- qwen36 and gemma26, 24 November, calls of about 200K tokens: the card stayed
  at its full 200 W through the whole minute without a counted token. It was
  working: one step that took longer than a minute (a long prefill, or a
  kernel tuned for a length it had not seen).
- qwen38, 23 November: the card fell to about 60 W, its idle draw, and stayed
  there. Nothing was being computed: that one was stuck.
So a minute without counted tokens while the card draws near its limit is a
long step, not a stall (`card_working`, given by the card's health monitor).
That patience has a ceiling, `LONG_STEP_S`: a step longer than that is
treated as stuck whatever the card draws, because a card can also be held at
full power by something gone wrong, or by another engine sharing it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .restart import StalledEngines

# How often the engine's report is read, at most, whatever the number of
# requests watching it. Small against the stall limit (60 s by default).
READ_EVERY_S = 2.0
# More reads than this missed in a row: nobody was watching the engine.
UNWATCHED_READS = 3
WORK = "tokens_processed"
# The longest one engine step may run without a counted token, while the
# card is working, before the engine counts as stuck all the same.
LONG_STEP_S = 600.0
# A long step is written in the operation log once it has lasted this long;
# steps of 10 to 20 s are ordinary on calls of 200K tokens.
TELL_AFTER_S = 60.0


def never_working() -> bool:
    """No reading of the card (the Mac, or the monitor off): only the counters judge."""
    return False


@dataclass(frozen=True, slots=True)
class CardWatch:
    """What lets a long step be told from a stall: whether the card works, and where to say so.

    `name` is the engine's entry, for the line written in `note`.
    """

    working: Callable[[], bool] = never_working
    note: Callable[[str], object] | None = None
    name: str = ""
    long_step_s: float = LONG_STEP_S


# Where nobody reads the card: only the counters judge.
NO_CARD = CardWatch()


class EngineProgress:
    """One engine's progress, shared by every request to it.

    `read()` is the engine's `live` report (a dict; empty when it could not be
    read). Progress is any change in `tokens_processed`, or an engine with
    nothing to do (no request running or waiting): an idle engine is not
    stuck. A report that cannot be read counts as no progress, because an
    engine too stuck to answer its own counters is the case being looked for.
    """

    def __init__(self, read: Callable[[], dict], clock: Callable[[], float] = time.monotonic,
                 read_every_s: float = READ_EVERY_S, card: CardWatch = NO_CARD) -> None:
        self._read = read
        self._clock = clock
        self._read_every_s = read_every_s
        self._card = card
        self._lock = threading.Lock()
        self._last_read = float("-inf")
        self._last_work: float | None = None
        self._last_progress = clock()
        self._last_token = self._last_progress
        self._in_long_step = False
        self._last_fold = float("-inf")

    def idle_for(self) -> float:
        """Seconds since the engine last did any work while it had some."""
        with self._lock:
            now = self._clock()
            if now - self._last_read > self._read_every_s * UNWATCHED_READS:
                # Nobody was asking: what happened meanwhile is unknown, so
                # the clock starts now rather than at the last look, hours ago.
                self._last_progress = self._last_token = now
            due = now - self._last_read >= self._read_every_s
            if not due:
                return now - self._last_progress
            self._last_read = now
        # The engine is asked outside the lock (audit m5): a slow answer holds
        # up only this caller; the others, already counted, answer at once.
        report = self._read()
        with self._lock:
            # Two slow reads may come back out of order: only the newer one is
            # folded in (the reviewer's note on m5).
            if now > self._last_fold:
                self._last_fold = now
                self._look(report, now)
            return now - self._last_progress

    def _look(self, report: dict, now: float) -> None:
        work = report.get(WORK)
        if work is None:
            return
        idle = not report.get("requests_running") and not report.get("requests_waiting")
        if idle or work != self._last_work:
            self._last_progress = self._last_token = now
            self._in_long_step = False
        elif now - self._last_token < self._card.long_step_s and self._card.working():
            # No token counted, but the card is computing: one long step.
            self._last_progress = now
            self._tell_long_step(now)
        self._last_work = work

    def _tell_long_step(self, now: float) -> None:
        """Say once per long step that it is waited for, when it has already outlasted a minute."""
        if self._in_long_step or now - self._last_token < TELL_AFTER_S:
            return
        self._in_long_step = True
        if self._card.note is not None:
            self._card.note(
                f"gateway: {self._card.name} counted no token for {now - self._last_token:.0f} s "
                "while the card worked at full power: a long step, waited for "
                f"(up to {self._card.long_step_s:.0f} s), not restarted")


class ProgressBook:
    """The `EngineProgress` of each engine port, made on first use."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._engines: dict[tuple[str, int], EngineProgress] = {}
        # Set once at start by whoever reads the card (`main.py`); until then
        # only the counters judge.
        self.card_working: Callable[[], bool] = never_working
        self.note: Callable[[str], object] | None = None

    def of(self, instance_id: str, port: int, read: Callable[[], dict]) -> EngineProgress:
        """The shared watcher for this instance on this port."""
        with self._lock:
            key = (instance_id, port)
            if key not in self._engines:
                card = CardWatch(lambda: self.card_working(),
                                 lambda line: self.note(line) if self.note else None, instance_id)
                self._engines[key] = EngineProgress(read, self._clock, card=card)
            return self._engines[key]

    def forget(self, instance_id: str) -> None:
        """Drop the watches on this instance: it was restarted, and its counters start again."""
        with self._lock:
            for key in [key for key in self._engines if key[0] == instance_id]:
                del self._engines[key]


class EngineWatches:
    """What the gateway keeps on its engines' health: their progress, and the restarts of stalled ones.

    `restart(instance_id, reason)` is the gateway's own way of stopping an engine
    (`Gateway._restart_stalled`); it runs once per stall (`restart.StalledEngines`).
    """

    def __init__(self, restart: Callable[[str, str], None],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.book = ProgressBook(clock)
        self.stalls = StalledEngines(restart)

    def watch_card(self, working: Callable[[], bool], note: Callable[[str], object]) -> None:
        """Let a working card hold off a restart (a long step), and say so in `note`."""
        self.book.card_working = working
        self.book.note = note

    def of(self, instance: dict, read: Callable[[], dict] | None) -> EngineProgress | None:
        """The shared watch on this entry's engine; None when it keeps no work counters."""
        if read is None:
            return None
        return self.book.of(instance["id"], instance["port"], read)
