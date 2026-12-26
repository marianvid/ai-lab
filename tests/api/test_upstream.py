"""The connection to an engine, read on its own thread."""

import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from ai_lab.api import upstream as upstream_module
from ai_lab.api.upstream import END, FAILED, HEAD, PIECE, Upstream


# The longest an engine holds its answer for a test (a safety net: the test releases it).
HOLD_LIMIT_S = 60.0
# How long a stopped reader may take to end. The engine holds its answer until
# the test has checked, so only stop() can end the reader in time, whatever the
# machine's load: a longer limit lets a slow scheduler finish, never a broken
# stop() pass.
STOP_LIMIT_S = 30.0


class Engine(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    pieces = (b"one", b"two")
    pause_s = 0.0
    # When set, the engine holds its answer until the test releases it.
    hold: threading.Event | None = None
    asked: list[str] = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        self.asked.append(self.path)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        time.sleep(self.pause_s)
        if self.hold is not None:
            self.hold.wait(HOLD_LIMIT_S)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for piece in self.pieces:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class UpstreamTests(unittest.TestCase):
    def serve(self, **behaviour):
        handler = type("Handler", (Engine,), behaviour)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1/completions?x=1"

    def events(self, upstream, until=END):
        seen = []
        while True:
            kind, value = upstream.events.get(timeout=5)
            seen.append((kind, value))
            if kind in (until, FAILED):
                return seen

    def test_the_head_then_every_piece_then_the_end(self):
        upstream = Upstream(self.serve(), b"{}", "application/json", 5.0)
        seen = self.events(upstream)
        self.assertEqual(seen[0][0], HEAD)
        self.assertEqual(seen[0][1].status, 200)
        body = b"".join(value for kind, value in seen if kind == PIECE)
        self.assertEqual(body, b"onetwo")
        self.assertEqual(seen[-1], (END, None))
        upstream.stop()

    def test_a_request_stopped_before_it_was_sent_never_reaches_the_engine(self):
        # A full run once failed the test below: stop() closed the connection
        # before the reading thread sent the request, and http.client opened a
        # new one, so the engine ran it anyway. This fixes the order that run had.
        asked: list[str] = []
        url = self.serve(pause_s=5.0, asked=asked)
        held: list[threading.Thread] = []

        class Held(threading.Thread):
            """The reading thread, started only when the test says (no other thread is held)."""

            def start(self):
                held.append(self)
        module = types.SimpleNamespace(Thread=Held, Event=threading.Event)
        with mock.patch.object(upstream_module, "threading", module):
            upstream = Upstream(url, b"{}", "application/json", 10.0)
        upstream.stop()
        threading.Thread.start(held[0])
        self.assertTrue(upstream.ended(2.0), "the reader waited for an answer it should not ask for")
        self.assertEqual(asked, [])

    def test_stopping_before_the_answer_ends_the_reading_thread(self):
        hold = threading.Event()
        self.addCleanup(hold.set)
        upstream = Upstream(self.serve(hold=hold), b"{}", "application/json", HOLD_LIMIT_S)
        upstream.stop()
        ended = upstream.ended(STOP_LIMIT_S)
        self.assertFalse(hold.is_set(), "the engine answered before the check")
        self.assertTrue(ended, "the reader still ran after stop(), with the answer held back")
        self.assertTrue(upstream.events.empty(), "nothing is handed over once stopped")

    def test_an_engine_that_is_not_there_fails_at_once(self):
        with self.assertRaises(OSError):
            Upstream("http://127.0.0.1:9/v1/completions", b"{}", "application/json", 1.0)

    def test_a_reading_thread_nobody_reads_from_stops_when_told(self):
        many = tuple(b"x" * 10 for _ in range(400))
        upstream = Upstream(self.serve(pieces=many), b"{}", "application/json", 5.0)
        deadline = time.monotonic() + 5
        while not upstream.events.full() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(upstream.events.full(), "the queue should fill and pause the reader")
        upstream.stop()
        self.assertTrue(upstream.ended(5.0), "a paused reader must notice it was stopped")


if __name__ == "__main__":
    unittest.main()
