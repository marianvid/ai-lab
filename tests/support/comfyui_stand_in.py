"""A stand-in ComfyUI process for the image bridge's tests (`images/comfyui_server.py`).

Run as the bridge runs ComfyUI: `python comfyui_stand_in.py --listen ... --port N ...`.
It answers the calls the bridge makes (`/system_stats`, `/upload/image`,
`/prompt`, `/history/<id>`, `/view`, `/interrupt`) and writes each one, as a
JSON line, to the file named by AI_LAB_TEST_COMFY_LOG. A workflow holding
"__HANG__" never finishes; one holding "__NO_IMAGE__" finishes with no image.
With AI_LAB_TEST_COMFY_EXIT set, it exits at once, as a broken install does.
"""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PNG = b"\x89PNG\r\n\x1a\n" + b"stand-in image"


def log(entry: dict) -> None:
    with open(os.environ["AI_LAB_TEST_COMFY_LOG"], "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


class Comfy(BaseHTTPRequestHandler):
    prompts: dict[str, str] = {}

    def reply(self, body: bytes, kind: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        if self.path == "/system_stats":
            self.reply(b"{}")
        elif self.path.startswith("/history/"):
            prompt_id = self.path.rsplit("/", 1)[1]
            text = self.prompts.get(prompt_id, "")
            if "__HANG__" in text:
                self.reply(b"{}")
                return
            images = [] if "__NO_IMAGE__" in text else [
                {"filename": "out.png", "subfolder": "", "type": "output"}]
            self.reply(json.dumps({prompt_id: {"outputs": {"9": {"images": images}}}}).encode())
        elif self.path.startswith("/view?"):
            log({"view": self.path})
            self.reply(PNG, "image/png")
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/upload/image":
            log({"upload": len(body), "has_image": b"input-image-bytes" in body})
            self.reply(b'{"name": "input-1.png"}')
        elif self.path == "/prompt":
            workflow = json.loads(body)["prompt"]
            prompt_id = f"p{len(self.prompts) + 1}"
            self.prompts[prompt_id] = json.dumps(workflow)
            log({"prompt": workflow})
            self.reply(json.dumps({"prompt_id": prompt_id}).encode())
        elif self.path == "/interrupt":
            log({"interrupt": True})
            self.reply(b"{}")
        else:
            self.send_error(404)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - the base class's name
        pass


def main() -> None:
    log({"argv": sys.argv[1:]})
    if os.environ.get("AI_LAB_TEST_COMFY_EXIT"):
        raise SystemExit(1)
    port = int(sys.argv[sys.argv.index("--port") + 1])
    ThreadingHTTPServer(("127.0.0.1", port), Comfy).serve_forever()


if __name__ == "__main__":
    main()
