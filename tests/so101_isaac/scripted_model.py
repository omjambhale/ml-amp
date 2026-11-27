"""A stand-in "model" for a free check of `amp eval so101 --corpus so101-isaac`: no API, no cost.

An OpenAI-compatible chat server on 127.0.0.1 that answers the AMP1 agent turn by turn:
1. the `python` tool with amp/robots/so101/isaac/scripted.py's source and `solve(ep)`;
2. the `finish_episode` tool;
3. after that, a plain "Done." with no tool call.
Everything else on the real path runs: amp eval's launcher, the gateway, the kernel sandbox, the
agent loop, the robot server and the SO-101 Isaac client.

    python tests/so101_isaac/scripted_model.py --port 30123 &
    # a models file serving qwen3.8-flash-next (wire openai-chat, no key) from that port, then
    AMP_MODELS_FILE=<it> amp eval so101 --corpus so101-isaac --model qwen3.8-flash-next ...
"""

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTED = Path(__file__).resolve().parents[2] / "src/amp/robots/so101/isaac/scripted.py"


def cell() -> str:
    return SCRIPTED.read_text() + "\n\nplan = solve(ep)\nprint('plan:', plan)\n"


def answer(messages: list[dict]) -> tuple[str | None, dict | None]:
    """(text, tool call) for the next turn, by how many tool results the agent has sent back."""
    done = sum(1 for m in messages if m.get("role") == "tool")
    if done == 0:
        return None, {"name": "python", "arguments": json.dumps({"code": cell(),
                                                                 "timeout_s": 900})}
    if done == 1:
        return None, {"name": "finish_episode", "arguments": "{}"}
    return "Done.", None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[scripted_model] " + fmt % args + "\n")

    def do_GET(self):  # /v1/models, for anything that lists them
        body = json.dumps({"data": [{"id": "scripted", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        text, call = answer(req.get("messages") or [])
        sys.stderr.write(f"[scripted_model] turn: {'tool ' + call['name'] if call else text}\n")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        base = {"id": f"scripted-{time.time_ns()}", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": req.get("model", "scripted")}
        delta = {"role": "assistant"}
        if call:
            delta["tool_calls"] = [{"index": 0, "id": f"call_{time.time_ns()}", "type": "function",
                                    "function": call}]
        else:
            delta["content"] = text
        chunks = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {**base, "choices": [{"index": 0, "delta": {},
                                        "finish_reason": "tool_calls" if call else "stop"}]},
                  {**base, "choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                                                    "total_tokens": 1050}}]
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=30123)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
