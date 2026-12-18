"""A tiny stand-in for Ollama's native API, used by the tests (no real model needed).
It answers with the offline mock heuristics and imitates Ollama's context handling:
a prompt longer than num_ctx tokens is cut and reported as filling the window."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from wtsl.llm import mock_complete

MODELS = {"qwen2.5:7b", "llama3.1:8b", "mistral:7b", "gemma3:12b"}


def _task(prompt: str) -> str:
    if "<summary>" in prompt:
        return "judge"
    if '"facts": [' in prompt:
        return "draft_facts"
    if prompt.startswith("List every piece of negative"):
        return "extract_negatives"
    return "summarize_baseline"


class Handler(BaseHTTPRequestHandler):
    requests_seen: list = []

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"name": m} for m in sorted(MODELS)]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests_seen.append(body)
        if body["model"] not in MODELS:
            return self._send(404, {"error": f"model '{body['model']}' not found, try pulling it first"})
        prompt = body["messages"][-1]["content"]
        num_ctx = body.get("options", {}).get("num_ctx", 4096)
        tokens = int(len(prompt.split()) * 1.3)
        if tokens > num_ctx:
            prompt_eval = num_ctx            # Ollama keeps the end and drops the start
            words = prompt.split()
            prompt = " ".join(words[len(words) - int(num_ctx / 1.3):])
        else:
            prompt_eval = tokens
        if "code word" in prompt:
            out = "PELICAN-47" if "PELICAN-47" in prompt else "I don't know"
        else:
            out = mock_complete(prompt, _task(prompt))
        self._send(200, {"model": body["model"], "message": {"role": "assistant", "content": out},
                         "done": True, "done_reason": "stop", "prompt_eval_count": prompt_eval,
                         "eval_count": len(out.split()), "total_duration": 2e9,
                         "prompt_eval_duration": 1e9, "eval_duration": 1e9})

    def log_message(self, *a):
        pass


def start(port: int = 0):
    srv = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
