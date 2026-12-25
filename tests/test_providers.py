import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from evalforge.providers import Provider


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.request_data = json.loads(
            self.rfile.read(int(self.headers["Content-Length"]))
        )
        self.server.auth = self.headers.get("Authorization")
        self.send_response(self.server.code)
        self.end_headers()
        self.wfile.write(json.dumps(self.server.payload).encode())


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.server.code = 200
        thread = threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        )
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        env = patch.dict(
            os.environ, {"OPENAI_API_KEY": "dummy", "NO_PROXY": "127.0.0.1"}
        )
        env.start()
        self.addCleanup(env.stop)

    def run_model(self, provider, payload):
        self.server.payload = payload
        model = Provider(provider, "fixture")
        model.url = f"http://127.0.0.1:{self.server.server_port}/test"
        return model("Why?", ("Evidence",))

    def test_openai(self):
        response = {
            "status": "completed",
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": " yes "}],
                },
            ],
        }
        self.assertEqual(self.run_model("openai", response), "yes")
        self.assertEqual(self.server.auth, "Bearer dummy")
        self.assertFalse(self.server.request_data["store"])
        self.assertEqual(
            json.loads(self.server.request_data["input"]),
            dict(question="Why?", evidence=["Evidence"]),
        )

    def test_ollama(self):
        self.assertEqual(
            self.run_model("ollama", {"done": True, "message": {"content": "yes"}}),
            "yes",
        )
        self.assertIsNone(self.server.auth)
        self.assertFalse(self.server.request_data["stream"])
        self.assertEqual(len(self.server.request_data["messages"]), 2)

    def test_http_error(self):
        self.server.code = 429
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            self.run_model("openai", {})

    def test_incomplete(self):
        for provider in ("ollama", "openai"):
            with self.assertRaisesRegex(RuntimeError, "invalid"):
                self.run_model(provider, {"status": "incomplete", "done": False})

    def test_key_required(self):
        os.environ.pop("OPENAI_API_KEY")
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            Provider("openai", "fixture")
