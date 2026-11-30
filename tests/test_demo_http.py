# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise request validation in-process, without loading a model or opening a socket."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.cli import cmd_serve

try:
    import uvicorn
    from fastapi.testclient import TestClient
except ImportError:
    uvicorn = TestClient = None


@unittest.skipIf(TestClient is None, "requires FastAPI, Uvicorn and HTTPX")
class DemoHttpTests(unittest.TestCase):
    def test_malformed_requests_do_not_reach_model(self):
        transformers = Mock()
        model = transformers.AutoModelForCausalLM.from_pretrained.return_value
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(sys.modules, {"transformers": transformers}),
            patch.object(uvicorn, "run") as run,
        ):
            cmd_serve(Mock(model=folder, port=8000))
            with TestClient(run.call_args.args[0]) as client:
                for field, value in (
                    ("prompt", ""),
                    ("prompt", "x" * 32769),
                    ("max_tokens", 0),
                    ("max_tokens", 2049),
                    ("max_tokens", "42"),
                    ("temperature", -0.1),
                    ("temperature", "0.7"),
                ):
                    with self.subTest(field=field, value=repr(value)[:40]):
                        payload = {"prompt": "Summarize this note.", field: value}
                        response = client.post("/generate", json=payload)
                        self.assertEqual(response.status_code, 422)
                        self.assertIn(["body", field], [error["loc"] for error in response.json()["detail"]])
                self.assertEqual(client.get("/health").status_code, 200)
        model.generate.assert_not_called()
