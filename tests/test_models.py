import json
import unittest
from unittest.mock import MagicMock

import requests

from app_core.config import Settings
from app_core.models import LLMManager, OllamaTimeoutError


class OllamaManagerTest(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()
        self.manager = LLMManager(self.settings)

    def test_defaults_are_sized_for_cpu_runtime(self):
        self.assertEqual(self.settings.llm_num_ctx, 2048)
        self.assertEqual(self.settings.llm_max_tokens, 256)
        self.assertEqual(self.settings.llm_timeout, 600)
        self.assertEqual(self.settings.llm_connect_timeout, 10)

    def test_generate_uses_local_generate_endpoint_and_limits(self):
        response = MagicMock()
        response.json.return_value = {"response": "Local answer"}
        self.manager.session.post = MagicMock(return_value=response)

        answer = self.manager.generate("Question", "System")

        self.assertEqual(answer, "Local answer")
        args, kwargs = self.manager.session.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:11434/api/generate")
        self.assertEqual(kwargs["timeout"], (10, 600))
        self.assertEqual(kwargs["json"]["options"]["num_ctx"], 2048)
        self.assertEqual(kwargs["json"]["options"]["num_predict"], 256)
        self.assertEqual(kwargs["json"]["keep_alive"], "10m")

    def test_stream_skips_malformed_lines_and_emits_tokens(self):
        response = MagicMock()
        response.iter_lines.return_value = iter([
            b'{"response":"Grounded ","done":false}',
            b'{malformed',
            json.dumps({"response": "answer", "done": False}).encode(),
            b'{"response":"","done":true}',
        ])
        response.__enter__.return_value = response
        self.manager.session.post = MagicMock(return_value=response)
        tokens = []

        answer = self.manager.generate("Question", "System", tokens.append)

        self.assertEqual(answer, "Grounded answer")
        self.assertEqual("".join(tokens), answer)
        self.assertTrue(self.manager.session.post.call_args.kwargs["json"]["stream"])

    def test_stream_timeout_preserves_partial_response(self):
        def lines():
            yield b'{"response":"partial","done":false}'
            raise requests.ReadTimeout("slow model")

        response = MagicMock()
        response.iter_lines.return_value = lines()
        response.__enter__.return_value = response
        self.manager.session.post = MagicMock(return_value=response)

        with self.assertRaises(OllamaTimeoutError) as raised:
            self.manager.generate("Question", "System", lambda token: None)

        self.assertEqual(raised.exception.partial_response, "partial")


if __name__ == "__main__":
    unittest.main()
