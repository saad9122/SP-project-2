"""Tests for the model connection. No network needed."""
import io
import unittest
import urllib.error
from unittest.mock import patch

from common import Result, fail, fetch_json
from llm import MockLLM, OpenRouterLLM


class FetchTests(unittest.TestCase):
    def error_type(self, error):
        with patch("urllib.request.urlopen", side_effect=error):
            return fetch_json("https://example.com").error_type

    def test_http_errors_get_the_right_type(self):
        for code, expected in ((429, "rate_limit"), (408, "temporary"), (503, "temporary"), (404, "failed")):
            error = urllib.error.HTTPError("https://example.com", code, "", {}, io.BytesIO(b"details"))
            self.assertEqual(self.error_type(error), expected, code)

    def test_no_connection_is_temporary(self):
        self.assertEqual(self.error_type(urllib.error.URLError("no route")), "temporary")
        self.assertEqual(self.error_type(TimeoutError()), "temporary")


class ChatTests(unittest.TestCase):
    def chat(self, response):
        with patch("llm.fetch_json", return_value=response) as self.fetch:
            return OpenRouterLLM().chat("system", "user")

    def test_reply_text_is_returned(self):
        reply = self.chat(Result(True, {"choices": [{"message": {"content": "hello"}}]}))
        self.assertEqual(reply, Result(True, "hello"))
        self.assertEqual(self.fetch.call_args.args[1]["stop"], ["Observation:"])

    def test_error_inside_a_200_response_is_temporary(self):
        self.assertEqual(self.chat(Result(True, {"error": "overloaded"})).error_type, "temporary")

    def test_daily_limit_is_not_retried(self):
        reply = self.chat(fail("rate_limit", "Rate limit exceeded: free-models-per-day"))
        self.assertEqual(reply.error_type, "failed")

    def test_mock_replays_replies_and_records_prompts(self):
        llm = MockLLM(["one", fail("failed", "bad key")])
        self.assertEqual(llm.chat("s", "first"), Result(True, "one"))
        self.assertEqual(llm.chat("s", "second").error_type, "failed")
        self.assertEqual(llm.prompts, ["first", "second"])


if __name__ == "__main__":
    unittest.main()
