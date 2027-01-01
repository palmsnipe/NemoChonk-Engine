import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from http_server import make_handler


class _FakeTokenizer:
    bos_id = 1
    eos_id = 2
    num_special = 10

    def encode_text(self, text: str) -> list[int]:
        return [100 + b for b in text.encode("utf-8")]

    def encode_chat(self, messages, **_kwargs):
        out = [self.bos_id]
        for m in messages:
            out.extend(self.encode_text(str(m.get("content", ""))))
        return out, []

    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str:
        raw = bytearray()
        for tid in ids:
            if tid < self.num_special:
                continue
            if 100 <= tid < 356:
                raw.append(tid - 100)
        return raw.decode("utf-8", errors="replace")


class _FakeEngine:
    def __init__(self, events=None, max_seq_len=1048576):
        self.events = list(events or [])
        self.max_seq_len = max_seq_len
        self.requests = []

    def health(self):
        return {"ok": True, "max_seq_len": self.max_seq_len}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.requests.append(req)
        for ev in self.events:
            yield ev

    def score(self, prompt_ids):
        self.requests.append({"score": 1, "prompt_ids": list(prompt_ids)})
        return {
            "ok": True,
            "prompt_tokens": len(prompt_ids),
            "nll": [0.5 * (i + 1) for i in range(len(prompt_ids) - 1)],
            "top": list(prompt_ids[1:]),
        }


def _post(handler_cls, path: str, body: dict, headers: dict | None = None):
    raw = json.dumps(body).encode("utf-8")
    h = handler_cls.__new__(handler_cls)
    h.path = path
    h.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json", **(headers or {})}
    h.rfile = io.BytesIO(raw)
    h.wfile = io.BytesIO()
    h.close_connection = False
    status_holder = []

    def _send_response(code, _msg=None):
        status_holder.append(code)

    h.send_response = _send_response
    h.send_header = MagicMock()
    h.end_headers = MagicMock()
    h.do_POST()
    return status_holder[0], h.wfile.getvalue()


class TokenizeAndCompletionsTest(unittest.TestCase):
    def _make(self, events=None):
        tok = _FakeTokenizer()
        eng = _FakeEngine(events=events)
        cls = make_handler(eng, tok, "test-model")
        return cls, eng, tok

    def test_tokenize_prompt_and_messages(self):
        cls, _, _ = self._make()
        status, raw = _post(cls, "/tokenize", {"prompt": "hi"})
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(data["tokens"], [1, 100 + ord("h"), 100 + ord("i")])
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["max_model_len"], 1048576)

        status2, raw2 = _post(cls, "/v1/tokenize", {"prompt": "hi", "add_special_tokens": False})
        self.assertEqual(status2, 200)
        self.assertEqual(json.loads(raw2)["tokens"], [100 + ord("h"), 100 + ord("i")])

        status3, raw3 = _post(cls, "/tokenize", {"messages": [{"role": "user", "content": "ok"}]})
        self.assertEqual(status3, 200)
        self.assertEqual(json.loads(raw3)["count"], 3)

    def test_completions_list_of_int_and_nested_list(self):
        events = [
            {"token": 100 + ord("A")},
            {"token": 2},
            {"done": True, "prompt_tokens": 4, "cached_tokens": 2, "generated_tokens": 1},
        ]
        cls, eng, _ = self._make(events=events)
        status, raw = _post(cls, "/v1/completions", {"prompt": [1, 110, 111, 112], "max_tokens": 8})
        self.assertEqual(status, 200)
        self.assertEqual(eng.requests[0]["prompt_ids"], [1, 110, 111, 112])
        data = json.loads(raw)
        self.assertEqual(data["choices"][0]["text"], "A")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["usage"]["prompt_tokens_details"]["cached_tokens"], 2)

        status2, _ = _post(cls, "/v1/completions", {"prompt": [[1, 110, 111]], "max_tokens": 8})
        self.assertEqual(status2, 200)
        self.assertEqual(eng.requests[1]["prompt_ids"], [1, 110, 111])

    def test_completions_streaming_and_stop_seq(self):
        events = [
            {"token": 100 + ord("h")},
            {"token": 100 + ord("i")},
            {"token": 100 + ord("!")},
            {"token": 100 + ord("x")},
            {"done": True, "prompt_tokens": 3, "cached_tokens": 1, "generated_tokens": 4},
        ]
        cls, _, _ = self._make(events=events)
        status, raw = _post(
            cls,
            "/v1/completions",
            {"prompt": [1, 110, 111], "max_tokens": 16, "stream": True, "stop": ["!"]},
        )
        self.assertEqual(status, 200)
        chunks = [
            json.loads(line[6:])
            for line in raw.decode("utf-8").splitlines()
            if line.startswith("data: {")
        ]
        text = "".join(c["choices"][0]["text"] for c in chunks)
        self.assertEqual(text, "hi")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("data: [DONE]", raw.decode("utf-8"))

        # Normal stream without early stop sequence reports engine cached_tokens from done event
        status2, raw2 = _post(
            cls,
            "/v1/completions",
            {"prompt": [1, 110, 111], "max_tokens": 16, "stream": True},
        )
        self.assertEqual(status2, 200)
        chunks2 = [
            json.loads(line[6:])
            for line in raw2.decode("utf-8").splitlines()
            if line.startswith("data: {")
        ]
        self.assertEqual("".join(c["choices"][0]["text"] for c in chunks2), "hi!x")
        self.assertEqual(chunks2[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 1)

    def test_rejects_bad_prompt_and_respects_auth(self):
        cls, _, _ = self._make()
        with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": "secret"}):
            status, _ = _post(cls, "/tokenize", {"prompt": "hi"})
            self.assertEqual(status, 401)
            status_ok, _ = _post(cls, "/tokenize", {"prompt": "hi"}, headers={"Authorization": "Bearer secret"})
            self.assertEqual(status_ok, 200)
            status_bad, _ = _post(cls, "/v1/completions", {"prompt": [-1]}, headers={"Authorization": "Bearer secret"})
            self.assertEqual(status_bad, 400)

    def test_completions_echo_and_prompt_logprobs(self):
        cls, eng, _ = self._make()
        pids = [1, 100 + ord("h"), 100 + ord("i")]
        status, raw = _post(
            cls,
            "/v1/completions",
            {"prompt": pids, "max_tokens": 0, "echo": True, "logprobs": 1},
        )
        self.assertEqual(status, 200)
        data = json.loads(raw)
        lp = data["choices"][0]["logprobs"]
        self.assertEqual(lp["token_logprobs"], [None, -0.5, -1.0])
        self.assertEqual(len(lp["tokens"]), 3)
        self.assertEqual(data["usage"]["prompt_tokens"], 3)

        status2, raw2 = _post(
            cls,
            "/v1/completions",
            {"prompt": pids, "max_tokens": 0, "prompt_logprobs": 1},
        )
        self.assertEqual(status2, 200)
        plp = json.loads(raw2)["choices"][0]["prompt_logprobs"]
        self.assertIsNone(plp[0])
        self.assertAlmostEqual(plp[1][str(pids[1])]["logprob"], -0.5)
        self.assertAlmostEqual(plp[2][str(pids[2])]["logprob"], -1.0)
        self.assertEqual(len(eng.requests), 2)


if __name__ == "__main__":
    unittest.main()
