"""Exercise the HTTP handler in memory, without a model, GPU or listening socket."""

import base64
import contextlib
import io
import json
import os
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import EpsImagePlugin, Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _parse_args, make_handler
from tekken_tokenizer import TekkenTokenizer, load_pil_image


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
NAMED = {"type": "function", "function": {"name": "lookup"}}
SECOND = {"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}
START, ARGS, CALL_ID, EOS, THINK, END_THINK = 701, 702, 703, 704, 705, 706
MARKERS = {"[TOOL_CALLS]": START, "[ARGS]": ARGS, "[CALL_ID]": CALL_ID,
           "[THINK]": THINK, "[/THINK]": END_THINK}


class ChatOptionsTest(unittest.TestCase):
    def post(self, pieces=("ok",), *, done=True, confirmed=True, fallback=False, image=False,
             engine_stats=None, **options):
        self.engine = Mock()
        self.engine.health.return_value = getattr(self, "health", {"max_seq_len": 4096})
        # Use the real forced-tool logic without loading the model vocabulary.
        self.tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
        self.tokenizer.eos_id = EOS
        images = [(1, 1, bytes(12))] if image else []
        self.tokenizer.encode_chat = Mock(return_value=([42], images))
        self.tokenizer._mc_tok = None if fallback else Mock()
        if not fallback:
            native = self.tokenizer._mc_tok.instruct_tokenizer.tokenizer
            native.get_special_token.side_effect = MARKERS.__getitem__
            native.encode.side_effect = lambda text, **kw: list(text.encode())
        # Integers are control IDs or ASCII bytes. Strings represent ordinary decoded tokens.
        vocab = {i: piece for i, piece in enumerate(pieces) if isinstance(piece, str)}
        vocab.update({v: k for k, v in MARKERS.items()})
        special = {*MARKERS.values(), EOS}

        def decode_ids(ids, skip_special=False):
            return "".join(vocab[i] if i in vocab else chr(i) for i in ids
                           if not (skip_special and i in special))

        self.tokenizer.decode_ids = decode_ids
        events = [{"token": i if isinstance(piece, str) else piece} for i, piece in enumerate(pieces)]
        if done:
            done_event = {"done": True, "tool_header": confirmed, "generated_tokens": len(pieces), "cached_tokens": 7}
            done_event.update(engine_stats or {})
            events.append(done_event)
        # EngineClient.stream_tokens is a generator; the server closes it to end an engine request.
        self.engine.stream_tokens.side_effect = lambda *args, **kwargs: (ev for ev in events)
        messages = [{"role": "user", "content": "Hello"}]
        body = json.dumps({"model": "test", "messages": messages, **options}).encode()
        request = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request + body)
        reply = io.BytesIO()
        sock.sendall.side_effect = reply.write
        ring = Mock() if image else None
        if ring:
            ring.publish_images.return_value = ([{"height": 1, "width": 1}], [0], [1])
        handler = make_handler(self.engine, self.tokenizer, "test", shm_ring=ring)
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536"}
        with patch.dict(os.environ, env), patch.object(handler, "log_message"):
            handler(sock, ("127.0.0.1", 1), None)
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            return response.status, response.getheader("Content-Type"), response.read()

    def assert_rejected(self, param, value, tools=TOOLS, **kwargs):
        for stream in (False, True):
            with self.subTest(param=param, value=value, stream=stream):
                status, content_type, payload = self.post(tools=tools, stream=stream, **kwargs, **{param: value})
                self.assertEqual(status, 400)
                self.assertEqual(content_type, "application/json")
                error = json.loads(payload)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertEqual(error["param"], param)
                self.assertTrue(error["message"])
                self.tokenizer.encode_chat.assert_not_called()
                self.engine.stream_tokens.assert_not_called()

    @patch.dict(os.environ, NC_DIRECT_PREFIX_CACHE="1")
    def test_direct_answers_prefill_once_before_json_or_stream(self):
        for stream in (False, True):
            for options in ({"reasoning_effort": "none"},
                            {"chat_template_kwargs": {"enable_thinking": False}},
                            {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}},
                            {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}},
                            {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}):
                with self.subTest(stream=stream, options=options):
                    status, _, data = self.post(stream=stream, max_tokens=7, tools=TOOLS, **options)
                    self.assertEqual(status, 200)
                    self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs["reasoning_effort"], "low")
                    req = self.engine.stream_tokens.call_args.args[0]
                    self.assertEqual(req["prompt_ids"], [42, THINK, END_THINK])
                    self.assertEqual(req["cache_before_suffix"], 2)
                    self.assertEqual(req["max_tokens"], 7)
                    self.assertNotIn(b"[THINK]", data)
                    self.assertIn(b'"ok"', data)

    @patch.dict(os.environ, NC_DIRECT_PREFIX_CACHE="1")
    def test_flash_blank_thinking_block(self):
        self.health = {"max_seq_len": 4096, "direct_suffix_max": 3}
        for stream in (False, True):
            status, _, data = self.post(stream=stream, reasoning_effort="none", cache_before_suffix=2)
            self.assertEqual(status, 200)
            req = self.engine.stream_tokens.call_args.args[0]
            self.assertEqual(req["prompt_ids"], [42, THINK, 10, END_THINK])
            self.assertEqual(req["cache_before_suffix"], 3)
            self.assertIn(b'"ok"', data)
        self.post(enable_thinking=False, image=True)
        self.assertNotIn("cache_before_suffix", self.engine.stream_tokens.call_args.args[0])
        self.post(reasoning_effort="high", cache_before_suffix=3)
        self.assertEqual(self.engine.stream_tokens.call_args.args[0]["prompt_ids"], [42])
        self.health["max_seq_len"] = 4
        self.post(thinking=False, max_tokens=1)
        self.assertEqual(self.engine.stream_tokens.call_args.args[0]["prompt_ids"], [42, THINK, END_THINK])

    def test_existing_reasoning_and_forced_calls(self):
        for options in ({}, {"reasoning_effort": None}, {"reasoning_effort": "low"},
                        {"reasoning_effort": "high"}, {"reasoning_effort": "max"},
                        {"chat_template_kwargs": {"enable_thinking": True}},
                        {"chat_template_kwargs": {"unrelated": 1}}):
            status, _, data = self.post((THINK, "work", END_THINK, "ok"), **options)
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.stream_tokens.call_args.args[0]["prompt_ids"], [42])
            self.assertNotIn("cache_before_suffix", self.engine.stream_tokens.call_args.args[0])
            self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs["reasoning_effort"],
                             options.get("reasoning_effort") or "high")
            self.assertEqual(json.loads(data)["choices"][0]["message"]["reasoning"], "work")
        for choice in (NAMED, "required"):
            pieces = (START, *b"lookup", ARGS, "{}", EOS)
            status, _, _ = self.post(pieces, tools=TOOLS, tool_choice=choice, reasoning_effort="none")
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.stream_tokens.call_args.args[0]["prompt_ids"], [42])
            self.assertNotIn("cache_before_suffix", self.engine.stream_tokens.call_args.args[0])

    def test_cache_hint_is_internal_and_optional(self):
        status, _, _ = self.post(reasoning_effort="low", cache_before_suffix=2)
        self.assertEqual(status, 200)
        self.assertNotIn("cache_before_suffix", self.engine.stream_tokens.call_args.args[0])
        with patch.dict(os.environ, NC_DIRECT_PREFIX_CACHE="0"):
            status, _, _ = self.post(reasoning_effort="none")
        self.assertEqual(status, 200)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(req["prompt_ids"], [42, THINK, END_THINK])
        self.assertNotIn("cache_before_suffix", req)

    @patch.dict(os.environ, NC_DIRECT_PREFIX_CACHE="1")
    def test_image_prompt_has_no_cache_hint(self):
        status, _, _ = self.post(image=True, reasoning_effort="none")
        self.assertEqual(status, 200)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertIn("images", req)
        self.assertEqual(req["prompt_ids"], [42, THINK, END_THINK])
        self.assertNotIn("cache_before_suffix", req)

    def test_invalid_thinking_options(self):
        self.assert_rejected("chat_template_kwargs", [], tools=None)
        for val in ("false", 0, None):
            status, _, data = self.post(chat_template_kwargs={"enable_thinking": val})
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(data)["error"]["param"], "chat_template_kwargs.enable_thinking")
            self.engine.stream_tokens.assert_not_called()
        self.assert_rejected("reasoning_effort", "none", fallback=True)
        with patch.dict(MARKERS, {"[/THINK]": THINK}):
            self.assert_rejected("reasoning_effort", "none")

    def test_direct_usage_and_model_reopening_thinking(self):
        for stream in (False, True):
            status, _, payload = self.post(
                (THINK, "work", END_THINK, "answer"), reasoning_effort=" NoNe ", stream=stream)
            self.assertEqual(status, 200)
            self.assertEqual(self.engine.stream_tokens.call_args.args[0]["prompt_ids"], [42, THINK, END_THINK])
            if stream:
                chunks = [json.loads(line[6:]) for line in payload.splitlines()
                          if line.startswith(b"data: {")]
                reply = chunks[-1]
                parts = [c["choices"][0]["delta"] for c in chunks]
                self.assertEqual("".join(x.get("reasoning", "") for x in parts), "work")
                self.assertEqual("".join(x.get("content", "") for x in parts), "answer")
            else:
                reply = json.loads(payload)
                message = reply["choices"][0]["message"]
                self.assertEqual((message["reasoning"], message["content"]), ("work", "answer"))
            self.assertEqual(reply["usage"]["prompt_tokens"], 3)
            self.assertEqual(reply["usage"]["completion_tokens"], 4)

    def test_direct_can_still_choose_a_tool(self):
        pieces = (START, "lookup", ARGS, '{"id":42}', EOS)
        status, _, payload = self.post(pieces, tools=TOOLS, tool_choice="auto",
                                       chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(status, 200)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(req["prompt_ids"], [42, THINK, END_THINK])
        self.assertNotIn("tool_header_ids", req)
        call, = json.loads(payload)["choices"][0]["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"id": 42})

    def test_invalid_forced_requests(self):
        for tools in (None, [], {}, [None], TOOLS * 2, [{"type": "custom"}], [{"type": "function"}],
                      [{"type": "function", "function": {"name": "x[ARGS]"}}],
                      [{"type": "function", "function": {"name": "x", "strict": True}}]):
            self.assert_rejected("tool_choice", "required", tools=tools)
        self.assert_rejected("tool_choice", NAMED, tools=[SECOND])
        self.assert_rejected("tool_choice", NAMED, fallback=True)
        self.assert_rejected("tool_choice", {"type": "function", "function": {"name": []}})

    def test_force_another_call_after_a_result(self):
        prior = {"id": "Trial0001", "type": "function", "function": {
            "name": "calculator", "arguments": '{"expression":"7*8"}'}}
        messages = [
            {"role": "user", "content": "What is 7 times 8?"},
            {"role": "assistant", "content": None, "tool_calls": [prior]},
            {"role": "tool", "name": "calculator", "tool_call_id": prior["id"], "content": "56"},
        ]
        named = {"type": "function", "function": {"name": "calculator"}}
        for choice, tools in (("required", [SECOND]), (named, [SECOND, *TOOLS])):
            with self.subTest(choice=choice):
                pieces = (START, *b'calculator', ARGS, '{"expression":', '"7*8"}', EOS)
                status, _, payload = self.post(pieces, messages=messages, tools=tools, tool_choice=choice)
                self.assertEqual(status, 200)
                self.assertEqual(self.tokenizer.encode_chat.call_args.args[0], messages)
                req = self.engine.stream_tokens.call_args.args[0]
                self.assertEqual(req["prompt_ids"], [42])
                self.assertEqual(req["tool_header_ids"], [START, *b"calculator", ARGS])
                self.assertEqual(req["stop_ids"], [EOS, START])
                response = json.loads(payload)
                self.assertEqual(response["usage"]["completion_tokens"], len(pieces))
                result, = response["choices"]
                self.assertEqual(result["finish_reason"], "tool_calls")
                self.assertIsNone(result["message"]["content"])
                call, = result["message"]["tool_calls"]
                self.assertRegex(call["id"], r"^[a-zA-Z0-9]{9}$")
                self.assertNotEqual(call["id"], prior["id"])
                self.assertEqual(call["function"], prior["function"])

    def test_multi_tool_required_allows_model_selection(self):
        args = '{"text":"[TOOL_CALLS] [ARGS] </s>"}'
        for name in ("calculator", "lookup"):
            with self.subTest(name=name):
                pieces = (START, *name.encode(), ARGS, args, START)
                status, _, payload = self.post(pieces, tools=[SECOND, *TOOLS], tool_choice="required")
                self.assertEqual(status, 200)
                req = self.engine.stream_tokens.call_args.args[0]
                self.assertEqual(req["prompt_ids"], [42])
                self.assertEqual(req["tool_header_ids"], [START, *b"calculator", ARGS, -1, START, *b"lookup", ARGS])
                call, = json.loads(payload)["choices"][0]["message"]["tool_calls"]
                self.assertEqual(call["function"], {"name": name, "arguments": args})

    def test_named_choice_with_conflicting_prompt_and_shared_prefix(self):
        archive = {"type": "function", "function": {"name": "lookup_archive"}}
        choice = {"type": "function", "function": {"name": "lookup_archive"}}
        tools = [*TOOLS, archive]
        messages = [{"role": "user", "content": "Use lookup for Paris."}]
        pieces = (START, *b"lookup_archive", ARGS, '{"city":"Paris"}', EOS)
        for mode in (choice, "required", "auto"):
            with self.subTest(mode=mode):
                output = ("ok", EOS) if mode == "auto" else pieces
                status, _, _ = self.post(output, messages=messages, tools=tools, tool_choice=mode)
                self.assertEqual(status, 200)
                self.tokenizer.encode_chat.assert_called_once_with(
                    messages, reasoning_effort="high", tools=[archive] if mode == choice else tools,
                    continue_final=False)
                if mode == choice:
                    req = self.engine.stream_tokens.call_args.args[0]
                    self.assertEqual(req["tool_header_ids"], [START, *b"lookup_archive", ARGS])
                self.assertEqual(tools, [*TOOLS, archive])

    def test_stream_validated_tool_and_usage(self):
        status, mime, payload = self.post((START, *b'lookup', ARGS, '{"id":42}', EOS), tools=TOOLS, tool_choice=NAMED, stream=True)
        self.assertEqual((status, mime), (200, "text/event-stream"))
        first, last, end = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(end, b"[DONE]")
        first, last = json.loads(first), json.loads(last)
        self.assertEqual(first["object"], "chat.completion.chunk")
        self.assertEqual(first["id"], last["id"])
        delta = first["choices"][0]["delta"]
        self.assertEqual(delta["role"], "assistant")
        call, = delta["tool_calls"]
        self.assertEqual((call["index"], call["type"]), (0, "function"))
        self.assertEqual(call["function"], {"name": "lookup", "arguments": '{"id":42}'})
        self.assertEqual(last["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], 7)
        self.assertEqual(last["usage"]["completion_tokens"], 10)

    def test_invalid_output_never_reaches_clients_as_a_call(self):
        for stream in (False, True):
            expected_mime = "text/event-stream" if stream else "application/json"
            for pieces in ((), (EOS,), ("answer", EOS), ("{", EOS), ("[]", EOS), ('{"n":NaN}', EOS),
                           ('{"x":NaN,"x":1}', EOS), ('{"x":{"y":1,"y":2}}', EOS), ('{"x":1e999}', EOS),
                           ('{"x":"', ARGS, '"}', EOS),
                           ("{} trailing", EOS), ("{}",), ("{}", START, "{}", EOS),
                           ("calculator", ARGS, "{}", EOS)):
                with self.subTest(stream=stream, pieces=pieces):
                    status, mime, payload = self.post((START, *b"lookup", ARGS, *pieces), tools=[SECOND, *TOOLS], tool_choice=NAMED,
                                                     stream=stream)
                    self.assertEqual((status, mime), (200, expected_mime))
                    self.assertNotIn(b"tool_calls", payload)
                    expected_content = "lookup" + "".join(p for p in pieces if isinstance(p, str))
                    expected_finish = "stop" if EOS in pieces else "length"
                    if stream:
                        events = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
                        self.assertEqual(events[-1], b"[DONE]")
                        delta = json.loads(events[0])["choices"][0]["delta"]
                        self.assertEqual(delta["content"], expected_content)
                        last = json.loads(events[-2])
                        self.assertEqual(last["choices"][0]["finish_reason"], expected_finish)
                        self.assertIn("usage", last)
                    else:
                        body = json.loads(payload)
                        self.assertEqual(body["choices"][0]["finish_reason"], expected_finish)
                        self.assertEqual(body["choices"][0]["message"]["content"], expected_content)
                        self.assertNotIn("tool_calls", body["choices"][0]["message"])
            for pieces in ((START, *b"unknown", ARGS, "{}", EOS), ("lookup[ARGS]{}", EOS),
                           (START, *b"lookup", CALL_ID, ARGS, "{}", EOS)):
                status, _, payload = self.post(pieces, tools=[SECOND, *TOOLS], tool_choice="required", stream=stream)
                self.assertEqual(status, 200)
                self.assertNotIn(b"tool_calls", payload)
            valid = (START, *b"lookup", ARGS, "{}", EOS)
            for flags in ({"done": False}, {"confirmed": False}):
                status, _, _ = self.post(valid, tools=TOOLS, tool_choice="required", stream=stream, **flags)
                self.assertEqual(status, 502)
            wrong = (START, *b"calculator", ARGS, "{}", EOS)
            status, _, payload = self.post(wrong, tools=[SECOND, *TOOLS], tool_choice=NAMED, stream=stream)
            self.assertEqual(status, 200)
            self.assertNotIn(b"tool_calls", payload)

    def test_other_unsupported_tool_choices(self):
        for choice in ("invalid", {}, [], False):
            self.assert_rejected("tool_choice", choice)

    def test_unsupported_response_formats(self):
        for fmt in ({}, [], "text", {"type": "unknown"},
                    {"type": "json_schema"},
                    {"type": "json_schema", "json_schema": {"name": "x"}},
                    {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "not_a_type"}}}):
            self.assert_rejected("response_format", fmt)

    def test_json_object_and_json_schema_forwarded(self):
        rf_obj = {"type": "json_object"}
        status, _, _ = self.post(['{"a":1}', EOS], response_format=rf_obj)
        self.assertEqual(status, 200)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(req["json_schema"], '{"type":"object"}')
        self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs.get("response_format"), rf_obj)

        schema = {"name": "result", "strict": True, "schema": {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }}
        rf_schema = {"type": "json_schema", "json_schema": schema}
        status, _, _ = self.post(['{"answer":42}', EOS], response_format=rf_schema)
        self.assertEqual(status, 200)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(json.loads(req["json_schema"]), schema["schema"])
        self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs.get("response_format"), rf_schema)

    def test_structured_output_with_thinking_split_whole_and_stream(self):
        schema = {"name": "result", "strict": True, "schema": {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }}
        rf = {"type": "json_schema", "json_schema": schema}
        pieces = (THINK, "check", END_THINK, "\n", '{"answer":42}', EOS)
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, payload = self.post(pieces, stream=stream, response_format=rf)
                self.assertEqual(status, 200)
                if stream:
                    chunks = [json.loads(line[6:]) for line in payload.splitlines()
                              if line.startswith(b"data: {")]
                    deltas = [c["choices"][0]["delta"] for c in chunks]
                    self.assertEqual("".join(d.get("reasoning", "") for d in deltas), "check")
                    self.assertEqual(json.loads("".join(d.get("content", "") for d in deltas)), {"answer": 42})
                    self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
                    self.assertEqual(chunks[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"], 1)
                else:
                    reply = json.loads(payload)
                    msg = reply["choices"][0]["message"]
                    self.assertEqual(msg["reasoning"], "check")
                    self.assertEqual(json.loads(msg["content"]), {"answer": 42})
                    self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
                    self.assertEqual(reply["usage"]["completion_tokens_details"]["reasoning_tokens"], 1)

    def test_tekken_tokenizer_forwards_response_format_to_mistral_common(self):
        import types

        captured: list[dict] = []

        class _StubMsg:
            def __init__(self, **kw):
                self.kw = kw

        class _StubChatReq:
            def __init__(self, **kw):
                captured.append(kw)
                self.kw = kw

        class _StubMod(types.ModuleType):
            pass

        mc = _StubMod("mistral_common")
        mc_proto = _StubMod("mistral_common.protocol")
        mc_inst = _StubMod("mistral_common.protocol.instruct")
        mc_chunk = _StubMod("mistral_common.protocol.instruct.chunk")
        mc_chunk.ThinkChunk = _StubMsg
        mc_msgs = _StubMod("mistral_common.protocol.instruct.messages")
        for cls_name in ("AssistantMessage", "ImageChunk", "SystemMessage", "TextChunk", "ToolMessage", "UserMessage"):
            setattr(mc_msgs, cls_name, _StubMsg)
        mc_req = _StubMod("mistral_common.protocol.instruct.request")
        mc_req.ChatCompletionRequest = _StubChatReq
        mc_tc = _StubMod("mistral_common.protocol.instruct.tool_calls")
        mc_tc.FunctionCall = _StubMsg
        mc_tc.ToolCall = _StubMsg

        stubs = {
            "mistral_common": mc,
            "mistral_common.protocol": mc_proto,
            "mistral_common.protocol.instruct": mc_inst,
            "mistral_common.protocol.instruct.chunk": mc_chunk,
            "mistral_common.protocol.instruct.messages": mc_msgs,
            "mistral_common.protocol.instruct.request": mc_req,
            "mistral_common.protocol.instruct.tool_calls": mc_tc,
        }

        tok = TekkenTokenizer.__new__(TekkenTokenizer)
        tok._mc_tok = Mock()
        tok._mc_tok.encode_chat_completion.return_value = types.SimpleNamespace(tokens=[1, 2, 3], images=[])
        msgs = [{"role": "user", "content": "hi"}]
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}

        with patch.dict(sys.modules, stubs):
            # json_schema: normalized fields forwarded alongside reasoning_effort (unknown fields & strict=None stripped)
            ids, _ = tok.encode_chat(
                msgs,
                reasoning_effort="high",
                response_format={
                    "type": "json_schema",
                    "extra_top": 1,
                    "json_schema": {"schema": schema, "strict": None, "description": "desc", "extra_nested": 2},
                },
            )
            self.assertEqual(ids, [1, 2, 3])
            self.assertEqual(captured[-1]["reasoning_effort"], "high")
            self.assertEqual(
                captured[-1]["response_format"],
                {"type": "json_schema", "json_schema": {"name": "response", "schema": schema, "description": "desc"}},
            )

            # json_object forwarded
            tok.encode_chat(msgs, reasoning_effort="low", response_format={"type": "json_object", "extra": 9})
            self.assertEqual(captured[-1]["reasoning_effort"], "low")
            self.assertEqual(captured[-1]["response_format"], {"type": "json_object"})

            # text / omitted does not pass response_format
            tok.encode_chat(msgs, reasoning_effort="high", response_format={"type": "text"})
            self.assertNotIn("response_format", captured[-1])
            self.assertEqual(captured[-1]["reasoning_effort"], "high")

            # Fallback: if mistral_common rejects response_format, retry keeps reasoning_effort
            def _reject_rf(req):
                if "response_format" in req.kw:
                    raise ValueError("unsupported schema")
                return types.SimpleNamespace(tokens=[9, 8], images=[])

            tok._mc_tok.encode_chat_completion.side_effect = _reject_rf
            ids, _ = tok.encode_chat(
                msgs,
                reasoning_effort="high",
                response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema, "strict": True}},
            )
            self.assertEqual(ids, [9, 8])
            self.assertNotIn("response_format", captured[-1])
            self.assertEqual(captured[-1]["reasoning_effort"], "high")

    def test_default_and_plain_text(self):
        for options in ({}, {"tool_choice": None, "response_format": None},
                        {"tool_choice": "auto", "tools": TOOLS, "response_format": {"type": "text"}}):
            with self.subTest(options=options):
                status, _, payload = self.post(**options)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "ok")
                self.assertNotIn("response_format", self.tokenizer.encode_chat.call_args.kwargs)

    def test_auto_still_streams_tool_calls(self):
        pieces = (START, "lookup", ARGS, '{"id":', "42}", EOS)
        status, content_type, payload = self.post(pieces, stream=True, tools=TOOLS, tool_choice="auto")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs["tools"], TOOLS)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(req["prompt_ids"], [42])
        self.assertEqual(req["stop_ids"], [EOS])
        self.assertNotIn("tool_header_ids", req)
        self.assertGreater(self.engine.stream_tokens.call_args.kwargs["keepalive_s"], 0)
        data = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data.pop(), b"[DONE]")
        choices = [json.loads(item)["choices"][0] for item in data]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        calls = [tc["function"] for c in choices for tc in c["delta"].get("tool_calls", [])]
        self.assertEqual(calls[0]["name"], "lookup")
        self.assertEqual(json.loads("".join(c["arguments"] for c in calls)), {"id": 42})

    def test_stream_final_chunk_matches_non_streaming_nemochonk_metrics(self):
        engine_stats = {
            "prefill_tok_s": 1234.5,
            "decode_tok_s": 67.8,
            "mtp_accept_pct": 75.0,
            "mtp_cycles": 4,
            "mtp_drafted": 12,
            "mtp_accepted": 9,
            "copy_draft_accepted": 2,
            "copy_draft_proposed": 3,
            "copy_len_prop": [3, 4, 5, 6],
            "copy_len_acc": [1, 2, 3, 4],
            "prefill_ms": 12.5,
            "decode_ms": 34.5,
        }
        tool_pieces = (START, *b"lookup", ARGS, '{"id":', "42}", EOS)
        cases = (
            ("text", ("ok", EOS), {}),
            ("auto tool", tool_pieces, {"tools": TOOLS, "tool_choice": "auto"}),
            ("forced tool", tool_pieces, {"tools": TOOLS, "tool_choice": NAMED}),
        )
        for name, pieces, options in cases:
            with self.subTest(name=name):
                status, _, stream_payload = self.post(
                    pieces, stream=True, engine_stats=engine_stats, **options)
                self.assertEqual(status, 200)
                events = [line[6:] for line in stream_payload.splitlines() if line.startswith(b"data: ")]
                self.assertEqual(events.pop(), b"[DONE]")
                streamed_last = json.loads(events[-1])

                status, _, json_payload = self.post(
                    pieces, stream=False, engine_stats=engine_stats, **options)
                self.assertEqual(status, 200)
                expected = json.loads(json_payload)["nemochonk_metrics"]
                self.assertEqual(expected["mtp_drafted"], 12)
                self.assertEqual(expected["mtp_accepted"], 9)
                self.assertEqual(streamed_last.get("nemochonk_metrics"), expected)

    def test_custom_served_model_name_cli_and_env(self):
        base = ["--socket", "/tmp/test.sock", "--model-dir", "/tmp/model"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_parse_args(base).model_name, "NemoChonk-Nano")
        with patch.dict(os.environ, {"MODEL_NAME": "custom-env-name"}, clear=True):
            self.assertEqual(_parse_args(base).model_name, "custom-env-name")
            self.assertEqual(_parse_args([*base, "--model-name", "cli-name"]).model_name, "cli-name")
            self.assertEqual(_parse_args([*base, "--served-model-name", "vllm-alias"]).model_name, "vllm-alias")

    def test_max_output_tokens_cli_and_validation(self):
        base = ["--socket", "/tmp/test.sock", "--model-dir", "/tmp/model"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_parse_args(base).max_output_tokens)
            os.environ["NC_MAX_OUTPUT_TOKENS"] = "8192"
            self.assertEqual(_parse_args(base).max_output_tokens, 8192)
            os.environ["NC_DEFAULT_MAX_TOKENS"] = "16384"
            self.assertEqual(_parse_args(base).max_output_tokens, 16384)
            self.assertEqual(_parse_args([*base, "--max-output-tokens", "256"]).max_output_tokens, 256)
            for bad in (True, 0, -1, 1.5, "oops", 2**31):
                status, _, payload = self.post(max_tokens=bad)
                self.assertEqual(status, 400, bad)
                self.assertEqual(json.loads(payload)["error"]["param"], "max_tokens")
            status, _, payload = self.post(messages=[])
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(payload)["error"]["param"], "messages")

    def test_extra_thinking_disable_aliases(self):
        for opts in (
            {"chat_template_kwargs": {"thinking": False}},
            {"chat_template_kwargs": {"thinking_mode": "disabled"}},
            {"chat_template_kwargs": {"thinking_mode": "off"}},
            {"enable_thinking": False},
            {"thinking": False},
            {"thinking": {"type": "disabled"}},
        ):
            with self.subTest(opts=opts):
                status, _, _ = self.post(("42", EOS), **opts)
                self.assertEqual(status, 200)
                self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs["reasoning_effort"], "low")
                req = self.engine.stream_tokens.call_args.args[0]
                self.assertEqual(req["prompt_ids"], [42, THINK, END_THINK])

    def test_stop_sequences_non_streaming_and_streaming(self):
        status, _, payload = self.post(("one, two, ", "three, four, fi", "ve, six"), stop=["five"])
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "one, two, three, four, ")

        status, _, payload = self.post(("one, two, ", "three, four, fi", "ve, six"), stream=True, stop="five")
        self.assertEqual(status, 200)
        data = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data.pop(), b"[DONE]")
        chunks = [json.loads(item) for item in data]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(text, "one, two, three, four, ")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_text_completions_length_vs_stop(self):
        def call_cmp(pieces, **opts):
            self.engine = Mock()
            self.engine.health.return_value = {"max_seq_len": 4096}
            self.tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
            self.tokenizer.bos_id = 1
            self.tokenizer.eos_id = EOS
            self.tokenizer.encode_text = Mock(return_value=[42])
            vocab = {i: p for i, p in enumerate(pieces, start=1000) if isinstance(p, str)}
            vocab[EOS] = "</s>"
            self.tokenizer.decode_ids = lambda ids, **kw: "".join(vocab[i] for i in ids)
            evs = [{"token": i if isinstance(p, str) else p} for i, p in enumerate(pieces, start=1000)]
            evs.append({"done": True, "prompt_tokens": 2, "generated_tokens": len(pieces)})
            self.engine.stream_tokens.return_value = evs
            body = json.dumps({"model": "test", "prompt": "hi", **opts}).encode()
            req = (
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
            )
            sock = Mock()
            sock.makefile.return_value = io.BytesIO(req + body)
            reply = io.BytesIO()
            sock.sendall.side_effect = reply.write
            handler = make_handler(self.engine, self.tokenizer, "test")
            with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": ""}), patch.object(handler, "log_message"):
                handler(sock, ("127.0.0.1", 1), None)
            sock.makefile.return_value = io.BytesIO(reply.getvalue())
            with HTTPResponse(sock) as resp:
                resp.begin()
                return resp.status, json.loads(resp.read())

        st, d = call_cmp(("a", "b"), max_tokens=2)
        self.assertEqual((st, d["choices"][0]["finish_reason"]), (200, "length"))
        st, d = call_cmp(("a", EOS), max_tokens=2)
        self.assertEqual((st, d["choices"][0]["finish_reason"]), (200, "stop"))

    def test_text_completions_engine_error_is_an_http_error(self):
        for tokens in ([], [100, 101]):  # refused at once, or ended in the middle of the answer
            for stream in (False, True):
                with self.subTest(tokens=tokens, stream=stream):
                    engine, tokenizer = Mock(), Mock()
                    engine.health.return_value = {"max_seq_len": 4096}
                    engine.stream_tokens.return_value = [{"token": t} for t in tokens] + [{"error": "no free KV pages"}]
                    tokenizer.bos_id, tokenizer.eos_id = 1, EOS
                    tokenizer.encode_text.return_value = [42]
                    tokenizer.decode_ids.return_value = "partial"
                    body = json.dumps({"model": "test", "prompt": "hi", "stream": stream}).encode()
                    sock = Mock()
                    sock.makefile.return_value = io.BytesIO(
                        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                        b"Content-Length: %d\r\n\r\n" % len(body) + body)
                    reply = io.BytesIO()
                    sock.sendall.side_effect = reply.write
                    handler = make_handler(engine, tokenizer, "test")
                    with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": ""}), \
                            patch.object(handler, "log_message"):
                        handler(sock, ("127.0.0.1", 1), None)
                    sock.makefile.return_value = io.BytesIO(reply.getvalue())
                    with HTTPResponse(sock) as response:
                        response.begin()
                        if stream and tokens:
                            self.assertEqual(response.status, 200)
                            self.assertIn(b"no free KV pages", response.read())
                        else:
                            self.assertEqual(response.status, 500)
                            self.assertEqual(json.loads(response.read())["error"],
                                             {"message": "no free KV pages", "type": "server_error"})


def data_url(fmt):
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(out, fmt)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


EPS = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 8 8\nshowpage\n%%EOF\n"
EPS_URL = "data:image/png;base64," + base64.b64encode(EPS).decode()


class ImageFormatTest(unittest.TestCase):
    def test_png_jpeg_webp_and_gif_are_opened(self):
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            with self.subTest(fmt=fmt):
                self.assertEqual(load_pil_image(data_url(fmt)).size, (8, 8))

    def test_another_format_is_a_400_and_never_reaches_ghostscript(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            for url in (EPS_URL, data_url("BMP")):
                with self.subTest(path=path, url=url[:40]), \
                        patch.object(EpsImagePlugin, "Ghostscript") as ghostscript:
                    engine, tokenizer = Mock(), Mock()
                    tokenizer.forced_tool.return_value = None
                    tokenizer.encode_chat.side_effect = lambda *args, **kwargs: load_pil_image(url)
                    body = json.dumps({"model": "test", "max_tokens": 4,
                                       "messages": [{"role": "user", "content": "Hello"}]}).encode()
                    sock = Mock()
                    sock.makefile.return_value = io.BytesIO(
                        b"POST %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: %d\r\n\r\n"
                        % (path.encode(), len(body)) + body)
                    reply = io.BytesIO()
                    sock.sendall.side_effect = reply.write
                    handler = make_handler(engine, tokenizer, "test")
                    with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": ""}), \
                            patch.object(handler, "log_message"), contextlib.redirect_stderr(io.StringIO()):
                        handler(sock, ("127.0.0.1", 1), None)
                    sock.makefile.return_value = io.BytesIO(reply.getvalue())
                    with HTTPResponse(sock) as response:
                        response.begin()
                        self.assertEqual(response.status, 400)
                        self.assertEqual(json.loads(response.read())["error"]["type"], "invalid_request_error")
                    ghostscript.assert_not_called()
                    engine.stream_tokens.assert_not_called()


if __name__ == "__main__":
    unittest.main()
