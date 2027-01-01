import json
import os
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bridge import protocol
from bridge.common import ModelInfo, discover_models
from bridge.opencode_config import register_opencode
from bridge.server import BridgeServer, BridgeState

TO = "<" "think" ">"
TC = "<" "/" "think" ">"


class FakeEngine:
    def __init__(self, reply="OK", chunks=None, loaded=True):
        self.reply = reply
        self.chunks = chunks
        self._loaded = loaded
        self.calls = []
        self.last_messages = None
        self.last_system = None

    def is_loaded(self):
        return self._loaded

    def load(self, path, ctx):
        self._loaded = True
        return True, ""

    def unload(self):
        self._loaded = False

    def generate(self, system_prompt, messages, max_tokens=2048, temperature=0.6,
                 enable_thinking=False, on_bytes=None, cancel_event=None):
        self.last_system = system_prompt
        self.last_messages = messages
        self.calls.append(dict(max_tokens=max_tokens, temperature=temperature,
                               enable_thinking=enable_thinking))
        parts = self.chunks if self.chunks is not None else [self.reply]
        for p in parts:
            if on_bytes is not None:
                on_bytes(p.encode("utf-8"))
        return True, "", "".join(parts)

    def stats(self):
        return {"prompt_tokens": 42, "decode_tokens": 7}


class TestProtocol(unittest.TestCase):
    def test_parse_json_tool_call(self):
        tools = [{"type": "function", "function": {"name": "terminal", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}}}]
        text = 'Sure.\n<tool_call>\n{"name": "terminal", "arguments": {"command": "echo {hi}", "timeout": "5"}}\n</tool_call>\nDone.'
        clean, calls = protocol.parse_tool_calls(text, tools)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].id.startswith("call_"))
        self.assertEqual(calls[0].name, "terminal")
        self.assertEqual(calls[0].arguments["command"], "echo {hi}")
        self.assertEqual(calls[0].arguments["timeout"], 5)
        self.assertNotIn("<tool_call>", clean)
        self.assertIn("Sure.", clean)
        self.assertIn("Done.", clean)

    def test_parse_xml_tool_call_code_values(self):
        tools = [{"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]
        text = ("<tool_call>\n<function=write_file>\n"
                "<parameter=path>C:/x.py</parameter>\n"
                "<parameter=content>def f():\n    return {\"a\": [1, 2]}\n</parameter>\n"
                "</function>\n</tool_call>")
        clean, calls = protocol.parse_tool_calls(text, tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_file")
        self.assertEqual(calls[0].arguments["path"], "C:/x.py")
        self.assertIn('{"a": [1, 2]}', calls[0].arguments["content"])
        self.assertEqual(clean, "")

    def test_parse_multiple_and_unclosed_and_fenced(self):
        text = ('A\n<tool_call>{"name":"a","arguments":{}}</tool_call>\n'
                '<tool_call>{"name":"b","arguments":{}}</tool_call>\nB')
        clean, calls = protocol.parse_tool_calls(text)
        self.assertEqual([c.name for c in calls], ["a", "b"])
        self.assertIn("A", clean)
        self.assertNotIn("<tool_call>", clean)

        closed_clean, calls2 = protocol.parse_tool_calls(
            'pre\n<tool_call>\n{"name": "c", "arguments": {"x": 1}}\n')
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0].name, "c")
        self.assertEqual(calls2[0].arguments["x"], 1)
        self.assertEqual(closed_clean, "pre")

        _, calls3 = protocol.parse_tool_calls('```tool_call\n{"name": "d", "arguments": {}}\n```')
        self.assertEqual([c.name for c in calls3], ["d"])

    def test_coerce_types_and_string_preservation(self):
        tools = [{"type": "function", "function": {"name": "t", "parameters": {
            "properties": {"n": {"type": "integer"}, "b": {"type": "boolean"},
                           "arr": {"type": "array"}, "s": {"type": "string"}}}}}]
        _, calls = protocol.parse_tool_calls(
            '<tool_call><function=t><parameter=n>12</parameter><parameter=b>true</parameter>'
            '<parameter=arr>[1, 2]</parameter><parameter=s>{"json": 1}</parameter></function></tool_call>',
            tools)
        args = calls[0].arguments
        self.assertEqual(args["n"], 12)
        self.assertIs(args["b"], True)
        self.assertEqual(args["arr"], [1, 2])
        self.assertEqual(args["s"], '{"json": 1}')

    def test_flatten_system_and_messages(self):
        msgs = [
            {"role": "system", "content": "SYS1"},
            {"role": "developer", "content": [{"type": "text", "text": "SYS2"}]},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": "calling", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "file.txt"},
            {"role": "user", "content": "next"},
        ]
        sys_txt, out = protocol.flatten_system_and_convert(msgs)
        self.assertEqual(sys_txt, "SYS1\n\nSYS2")
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "tool", "user"])
        self.assertIn("<tool_call>", out[1]["content"])
        self.assertIn("<function=terminal>", out[1]["content"])
        self.assertIn("<parameter=command>", out[1]["content"])
        self.assertEqual(out[2]["content"], "file.txt")
        self.assertEqual(out[3]["content"], "next")

    def test_build_system_prompt(self):
        tools = [{"type": "function", "function": {
            "name": "web_search", "description": "Search the web.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        p = protocol.build_system_prompt("BASE PROMPT", "", tools)
        self.assertIn("BASE PROMPT", p)
        self.assertIn("# Tools", p)
        self.assertIn("<tools>", p)
        self.assertIn("<tool_call>", p)
        self.assertIn('"name":"web_search"', p)
        self.assertIn("Search the web.", p)
        self.assertLess(p.index("# Tools"), p.index("BASE PROMPT"))
        p2 = protocol.build_system_prompt("BASE", "", tools, inject_base=False)
        self.assertNotIn("BASE", p2)

    def test_stream_filter_think_and_tool_holdback(self):
        emitted = []
        reasoned = []
        sf = protocol.StreamFilter(emitted.append, emit_reasoning=reasoned.append)
        chunks = [TO[:2], "hink> about it ", TC + "plain text\n<tool",
                  "_call>\n{\"name\": \"x\", \"arguments\": {}}", "</tool_call>"]
        for chunk in chunks:
            sf.feed(chunk)
        sf.flush()
        self.assertEqual("".join(emitted), "plain text\n")
        self.assertEqual("".join(reasoned), " about it ")
        self.assertTrue(sf.tool_mode)

    def test_stream_filter_plain_streaming(self):
        emitted = []
        sf = protocol.StreamFilter(emitted.append)
        for chunk in ["Hello ", "world, ", "this is a test."]:
            sf.feed(chunk)
        sf.flush()
        self.assertEqual("".join(emitted), "Hello world, this is a test.")

    def test_strip_and_extract_think(self):
        self.assertEqual(protocol.strip_think("deep " + TO + "reasoning" + TC + "answer"), "deep answer")
        self.assertEqual(protocol.strip_think(TC + "answer"), "answer")
        self.assertEqual(protocol.strip_think("no think"), "no think")
        self.assertEqual(protocol.strip_think("only " + TO + " cut"), "only ")
        r, a = protocol.extract_think(TO + "step 1\nstep 2" + TC + "final")
        self.assertEqual(r, "step 1\nstep 2")
        self.assertEqual(a, "final")
        r2, a2 = protocol.extract_think(TO + "unclosed")
        self.assertEqual(r2, "unclosed")
        self.assertEqual(a2, "")


class TestDiscovery(unittest.TestCase):
    def test_discover_models(self):
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "models"
            d = md / "qwen4-heretic-v3"
            d.mkdir(parents=True)
            (d / "Qwen4-Heretic-UD-00001-of-00002.gguf").write_bytes(b"x" * 10)
            (d / "Qwen4-Heretic-UD-00002-of-00002.gguf").write_bytes(b"y" * 20)
            (d / "qwen4-experts-wpack.bmgexl3").write_bytes(b"w")
            (d / "sagittarius-a.gguf").write_bytes(b"d")
            (md / "Llama-3.2-1B-Instruct-Q4_0.gguf").write_bytes(b"z" * 40)
            arch = md / "archive" / "old"
            arch.mkdir(parents=True)
            (arch / "Old-00001-of-00001.gguf").write_bytes(b"o")
            models = discover_models(Path(md))
            ids = [m.id for m in models]
            self.assertIn("qwen4-heretic-v3", ids)
            self.assertIn("llama-3-2-1b-instruct-q4-0", ids)
            self.assertFalse(any("old" in i or "sagittarius" in i for i in ids))
            qwen = next(m for m in models if m.id == "qwen4-heretic-v3")
            self.assertTrue(qwen.has_wpack)
            self.assertEqual(qwen.size_bytes, 30)
            self.assertEqual(qwen.path.name, "Qwen4-Heretic-UD-00001-of-00002.gguf")

    def test_register_opencode_merges_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "opencode.json"
            cfg.write_text(json.dumps({
                "$schema": "https://opencode.ai/config.json",
                "providers": {"other": {"name": "Other"}},
                "model": "other/model-x",
                "plugins": ["existing-plugin"],
            }), encoding="utf-8")
            plugin_dir = Path(td) / "plugin"
            plugin_dir.mkdir()
            cli = Path(td) / "opencode_battlemage.py"
            reps = Path(td) / "replies"
            reps.mkdir()
            res = register_opencode(
                "qwen4-heretic-v3", port=8123, ctx=24576, config_path=cfg,
                plugin_dir=plugin_dir, cli_path=cli, python_exe="C:/Python/python.exe",
            )
            self.assertTrue(res["ok"])
            data = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "other/model-x")
            self.assertEqual(data["providers"]["other"], {"name": "Other"})
            bm = data["providers"]["battlemage"]
            self.assertEqual(bm["package"], "@opencode/ai/providers/openai-compatible")
            self.assertEqual(bm["settings"]["baseURL"], "http://127.0.0.1:8123/v1")
            self.assertEqual(bm["settings"]["apiKey"], "sk-local")
            m = bm["models"]["qwen4-heretic-v3"]
            self.assertEqual(m["capabilities"]["tools"], True)
            self.assertEqual(m["capabilities"]["reasoning"]["supported"], True)
            self.assertEqual(m["compatibility"]["reasoningField"], "reasoning_content")
            self.assertEqual(m["limit"]["context"], 24576)
            self.assertIn("existing-plugin", data["plugins"])
            entry = next(p for p in data["plugins"] if isinstance(p, dict))
            self.assertEqual(entry["options"]["port"], 8123)
            self.assertEqual(entry["options"]["model"], "qwen4-heretic-v3")
            self.assertEqual(entry["options"]["python"], "C:/Python/python.exe")
            self.assertTrue((Path(td) / "opencode.json.bak-battlemage").is_file())
            # Re-register updates in place instead of duplicating the plugin entry.
            register_opencode(
                "qwen4-heretic-v3", port=8222, ctx=32768, config_path=cfg,
                plugin_dir=plugin_dir, cli_path=cli, python_exe="C:/Python/python.exe",
            )
            data2 = json.loads(cfg.read_text(encoding="utf-8"))
            dict_entries = [p for p in data2["plugins"] if isinstance(p, dict)]
            self.assertEqual(len(dict_entries), 1)
            self.assertEqual(dict_entries[0]["options"]["port"], 8222)
            self.assertEqual(
                data2["providers"]["battlemage"]["settings"]["baseURL"], "http://127.0.0.1:8222/v1"
            )


class TestBridgeServer(unittest.TestCase):
    def _start(self, engine, **kw):
        state = BridgeState(engine=engine, model_id="test-model", model_name="Test Model",
                            base_prompt="BASE PROMPT", inject_base=True,
                            models=[ModelInfo(id="test-model", name="Test Model",
                                              path=Path("x.gguf"), size_bytes=1, has_wpack=False,
                                              directory=Path("."))], **kw)
        srv = BridgeServer(state, host="127.0.0.1", port=0).start()
        self.addCleanup(srv.stop)
        return state, srv

    def _post(self, srv, payload, path="/v1/chat/completions"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()

    def test_nonstream_tool_call_roundtrip(self):
        reply = 'I will list it.\n<tool_call>\n{"name": "list_files", "arguments": {"dir": "F:/x", "depth": "2"}}\n</tool_call>'
        eng = FakeEngine(reply=reply)
        state, srv = self._start(eng)
        tools = [{"type": "function", "function": {"name": "list_files", "parameters": {
            "type": "object", "properties": {"dir": {"type": "string"}, "depth": {"type": "integer"}}}}}]
        payload = {
            "model": "test-model", "stream": False, "tools": tools,
            "messages": [{"role": "system", "content": "HARNESS SYSTEM"},
                         {"role": "user", "content": "list F:/x"}],
        }
        data = json.loads(self._post(srv, payload))
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "list_files")
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["depth"], 2)
        self.assertIn("BASE PROMPT", eng.last_system)
        self.assertIn("HARNESS SYSTEM", eng.last_system)
        self.assertIn('"name":"list_files"', eng.last_system)
        self.assertNotIn("<tool_call>", msg["content"])
        self.assertEqual(data["usage"]["prompt_tokens"], 42)

    def test_stream_content_and_tool_calls(self):
        eng = FakeEngine(chunks=["Hello ", "there ", "friend."])
        state, srv = self._start(eng)
        payload = {"model": "test-model", "stream": True,
                   "messages": [{"role": "user", "content": "hi"}]}
        raw = self._post(srv, payload).decode("utf-8")
        events = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        content = ""
        finish = None
        for ev in events[:-1]:
            chunk = json.loads(ev)
            d = chunk["choices"][0]["delta"]
            content += d.get("content", "")
            if chunk["choices"][0].get("finish_reason"):
                finish = chunk["choices"][0]["finish_reason"]
        self.assertEqual(content, "Hello there friend.")
        self.assertEqual(finish, "stop")

        eng2 = FakeEngine(chunks=["Need a tool.\n<tool_call>\n{\"name\": \"web_search\", ",
                                  "\"arguments\": {\"q\": \"battlemage\"}}\n</tool_call>"])
        state2, srv2 = self._start(eng2)
        tools = [{"type": "function", "function": {"name": "web_search", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}}}}]
        raw2 = self._post(srv2, {"model": "test-model", "stream": True, "tools": tools,
                                 "messages": [{"role": "user", "content": "search"}]}).decode("utf-8")
        evs2 = [json.loads(l[6:]) for l in raw2.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        content2 = ""
        tcalls = []
        finish2 = None
        for ch in evs2:
            d = ch["choices"][0].get("delta", {})
            content2 += d.get("content", "")
            if d.get("tool_calls"):
                tcalls += d["tool_calls"]
            if ch["choices"][0].get("finish_reason"):
                finish2 = ch["choices"][0]["finish_reason"]
        self.assertEqual(content2, "Need a tool.\n")
        self.assertEqual(finish2, "tool_calls")
        self.assertEqual(tcalls[0]["function"]["name"], "web_search")
        self.assertEqual(json.loads(tcalls[0]["function"]["arguments"])["q"], "battlemage")

    def test_admin_load_and_cors(self):
        eng = FakeEngine()
        state, srv = self._start(eng)
        req = urllib.request.Request(f"http://127.0.0.1:{srv.port}/admin/load", method="OPTIONS")
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 204)
            self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "*")
        data = json.loads(self._post(srv, {"model": "test-model"}, path="/admin/load"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["model"], "test-model")
        self.assertEqual(state.status, "ready")

    def test_models_and_health(self):
        eng = FakeEngine()
        state, srv = self._start(eng)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/v1/models", timeout=10) as r:
            data = json.loads(r.read())
        self.assertEqual(data["data"][0]["id"], "test-model")
        self.assertEqual(data["data"][0]["context_length"], 64000)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/health", timeout=10) as r:
            h = json.loads(r.read())
        self.assertTrue(h["ok"])
        self.assertTrue(h["loaded"])
        self.assertTrue(h["base_prompt"])
        self.assertTrue(h["status"] == "idle")

    def test_reasoning_content_stream_nonstream_and_effort(self):
        eng = FakeEngine(chunks=[TO + "plan step", TC + "final code"])
        state, srv = self._start(eng)
        self.assertTrue(state.thinking)
        # Non-stream returns reasoning_content + clean content
        ns_resp = json.loads(self._post(srv, {
            "model": "test-model", "stream": False,
            "messages": [{"role": "user", "content": "code it"}],
        }))
        msg = ns_resp["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "plan step")
        self.assertEqual(msg["content"], "final code")
        self.assertTrue(eng.calls[-1]["enable_thinking"])
        # Stream emits reasoning_content deltas separately from content deltas
        raw = self._post(srv, {
            "model": "test-model", "stream": True,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": "quick"}],
        }).decode("utf-8")
        self.assertFalse(eng.calls[-1]["enable_thinking"])
        evs = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        rc = "".join(ch["choices"][0].get("delta", {}).get("reasoning_content", "") for ch in evs)
        cc = "".join(ch["choices"][0].get("delta", {}).get("content", "") for ch in evs)
        self.assertEqual(rc, "plan step")
        self.assertEqual(cc, "final code")
        # Per-request reasoning_effort="high" overrides thinking=False default
        state.thinking = False
        self._post(srv, {
            "model": "test-model", "stream": False,
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "think"}],
        })
        self.assertTrue(eng.calls[-1]["enable_thinking"])

    def test_prompt_endpoint(self):
        eng = FakeEngine()
        state, srv = self._start(eng)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/admin/prompt", timeout=10) as r:
            p = json.loads(r.read())
        self.assertEqual(p["text"], "BASE PROMPT")
        self.assertTrue(p["inject"])
        r2 = json.loads(self._post(srv, {"inject": False}, path="/admin/prompt"))
        self.assertFalse(r2["inject"])
        self.assertFalse(state.inject_base)
        r3 = json.loads(self._post(srv, {"inject": True}, path="/admin/prompt"))
        self.assertTrue(r3["inject"])
        self.assertTrue(state.inject_base)


if __name__ == "__main__":
    unittest.main()
