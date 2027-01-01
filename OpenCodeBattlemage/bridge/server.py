"""Loopback OpenAI-compatible HTTP server for the OpenCode <-> Battlemage bridge."""
from __future__ import annotations

import codecs
import collections
import json
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import protocol
from .common import (
    DEFAULT_CTX,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PORT,
    DEFAULT_TEMPERATURE,
    ModelInfo,
)
from .engine import BattlemageEngine


class BridgeState:
    def __init__(
        self,
        engine: BattlemageEngine | None = None,
        *,
        models: list[ModelInfo] | None = None,
        model_id: str = "battlemage",
        model_name: str = "",
        base_prompt: str = "",
        base_prompt_path: Path | None = None,
        inject_base: bool = True,
        thinking: bool = True,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        ctx: int = DEFAULT_CTX,
        port: int = DEFAULT_PORT,
        host: str = "127.0.0.1",
    ):
        self.engine = engine if engine is not None else BattlemageEngine()
        self.models: list[ModelInfo] = list(models or [])
        self.model_id = model_id
        self.model_name = model_name
        self.base_prompt = base_prompt
        self.base_prompt_path = Path(base_prompt_path) if base_prompt_path is not None else None
        self.inject_base = inject_base
        self.thinking = thinking
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ctx = ctx
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}/v1"
        self.status = "idle"
        self.loaded_model: ModelInfo | None = None
        self.load_ms = 0
        self.last_error = ""
        self.shutdown_event = threading.Event()
        self._log_lock = threading.Lock()
        self.logs: collections.deque[str] = collections.deque(maxlen=500)
        self.stats = {
            "requests": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "last_request": 0.0,
            "last_tokens_per_s": 0.0,
        }

    def log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._log_lock:
            self.logs.append(line)
        try:
            print(line, flush=True)
        except Exception:
            pass

    def get_logs(self) -> list[str]:
        with self._log_lock:
            return list(self.logs)

    def get_base_prompt(self) -> str:
        if self.base_prompt_path is not None:
            try:
                return self.base_prompt_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        return self.base_prompt

    def set_base_prompt(self, text: str) -> None:
        self.base_prompt = text
        if self.base_prompt_path is None:
            self.base_prompt_path = Path(__file__).resolve().parents[1] / "base_prompt.md"
        try:
            self.base_prompt_path.write_text(text.rstrip() + "\n", encoding="utf-8")
        except OSError as exc:
            self.log(f"could not save base prompt: {exc}")

    def load_model(self, model_id: str | None) -> dict:
        """Load (or switch to) one of the discovered models. Blocking."""
        want = (model_id or self.model_id or "").strip()
        m = None
        for cand in self.models:
            if want in (cand.id, cand.name, str(cand.path)):
                m = cand
                break
        if m is None:
            return {"ok": False, "error": f"unknown model '{want}'", "loaded": bool(self.engine.is_loaded())}
        self.status = "loading"
        self.last_error = ""
        t0 = time.time()
        ok, err = self.engine.load(m.path, self.ctx)
        if ok:
            self.loaded_model = m
            self.model_id = m.id
            self.model_name = m.name
            self.load_ms = int((time.time() - t0) * 1000)
            self.status = "ready"
            self.log(f"loaded {m.name} ({m.id}) ctx={self.ctx} in {self.load_ms} ms")
            return {"ok": True, "loaded": True, "model": m.id, "name": m.name,
                    "load_ms": self.load_ms, "ctx": self.ctx}
        self.last_error = err or "model load failed"
        self.status = "ready" if self.engine.is_loaded() else "error"
        self.log(f"model load failed ({m.id}): {self.last_error}")
        return {"ok": False, "error": self.last_error, "model": m.id}

    def status_dict(self) -> dict:
        return {
            "ok": True,
            "status": self.status,
            "loaded": bool(self.engine.is_loaded()) if self.engine else False,
            "model": self.model_id,
            "model_name": self.model_name,
            "load_ms": self.load_ms,
            "error": self.last_error,
            "ctx": self.ctx,
            "port": self.port,
            "base_url": self.base_url,
            "thinking": self.thinking,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "base_prompt": bool(self.inject_base),
            "base_prompt_path": str(self.base_prompt_path) if self.base_prompt_path else "",
            "requests": self.stats["requests"],
            "errors": self.stats["errors"],
            "last_request": self.stats["last_request"],
        }


class BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 64


class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OpenCodeBattlemage-Bridge/1.0"
    server: BridgeHTTPServer

    @property
    def st(self) -> BridgeState:
        return self.server.state  # type: ignore[attr-defined]

    # ---- io helpers -------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # silence stderr access log
        pass

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            parts: list[bytes] = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    size = int(line.split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    while True:
                        trailer = self.rfile.readline()
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                parts.append(self.rfile.read(size))
                self.rfile.read(2)
            return b"".join(parts)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        return self.rfile.read(n) if n > 0 else b""

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        self.close_connection = True

    def _err(self, message: str, etype: str = "invalid_request_error") -> dict:
        return {"error": {"message": message, "type": etype}}

    def _cors_headers(self) -> None:
        # Loopback-only server; keep CORS open for local UIs/tools.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self) -> None:  # noqa: N802
        try:
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            pass
        self.close_connection = True

    # ---- routes -----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        st = self.st
        if path == "/health":
            return self._send_json(200, st.status_dict())
        if path == "/v1/models":
            data = []
            for m in st.models:
                data.append({
                    "id": m.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "battlemage",
                    "name": m.name,
                    "context_length": st.ctx,
                    "tier": m.tier,
                    "size_bytes": m.size_bytes,
                    "path": str(m.path),
                })
            if not data and st.model_id:
                data.append({"id": st.model_id, "object": "model", "created": 0,
                             "owned_by": "battlemage", "name": st.model_name or st.model_id,
                             "context_length": st.ctx, "tier": "", "size_bytes": 0, "path": ""})
            return self._send_json(200, {"object": "list", "data": data})
        if path == "/v1/logs":
            return self._send_json(200, {"logs": st.get_logs()})
        if path == "/admin/prompt":
            return self._send_json(200, {
                "ok": True,
                "text": st.get_base_prompt(),
                "path": str(st.base_prompt_path) if st.base_prompt_path else "",
                "inject": bool(st.inject_base),
            })
        if path == "/api/tags":
            return self._send_json(200, {"models": [
                {"name": m.id, "model": m.id, "size": m.size_bytes,
                 "details": {"family": "qwen4" if "qwen4" in m.id else "gguf", "quantization_level": m.tier}}
                for m in (st.models or ([st.loaded_model] if st.loaded_model else []))
            ]})
        return self._send_json(404, self._err("not found", "not_found"))

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/v1/chat/completions":
                return self._handle_chat()
            if path == "/api/show":
                return self._send_json(200, {"details": {"family": "qwen4", "families": ["qwen4"]}})
            if path == "/admin/load":
                raw = self._read_body()
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception as exc:
                    return self._send_json(400, self._err(f"invalid JSON body: {exc}"))
                model_id = str((req or {}).get("model") or "")
                res = self.st.load_model(model_id)
                return self._send_json(200 if res.get("ok") else 400, res)
            if path == "/admin/unload":
                self.st.engine.unload()
                self.st.loaded_model = None
                self.st.status = "idle"
                self.st.log("model unloaded via /admin/unload")
                return self._send_json(200, {"ok": True, "loaded": False})
            if path == "/admin/prompt":
                raw = self._read_body()
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception as exc:
                    return self._send_json(400, self._err(f"invalid JSON body: {exc}"))
                if not isinstance(req, dict):
                    return self._send_json(400, self._err("body must be a JSON object"))
                if isinstance(req.get("text"), str):
                    self.st.set_base_prompt(req["text"])
                if "inject" in req:
                    self.st.inject_base = bool(req["inject"])
                self.st.log(f"base prompt updated (inject={self.st.inject_base})")
                return self._send_json(200, {
                    "ok": True,
                    "text": self.st.get_base_prompt(),
                    "path": str(self.st.base_prompt_path) if self.st.base_prompt_path else "",
                    "inject": bool(self.st.inject_base),
                })
            if path == "/admin/shutdown":
                self.st.log("shutdown requested via /admin/shutdown")
                self._send_json(200, {"ok": True, "shutdown": True})
                self.st.shutdown_event.set()
                threading.Thread(target=self.server.shutdown, daemon=True, name="bridge-shutdown").start()
                return
            return self._send_json(404, self._err("not found", "not_found"))
        except Exception as exc:  # pragma: no cover - defensive
            tb = traceback.format_exc()
            try:
                print(tb, flush=True)
            except Exception:
                pass
            self.st.log(f"handler error: {exc}\n{tb}")
            self.st.stats["errors"] += 1
            try:
                return self._send_json(500, self._err(f"internal error: {exc}", "server_error"))
            except Exception:
                pass

    # ---- chat completions -------------------------------------------------
    def _handle_chat(self) -> None:
        st = self.st
        raw = self._read_body()
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return self._send_json(400, self._err(f"invalid JSON body: {exc}"))
        if not isinstance(req, dict):
            return self._send_json(400, self._err("body must be a JSON object"))

        messages = req.get("messages") or []
        tools = req.get("tools") or []
        stream = bool(req.get("stream"))
        model_id = str(req.get("model") or st.model_id or "battlemage")
        try:
            temperature = float(req.get("temperature", st.temperature))
        except (TypeError, ValueError):
            temperature = st.temperature
        raw_max = req.get("max_tokens") or req.get("max_completion_tokens") or st.max_tokens
        try:
            max_tokens = max(16, min(16384, int(raw_max)))
        except (TypeError, ValueError):
            max_tokens = st.max_tokens

        enable_thinking = self._resolve_thinking(req, st.thinking)

        if not st.engine.is_loaded():
            return self._send_json(503, self._err(
                "Battlemage model is not loaded. Click the Load Battlemage button in OpenCode, or run: "
                "python opencode_battlemage.py serve --model <id>", "service_unavailable"))

        sys_req, converted = protocol.flatten_system_and_convert(messages)
        if not converted:
            return self._send_json(400, self._err("messages must include at least one non-system message"))

        hosted = protocol.build_system_prompt(
            st.get_base_prompt(),
            "",
            tools,
            inject_base=st.inject_base,
            inject_skills=False,
        )
        if hosted and sys_req:
            system_prompt = hosted + "\n\n" + sys_req
        else:
            system_prompt = hosted or sys_req

        st.stats["requests"] += 1
        st.stats["last_request"] = time.time()
        t0 = time.time()
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if not stream:
            ok, errmsg, raw_text = st.engine.generate(
                system_prompt, converted, max_tokens=max_tokens, temperature=temperature,
                enable_thinking=enable_thinking,
            )
            if not ok:
                st.stats["errors"] += 1
                st.log(f"chat error (non-stream): {errmsg}")
                return self._send_json(500, self._err(errmsg or "generation failed", "server_error"))
            return self._finish_nonstream(model_id, cid, created, tools, raw_text, t0, st)

        # --- streaming ---
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        self.close_connection = True
        client_gone = threading.Event()
        cancel_evt = threading.Event()

        def sse(payload: str) -> None:
            if client_gone.is_set():
                return
            try:
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                client_gone.set()
                cancel_evt.set()

        sse(protocol.make_chunk(model_id, cid, created, {"role": "assistant"}))

        sf = protocol.StreamFilter(
            lambda text: sse(protocol.make_chunk(model_id, cid, created, {"content": text})),
            emit_reasoning=lambda r: sse(protocol.make_chunk(model_id, cid, created, {"reasoning_content": r})),
        )
        dec = codecs.getincrementaldecoder("utf-8")("replace")

        def on_bytes(data: bytes) -> None:
            txt = dec.decode(data)
            if txt:
                sf.feed(txt)

        ok, errmsg, raw_text = st.engine.generate(
            system_prompt, converted, max_tokens=max_tokens, temperature=temperature,
            enable_thinking=enable_thinking, on_bytes=on_bytes, cancel_event=cancel_evt,
        )
        tail = dec.decode(b"", final=True)
        if tail:
            sf.feed(tail)
        sf.flush()

        if not ok and not errmsg.startswith("cancelled"):
            st.stats["errors"] += 1
            st.log(f"chat error (stream): {errmsg}")
            if not sf.emitted_any and not client_gone.is_set():
                sse(protocol.make_chunk(model_id, cid, created, {"content": f"[Battlemage error: {errmsg}]"}))

        clean_full = protocol.strip_think(raw_text)
        _, calls = protocol.parse_tool_calls(clean_full, tools)
        if calls and not client_gone.is_set():
            sse(protocol.make_chunk(model_id, cid, created, protocol.tool_calls_delta(calls)))
        finish = "tool_calls" if calls else "stop"
        usage = self._usage(st, raw_text)
        sse(protocol.make_chunk(model_id, cid, created, {}, finish=finish, usage=usage))
        sse("data: [DONE]\n\n")

        elapsed = max(1e-6, time.time() - t0)
        st.stats["prompt_tokens"] += usage["prompt_tokens"]
        st.stats["completion_tokens"] += usage["completion_tokens"]
        st.stats["last_tokens_per_s"] = usage["completion_tokens"] / elapsed
        st.log(
            f"chat stream model={model_id} msgs={len(converted)} tools={len(tools)} -> {finish} "
            f"({usage['prompt_tokens']}p/{usage['completion_tokens']}c, {elapsed:.1f}s)"
        )

    def _usage(self, st: BridgeState, raw_text: str) -> dict:
        stats = st.engine.stats() if st.engine else {}
        pt = int(stats.get("prompt_tokens") or 0)
        ct = int(stats.get("decode_tokens") or 0)
        if ct <= 0:
            ct = max(1, (len(raw_text) + 3) // 4)
        return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}

    @staticmethod
    def _resolve_thinking(req: dict, default: bool) -> bool:
        val = bool(default)
        eff = req.get("reasoning_effort")
        if isinstance(eff, str):
            low = eff.strip().lower()
            if low in ("off", "none"):
                val = False
            elif low in ("low", "medium", "high", "xhigh"):
                val = True
        th = req.get("thinking")
        if isinstance(th, bool):
            val = th
        elif isinstance(th, dict):
            typ = str(th.get("type") or "").strip().lower()
            if typ in ("disabled", "off"):
                val = False
            elif typ in ("enabled", "on"):
                val = True
        et = req.get("enable_thinking")
        if isinstance(et, bool):
            val = et
        return val

    def _finish_nonstream(self, model_id: str, cid: str, created: int, tools: list[dict],
                          raw_text: str, t0: float, st: BridgeState) -> None:
        reasoning, clean = protocol.extract_think(raw_text)
        clean_text, calls = protocol.parse_tool_calls(clean, tools)
        usage = self._usage(st, raw_text)
        resp = {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": protocol.final_choice_message(clean_text, calls, reasoning=reasoning),
                "finish_reason": "tool_calls" if calls else "stop",
            }],
            "usage": usage,
        }
        elapsed = max(1e-6, time.time() - t0)
        st.stats["prompt_tokens"] += usage["prompt_tokens"]
        st.stats["completion_tokens"] += usage["completion_tokens"]
        st.log(f"chat model={model_id} -> {'tool_calls' if calls else 'stop'} "
               f"({usage['prompt_tokens']}p/{usage['completion_tokens']}c, {elapsed:.1f}s)")
        self._send_json(200, resp)


class BridgeServer:
    def __init__(self, state: BridgeState, host: str = "127.0.0.1", port: int = DEFAULT_PORT):
        self.state = state
        self.host = host
        state.host = host
        state.port = int(port)
        state.base_url = f"http://{host}:{int(port)}/v1"
        self.httpd = BridgeHTTPServer((host, int(port)), BridgeHandler)
        self.httpd.state = state  # type: ignore[attr-defined]
        self.port = int(self.httpd.server_address[1])
        state.port = self.port
        state.base_url = f"http://{host}:{self.port}/v1"
        self._thread: threading.Thread | None = None

    def start(self) -> "BridgeServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2},
                                        daemon=True, name="battlemage-bridge")
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
