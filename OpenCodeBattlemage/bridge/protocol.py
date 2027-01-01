"""OpenAI Chat Completions <-> Qwen4 prompt/tool-call translation for the OpenCode Battlemage bridge.

Pure functions only (no GPU, no HTTP) so every rule is unit-testable.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------- tool calls

@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False, separators=(",", ":"))


def _new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict):
                t = p.get("type")
                if t in ("text", "input_text", "output_text"):
                    parts.append(str(p.get("text", "")))
                elif t in ("image_url", "image", "input_image"):
                    parts.append("[image omitted]")
                elif "text" in p:
                    parts.append(str(p["text"]))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(x for x in parts if x)
    return str(content)


def _arg_value_text(v):
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def render_tool_call_text(name: str, args: dict) -> str:
    """Canonical Qwen4 tool-call block (matches the model chat template)."""
    lines = ["<tool_call>", f"<function={name}>"]
    for k, v in args.items():
        lines.append(f"<parameter={k}>")
        lines.append(_arg_value_text(v))
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def flatten_system_and_convert(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI messages -> (joined system text, Battlemage messages[{role, content}])."""
    sys_parts: list[str] = []
    out: list[dict] = []
    id_to_name: dict[str, str] = {}
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).lower()
        content = _flatten_content(m.get("content"))
        if role in ("system", "developer"):
            if content:
                sys_parts.append(content)
            continue
        if role == "user":
            out.append({"role": "user", "content": content})
            continue
        if role == "assistant":
            rendered = content
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or tc.get("name") or "")
                raw_args = fn.get("arguments", tc.get("arguments", "{}"))
                args_obj: Any = raw_args
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        args_obj = {"raw": raw_args}
                if not isinstance(args_obj, dict):
                    args_obj = {"value": args_obj}
                cid = str(tc.get("id") or "")
                if cid and name:
                    id_to_name[cid] = name
                if name:
                    rendered = (rendered + "\n" + render_tool_call_text(name, args_obj)).strip()
            if rendered:
                out.append({"role": "assistant", "content": rendered})
            continue
        if role in ("tool", "function"):
            cid = str(m.get("tool_call_id") or "")
            name = str(m.get("name") or id_to_name.get(cid) or "tool")
            out.append({"role": "tool", "content": content})
            continue
        if content:
            out.append({"role": "user", "content": content})
    return "\n\n".join(sys_parts), out


# ---------------------------------------------------------------- prompt assembly

def build_tools_prompt(tools: list[dict] | None) -> str:
    """Render the OpenAI tools array the way the Qwen4 chat template does."""
    if not tools:
        return ""
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    any_tool = False
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        any_tool = True
        lines.append(json.dumps({"type": "function", "function": fn}, ensure_ascii=False, separators=(",", ":")))
    if not any_tool:
        return ""
    lines += [
        "</tools>",
        "",
        "If you choose to call a function, use exactly this format:",
        "<tool_call>",
        "<function={function-name}>",
        "<parameter={parameter-name}>",
        "{parameter-value}",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "",
        "Emit one block per call; you may call several functions in one reply. "
        "After emitting tool calls, wait for the tool result messages before answering. Never invent tool output.",
    ]
    return "\n".join(lines)


def build_system_prompt(
    base_prompt: str,
    skills_index: str,
    tools: list[dict] | None,
    *,
    inject_base: bool = True,
    inject_skills: bool = True,
) -> str:
    parts: list[str] = []
    tools_prompt = build_tools_prompt(tools)
    if tools_prompt:
        parts.append(tools_prompt)
    if inject_base and base_prompt and base_prompt.strip():
        parts.append(base_prompt.strip())
    if inject_skills and skills_index and skills_index.strip():
        parts.append(skills_index.strip())
    return "\n\n".join(parts)


# ---------------------------------------------------------------- tool-call parsing

_XML_FN_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.\-]+)\s*>(.*?)(?:</function>|$)", re.S)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([A-Za-z0-9_.\-]+)\s*>(.*?)</parameter>", re.S)
_CLOSED_CALL_RE = re.compile(r"<tool_call\s*>(.*?)</tool_call\s*>", re.I | re.S)
_FENCED_CALL_RE = re.compile(r"```tool_call\s*\n?(.*?)```", re.I | re.S)


def _coerce_value(val: Any, schema: dict | None) -> Any:
    if not isinstance(val, str) or not isinstance(schema, dict):
        return val
    typ = schema.get("type")
    if isinstance(typ, list):
        typ = next((t for t in typ if t != "null"), None)
    if typ == "string" or typ is None:
        return val
    s = val.strip()
    if typ == "integer":
        try:
            return int(s)
        except ValueError:
            try:
                return int(float(s))
            except ValueError:
                return val
    if typ == "number":
        try:
            return float(s)
        except ValueError:
            return val
    if typ == "boolean":
        low = s.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return val
    if typ in ("object", "array"):
        try:
            return json.loads(s)
        except Exception:
            if typ == "array" and s:
                return [s]
            return val
    return val


def coerce_args(args: dict, tool_def: dict | None) -> dict:
    props: dict = {}
    if isinstance(tool_def, dict):
        params = tool_def.get("parameters") or tool_def.get("input_schema") or {}
        if isinstance(params, dict):
            props = params.get("properties") or {}
    out: dict = {}
    for k, v in args.items():
        schema = props.get(k) if isinstance(props.get(k), dict) else None
        out[k] = _coerce_value(v, schema)
    return out


def _make_call(name: str, args: Any, tools_by_name: dict[str, dict]) -> ParsedToolCall:
    if not isinstance(args, dict):
        args = {"value": args}
    args = coerce_args(args, tools_by_name.get(name))
    return ParsedToolCall(id=_new_call_id(), name=name, arguments=args)


def _parse_body(body: str, tools_by_name: dict[str, dict]) -> list[ParsedToolCall]:
    b = (body or "").strip()
    if not b:
        return []
    obj: Any = None
    try:
        obj = json.loads(b)
    except Exception:
        obj = None
    if obj is not None:
        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                return [c for item in obj["tool_calls"] for c in _parse_body(json.dumps(item), tools_by_name)]
            name = obj.get("name") or obj.get("tool") or ""
            if name:
                args = None
                for key in ("arguments", "parameters", "args", "input"):
                    if key in obj and obj[key] is not None:
                        args = obj[key]
                        break
                if args is None:
                    args = {k: v for k, v in obj.items() if k not in ("name", "tool", "id", "type")}
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except Exception:
                        args = {"value": args}
                return [_make_call(str(name), args, tools_by_name)]
            return []
        if isinstance(obj, list):
            calls: list[ParsedToolCall] = []
            for item in obj:
                if isinstance(item, dict):
                    calls += _parse_body(json.dumps(item), tools_by_name)
            return calls
        return []
    calls = []
    for m in _XML_FN_RE.finditer(b):
        inner = m.group(2)
        args = {}
        for pm in _XML_PARAM_RE.finditer(inner):
            raw = pm.group(2)
            if raw.startswith("\r\n"):
                raw = raw[2:]
            elif raw.startswith("\n"):
                raw = raw[1:]
            if raw.endswith("\r\n"):
                raw = raw[:-2]
            elif raw.endswith("\n"):
                raw = raw[:-1]
            args[pm.group(1)] = raw
        calls.append(_make_call(m.group(1), args, tools_by_name))
    return calls


def parse_tool_calls(text: str, tools: list[dict] | None = None) -> tuple[str, list[ParsedToolCall]]:
    """Extract tool calls from model text. Returns (text with calls stripped, calls)."""
    tools_by_name: dict[str, dict] = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            tools_by_name[str(fn["name"])] = fn
    clean = text or ""
    calls: list[ParsedToolCall] = []

    for m in _CLOSED_CALL_RE.finditer(clean):
        calls += _parse_body(m.group(1), tools_by_name)
    if calls:
        clean = _CLOSED_CALL_RE.sub("", clean)
    else:
        lower = clean.lower()
        idx = lower.rfind("<tool_call>")
        if idx != -1:
            cs = _parse_body(clean[idx + len("<tool_call>"):], tools_by_name)
            if cs:
                calls += cs
                clean = clean[:idx]
    if not calls:
        for m in _FENCED_CALL_RE.finditer(clean):
            calls += _parse_body(m.group(1), tools_by_name)
        if calls:
            clean = _FENCED_CALL_RE.sub("", clean)
    if not calls:
        cs = []
        for m in _XML_FN_RE.finditer(clean):
            cs += _parse_body(m.group(0), tools_by_name)
        if cs:
            calls += cs
            clean = _XML_FN_RE.sub("", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    return clean, calls


# ---------------------------------------------------------------- think strip + streaming filter

THINK_OPEN = "<" "think" ">"
THINK_CLOSE = "<" "/" "think" ">"


def extract_think(text: str) -> tuple[str, str]:
    """Split text into (reasoning_content, clean_answer)."""
    s = text or ""
    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    i = 0
    while True:
        a = s.find(THINK_OPEN, i)
        if a == -1:
            answer_parts.append(s[i:])
            break
        answer_parts.append(s[i:a])
        b = s.find(THINK_CLOSE, a + len(THINK_OPEN))
        if b == -1:
            reasoning_parts.append(s[a + len(THINK_OPEN):])
            break
        reasoning_parts.append(s[a + len(THINK_OPEN):b])
        i = b + len(THINK_CLOSE)
    reasoning = "".join(reasoning_parts).strip()
    answer = "".join(answer_parts).replace(THINK_CLOSE, "").lstrip()
    return reasoning, answer


def strip_think(text: str) -> str:
    """Remove complete and unclosed think blocks and stray close tags."""
    _, answer = extract_think(text)
    return answer


class StreamFilter:
    """Incremental think-tag router + tool-call holdback for SSE content deltas.

    Feed raw decoded text as it arrives; content before a tool block is emitted
    through `emit(text)`; reasoning inside <think>...</think> is forwarded to
    `emit_reasoning(text)` when provided; once a tool marker appears, plain-text
    emission stops.
    """

    HOLD = 24
    TOOL_MARKERS = ("<tool_call", "<function=", "```tool_call")

    def __init__(
        self,
        emit: Callable[[str], None],
        emit_reasoning: Callable[[str], None] | None = None,
    ):
        self._emit_cb = emit
        self._emit_reasoning_cb = emit_reasoning
        self.buf = ""
        self.pending = ""
        self.think_state = "start"  # start | normal | think
        self.tool_mode = False
        self.emitted_any = False

    def _emit(self, text: str) -> None:
        if text:
            self.emitted_any = True
            self._emit_cb(text)

    def _emit_reasoning(self, text: str) -> None:
        if text and self._emit_reasoning_cb is not None:
            self._emit_reasoning_cb(text)

    def _think_filter(self, text: str) -> str:
        s = self.pending + text
        self.pending = ""
        out: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            if self.think_state == "start":
                j = i
                while j < n and s[j] in " \t\r\n":
                    j += 1
                rest = s[j:]
                if rest.startswith(THINK_OPEN):
                    self.think_state = "think"
                    i = j + len(THINK_OPEN)
                    continue
                if rest.startswith(THINK_CLOSE):
                    i = j + len(THINK_CLOSE)
                    continue
                partial = False
                if rest:
                    for marker in (THINK_OPEN, THINK_CLOSE):
                        if len(rest) < len(marker) and marker.startswith(rest):
                            partial = True
                if partial:
                    self.pending = rest
                    return "".join(out)
                self.think_state = "normal"
                i = j
                continue
            if self.think_state == "normal":
                a = s.find(THINK_OPEN, i)
                if a != -1:
                    out.append(s[i:a])
                    i = a + len(THINK_OPEN)
                    self.think_state = "think"
                    continue
                hold = 0
                for L in range(min(len(THINK_OPEN) - 1, n - i), 0, -1):
                    if s.endswith(THINK_OPEN[:L]):
                        hold = L
                        break
                if hold:
                    out.append(s[i:n - hold])
                    self.pending = s[n - hold:]
                else:
                    out.append(s[i:])
                return "".join(out)
            # think state
            b = s.find(THINK_CLOSE, i)
            if b != -1:
                self._emit_reasoning(s[i:b])
                self.think_state = "normal"
                i = b + len(THINK_CLOSE)
                continue
            hold = 0
            for L in range(min(len(THINK_CLOSE) - 1, n - i), 0, -1):
                if s.endswith(THINK_CLOSE[:L]):
                    hold = L
                    break
            if hold:
                self._emit_reasoning(s[i:n - hold])
                self.pending = s[n - hold:]
            else:
                self._emit_reasoning(s[i:])
            return "".join(out)
        return "".join(out)

    def feed(self, text: str) -> None:
        if self.tool_mode or not text:
            return
        vis = self._think_filter(text)
        if vis:
            self.buf += vis
            self._drain(False)

    def _drain(self, final: bool) -> None:
        if self.tool_mode:
            return
        low = self.buf.lower()
        hit = -1
        for marker in self.TOOL_MARKERS:
            idx = low.find(marker)
            if idx != -1 and (hit == -1 or idx < hit):
                hit = idx
        if hit != -1:
            self._emit(self.buf[:hit])
            self.buf = ""
            self.tool_mode = True
            return
        if final:
            if self.buf:
                self._emit(self.buf)
                self.buf = ""
            return
        if len(self.buf) > self.HOLD:
            cut = len(self.buf) - self.HOLD
            self._emit(self.buf[:cut])
            self.buf = self.buf[cut:]

    def flush(self) -> None:
        if self.tool_mode:
            return
        if self.think_state == "think":
            self._emit_reasoning(self.pending)
            self.pending = ""
        else:
            self.buf += self.pending
            self.pending = ""
        self._drain(True)


# ---------------------------------------------------------------- SSE / response shapes

def make_chunk(model: str, cid: str, created: int, delta: dict, finish: str | None = None,
               usage: dict | None = None) -> str:
    obj: dict = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        obj["usage"] = usage
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def tool_calls_delta(calls: list[ParsedToolCall]) -> dict:
    return {
        "tool_calls": [
            {
                "index": i,
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments_json()},
            }
            for i, c in enumerate(calls)
        ]
    }


def final_choice_message(content: str, calls: list[ParsedToolCall], reasoning: str = "") -> dict:
    msg: dict = {"role": "assistant", "content": content or ""}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json()}}
            for c in calls
        ]
    return msg
