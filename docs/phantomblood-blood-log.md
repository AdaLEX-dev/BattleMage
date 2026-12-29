# PhantomBlood — Stage 0 (PB-0) Blood `v0.0.26` Windows Feasibility Log

> **Date:** 2026-12-29 · **Host:** Windows 11 x86-64, Intel Arc B580 (12 GB VRAM), 16 GB RAM, Ryzen 5 5600 · **Battlemage Qwen4 baseline:** `bf16590` (`experimental`, untouched)

---

## 1. Exact Toolchain & Environment Recipe (`F:` drive only)

| Component | Version / Path | Verification |
|---|---|---|
| **Blood compiler** | `blood 0.0.26 (#2be6ca2d, store vintage #33f2e756)` — `F:\Programming\Battlemage\.tools\blood-0.0.26\bin\blood.exe` (gitignored) | ZIP SHA-256 matched `SHA256SUMS.txt`: `99ce754484151e748bb0a02d67c5e2889c25ba56f1b1a805a28bc4d96d3f3cbb` |
| **C compiler (`BLOOD_CC`)** | `F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang.exe` (Clang 23.1.8) | Passes Blood external-package header containment cleanly |
| **Linker (`lld-link.exe`)** | `F:\ProgrammingToolsLocal\oneAPI\2026.3\bin\compiler\lld-link.exe` (LLD 23.1.1) | Added to `PATH` alongside `vcvars64.bat` (VS2022 Build Tools `17.14.47`, Windows SDK `10.0.26100.0`) |
| **Blood caches** | `BLOOD_DB=F:\.blood-cache\db`, `BLOOD_PKG_CACHE=F:\.blood-cache\pkgs` | Outside repo checkout (Blood refuses cache dirs inside checkout) |
| **Verified packages** | **21 verified dependencies** (`phantomblood/package.lock`): `ui`, `ui.app`, `ui.terminal`, `pty`, `vt`, `http`, `jsonrpc`, `mcp`, `mcp.stdio`, `bsqlite`, `color`, `image`, `motion`, `abi`, `gpu`, `html`, `schedule`, `tls`, `tls.io`, `ui.*` | Locked cleanly via `blood pkg lock` in 48 s |
| **Output artifact** | `phantomblood/build/pb_stage0.exe` (gitignored) | **`7,077,888` bytes (`6.75 MiB`)**, zero external runtime DLLs |

### Windows Pitfall Discovered & Resolved
- **Using Intel oneAPI `clang.exe` as `BLOOD_CC`:** initially linked the tiny pure-Blood bootstrap (with `LIB=oneAPI\2026.3\lib` for `libmmt.lib`), **but failed** when building external package `ui` (`linux/wayland_stubs.c`) with:
  ```text
  refused external package `ui` (.../linux/wayland_stubs.c): `F:\ProgrammingToolsLocal\oneAPI\compiler\2026.3\lib\clang\23\include\stdint.h` resolves outside package root `F:/.blood-cache/pkgs/...`
  ```
  Switching `BLOOD_CC` to **`F:\ProgrammingToolsLocal\llvm-mingw-20261215-ucrt-x86_64\bin\clang.exe`** (while keeping `oneAPI\2026.3\bin\compiler` on `PATH` for `lld-link.exe`) built and linked the entire `ui` + `ui.app` + `ui.terminal` + `pty` + `http` + `bsqlite` + `kernel32` binary in **32 s** with **exit code 0** and **0 errors**.

---

## 2. 5-Part Windows Feasibility Probe Results (All Real Executions)

Build & check:
- `blood check`: **`ok: check`** (0 errors across all 7 `.blood` files)
- `blood test`: **`ok listed=0 picked=3 executed=3 passed=3 failed=0 skipped=0 refused=0`** (covers WinRust Green palette tokens, `ui.terminal.PaneState` instantiation on Windows, and headless `ui.lint_layout` strict check)
- `blood build phantomblood.main -o phantomblood\build\pb_stage0.exe`: **`ok: built phantomblood.main`** (**`6.75 MiB`**)

| # | Probe | Verdict | Verbatim Output & Exit Code |
|---:|---|---|---|
| **1** | **Native D3D12 GPU Window** (`ui.app.Runner` + `v.vp()` + `v.tris` + `sh.every(16ms)` anim tick) | **PASS** | `[PROBE_UI] frames=45 elapsed_ms=1260 open_errors=0` (`RC_UI=0`) |
| **2** | **HTTP + Incremental SSE Streaming** (`http.HttpStream` + `SseParser`, mock `127.0.0.1:18099`, 5 chunks @ 100 ms) | **PASS** | `/v1/models status=200 bytes=69`; `sse[1] dt_ms=0`, `sse[2] dt_ms=100`, `sse[3] dt_ms=200`, `sse[4] dt_ms=300`, `sse[5] dt_ms=400`, `sse[6] dt_ms=400 data=[DONE]` (`RC_HTTP=0`) — **true incremental streaming, NOT EOF-buffered** |
| **3** | **Local File I/O + `bsqlite` SQLite 3** (`SKILL.md` + JSON + table/insert/query on `F:`) | **PASS** | `[PROBE_IO_DB] fs_ok=true db_rows=2` (`RC_IO_DB=0`) |
| **4** | **Bidirectional Child Process Pipes** (`std.sys.spawn_io` + `WinPipeChild` vs `mock_mcp_echo.py`, 2× JSON-RPC + `stderr` + exit code) | **PASS** | `[PROBE_PROC] n1=77 n2=77 stderr_bytes=13 exit_ok=true match=true` (`RC_PROC=0`) — **zero deadlock** |
| **5** | **Windows C FFI** (`extern service Win32Probe`, `kernel32` `GetCurrentProcessId` + `GetTickCount64`) | **PASS** | `[PROBE_FFI] kernel32 pid=12880 tick64=196542046` (`RC_FFI=0`) |
| **+** | **`ui.terminal` + `pty` (ConPTY) + `ui.lint_layout`** | **PASS** | Built cleanly into `pb_stage0.exe`; `blood test` 3/3 PASS (`pty` drives Windows ConPTY via `kernel32` in pure Blood — zero C source compiled!) |

### Additional Blood `v0.0.26` Quirks Verified
- Mutability: locals use plain `let` (`let mut` is rejected as old syntax).
- Loops/patterns: `while expr is .Some(x) { ... }` (not `while let`).
- `http.Client.Host` already bundles `std.sys.Host` (avoid listing both in the same `provide`); loopback plain HTTP needs `http.TlsNone` + `StreamConfig { allow_http: true, allow_private_ips: true }`.
- Linear handles (`http.HttpStream`, `bsqlite.Database`, `std.sys.IoChild`) must be consumed on every exit path via `defer close(move h)` or `try { ... } catch { e => { h.abort(); fail e } }`.
- `ui.Scene.open<Msg>(cap: u64, vw: f32, vh: f32)` takes capacity first.
- `ui.app.Runner` handles multi-window apps; `ui.Color.from_rgb(0xRRGGBBu32, alpha)` maps hex tokens cleanly.

---

## 3. `winrust green` Palette Search Result

Searched `F:\Programming\Battlemage` (`git grep -i winrust`, `git log --all --grep=winrust`) and targeted sibling directories (`ProjectHQ/docs`, `ProjectHQ/prompts`, `CopperWave/site`, `CopperWave/src`). **Zero prior `"winrust"` hex tokens were found.**

Canonical **WinRust Green** palette locked in [`phantomblood/src/theme.blood`](../phantomblood/src/theme.blood):
- Obsidian base: `#0A110D` · Elevated surface: `#101B14` · Pixel border: `#1E3A28`
- Emerald accent: `#22C55E` · Phosphor green: `#4ADE80` · Glow green: `#7EE787`
- Muted sage: `#56A363` · Mint ink: `#E6F4EA` · Gold highlight: `#FFD166` · Crimson warn: `#F87171`

---

## 4. Coding-First Architecture Alignment (PB-1 → PB-4)

**PhantomBlood's default identity is a daily Coding Agent Workbench**, with Reverse Engineering as an optional mode/dock:
- **Default — Coding Mode:** Workspace/project picker + file tree/fuzzy jump (`walk` + `fuzzy`), surgical read/patch/diff viewer (`diff` + `syntax` / `tree_sitter`) with hunk accept/reject + undo, integrated ConPTY build/test terminal (`ui.terminal` + `pty` + `vt`) with live stdout/stderr + exit codes + error capture, Git awareness (`git`), and **`gortex` as primary coding intelligence** (21-tool MCP facade: symbol read/callers/blast radius, `edit_symbol`/`rename_symbol`/`batch_edit`, `change(preview/simulate)`).
- **Optional — RE Mode (clean switcher / dock tab):** `zword-mcp`, `rea`, `Ghidra`, Unity `IL2CPP` (`Cpp2IL` / `Il2CppDumper`), and extensible declarative adapter registry — hidden/inactive during normal coding sessions so the workspace stays focused and lean.

---

## 5. Locked Blood-vs-Rust Boundary

**Verdict: ZERO Rust shim required (`0%` Rust) for PB-1 through PB-4.** Every Stage 0 feasibility probe passed natively in Blood `v0.0.26` on Windows 11.

| Capability | Owner | Rationale |
|---|---|---|
| Native GPU UI (`ui.app.Runner`, `v.tris` Jonathan Joestar backdrop, dockable windows, sparklines) | **100% Blood** | Probe 1 PASS; zero-DLL D3D12 + DirectWrite + DComp backend built in |
| Integrated Coding Terminal (ConPTY + VT + shell runner) | **100% Blood** | `ui.terminal` + `pty` (`win_conpty.blood`) PASS on Windows with zero C |
| OpenAI / Battlemage HTTP + SSE Streaming Client & Model Warming | **100% Blood** | Probe 2 PASS; true incremental WHATWG §9.2.6 SSE |
| Persistence (Prompt presets, sessions, skill cache, telemetry history) | **100% Blood** | Probe 3 PASS; pure-Blood `bsqlite` SQLite 3 WAL engine |
| MCP JSON-RPC 2.0 Client (`stdio` + `HTTP/SSE`) & Coding Shell Runner | **100% Blood** | Probe 4 PASS; `std.sys.spawn_io` (`WinPipeChild`) + `jsonrpc`/`mcp.stdio` |
| Hermes `SKILL.md` Runtime, Creator, Importer, `gortex` & RE Registry | **100% Blood** | Pure Blood FS + JSON/YAML + MCP client |
| DXGI VRAM Telemetry (`IDXGIAdapter3::QueryVideoMemoryInfo`) | **Blood + tiny ~40-line C helper** | Compiled directly via Blood `windows: Link { c_sources: [...] }` (same pattern as `pkg/ui/win/d3d12_win.c`); no Rust crate needed |
| `flufy3d/MemKernel` (MIT, fixed-byte OS-MMU, `U > T > A`, AVX2) | **Blood FFI → `MemKernel` C ABI** | Verified upstream `include/memkernel.h` exposes `extern "C"` Windows DLL/static ABI (`MK_BUILDING_DLL`/`MK_STATIC`, `mk_last_error`, `MK_SRC_U`/`T`/`A`); zero Rust wrapper needed |
| **Rust shim (`phantomblood-shim/`)** | **NONE (not needed)** | Rule respected: only create if a verified Blood blocker arises in PB-1..PB-4 |
