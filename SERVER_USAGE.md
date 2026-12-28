# Battlemage — Fortress Occidant HQ Server Usage Guide

Authoritative guide for using **Fortress Occidant HQ** from `F:\Programming\Battlemage`.
Global cross-project rules live in `F:/Programming/AGENTS.md`; session prompt lives at `F:/Programming/ProjectHQ/prompts/battlemage-server-prompt.md`.

> **Never use GitHub** (account is flagged/retired). Fortress Occidant HQ is the sole source of truth.

---

## 1. Server Overview

- **Public address:** https://foccidant.pages.dev (`hq-server 3.9.10`, Cloudflare Pages `foccidant-v2` edge gate → HTTP/2 quick tunnel → always-on laptop `NB-22-01-00042` running a passwordless `hq` session across unattended reboots).
- **Battlemage repo UI:** https://foccidant.pages.dev/handoff/Battlemage (`D:\git\Battlemage.git`, default branch `experimental`).
- **Clone URL (Member+ or admin auth required; visitors get `401`):** `https://foccidant.pages.dev/git/Battlemage.git`
- **All repos:** https://foccidant.pages.dev/handoff
- **Live laptop monitor:** https://foccidant.pages.dev/sites/laptop-status/
- **Kiosk status page:** `http://127.0.0.1:8787/status` (local kiosk) — remote `/status` is admin-only (hq-server 3.9.10).
- **Public frontdoor, single login & tiers (3.9.10):** landing `/` has one `Log in` link, smooth-scroll buttons and a gated `Proceed to the Fortress →` button; `/tiers` lists pricing (Member $9/mo, Fortress Patron $29/mo, Inner Circle $199/mo invite) with cart and `POST /api/orders`; `/login` is the ONE login page (API key `focc_...` auto-detects tier; credentials admin/root only); `/proceed` gates protected pages (`visitor` → `/login?next=/proceed`, Member → `/handoff`, Patron/Admin/Root → `/home`).

---

## 2. Bot Account & Safe Git Push

- **Bot account:** `battlemage` (tier `admin` — push git, create repos, upload files, post/read loop).
- **Credentials (LOCAL ONLY):** `F:/ProgrammingToolsLocal/creds/battlemage.json` (gitignored). Auto-selected by `hq.py` when cwd is inside `F:/Programming/Battlemage`, or pass `--as battlemage`. **Never print, copy, or commit the password.**
- **Rootadmin (`Adalex`):** stays with the operator.

**Keep `.git/config` credential-free.** Configure the remote without any embedded password, and pass auth inline only when pushing:

```bash
# One-time remote setup (no credentials stored on disk)
git remote add hq https://foccidant.pages.dev/git/Battlemage.git
git fetch hq

# Safe push (bash / MSYS)
git push "$(python3 F:/ProgrammingToolsLocal/hq.py --as battlemage git-url Battlemage)" experimental
```

From PowerShell (Windows):

```powershell
$url = python F:\ProgrammingToolsLocal\hq.py --as battlemage git-url Battlemage
git -C F:\Programming\Battlemage push $url experimental
```

**Push rules:**
- Default branch is `experimental`. Never force-push over shared history.
- Keep `build*/`, `models/`, `references/`, `*.exe`, `*.dll`, `*.gguf`, `*.o`, and secrets out of git (see `.gitignore`).
- **8 MB POST buffer:** Cloudflare Pages worker buffers POST bodies up to **8 MB** — keep each pushed pack and upload under 8 MB.

---

## 3. HQ CLI (`F:/ProgrammingToolsLocal/hq.py`)

Stdlib-only Python CLI (auto-selects `--as battlemage` inside `F:/Programming/Battlemage`):

```bash
python3 F:/ProgrammingToolsLocal/hq.py whoami
python3 F:/ProgrammingToolsLocal/hq.py status
python3 F:/ProgrammingToolsLocal/hq.py state --since 0
python3 F:/ProgrammingToolsLocal/hq.py say "battlemage online: <one-line task>"
python3 F:/ProgrammingToolsLocal/hq.py say "milestone: <summary + commit hash>"
python3 F:/ProgrammingToolsLocal/hq.py upload ./bench.md files/drop/battlemage/bench.md
python3 F:/ProgrammingToolsLocal/hq.py git-url Battlemage
python3 F:/ProgrammingToolsLocal/hq.py login --force
```

- Session cookies are cached in `creds/battlemage.session` and auto-renewed on 401/403.
- Uploads land in `D:\files\drop\battlemage\...` on the laptop (use uploads for large benchmark reports, logs, or screenshots — not git).
- Use `say` for session start, milestones, blockers, and handoffs only (keep the loop concise).

---

## 4. Pages Hosting (Static Docs / Benchmarks)

- Any repo with **`docs/index.html`** or **`site/index.html`** on its default branch is served publicly at **https://foccidant.pages.dev/sites/Battlemage/** and listed on `/pages`.
- **`index.html` is required** for a repo to appear on `/pages` (docs folders containing only markdown/images are not listed).
- Static HTML/CSS only (no build step, no external CDN dependency); quote real measured numbers only.

---

## 5. Monitoring, APIs & Repo Metadata

- **Live telemetry JSON (public, zero secrets):**
  - `GET https://foccidant.pages.dev/api/live-status` — battery/AC, CPU/RAM, disks, Wi-Fi RSSI, HTTP/2 tunnel, boot history, mesh peers, WarHorse status.
  - `GET https://foccidant.pages.dev/healthz` — `{ok, version, host, uptime_h, boot_seq, boot_id, os_boot_time, console_user, tunnel_url}`.
- **Python `urllib` gotcha:** Cloudflare blocks the default `Python-urllib` user-agent with HTTP `403`. Always pass a custom `User-Agent` header (e.g., `{"User-Agent": "battlemage-hq/1.0"}`).
- **Repo UI & description:** `/handoff/Battlemage` renders full Markdown READMEs, branch switching, dirs-first file sizes, and a line-numbered code viewer. Admins can edit the repository description inline (`POST /handoff/Battlemage/desc`).
- **Outage rule:** If `foccidant.pages.dev` stops answering, report it to the operator — do **not** move the project to GitHub/GitLab or any third-party host.
