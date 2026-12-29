// OpenCode Desktop GUI plugin: Battlemage model loader (titlebar button + panel + commands).
// Calls the loopback bridge (python opencode_battlemage.py serve) and can spawn it on demand.
const plugin = require("@opencode/plugin")
const ui = require("@opencode/ui")

module.exports = plugin.defineWindow((ctx) => {
  const options = ctx.options || {}
  const port = Number(options.port) > 0 ? Number(options.port) : 8091
  const ctxTokens = Number(options.ctx) > 0 ? Number(options.ctx) : 64000
  const defaultModel = typeof options.model === "string" && options.model ? options.model : "qwen4-heretic-v3"
  const python = typeof options.python === "string" && options.python ? options.python : "python"
  const cliPath =
    typeof options.cli === "string" && options.cli
      ? options.cli
      : "F:/Programming/AIDevving/OpenCodeBattlemage/opencode_battlemage.py"
  const projectDir =
    typeof options.projectDir === "string" && options.projectDir
      ? options.projectDir
      : "F:/Programming/AIDevving/OpenCodeBattlemage"
  const base = `http://127.0.0.1:${port}`

  const Http = ctx.GetService("Http")
  const Process = ctx.GetService("Process")
  const Toast = ctx.GetService("Toast")
  const Layout = ctx.GetService("Layout")
  const changed = ctx.CreateSignal()

  const state = {
    online: false,
    status: "offline", // offline | idle | loading | ready | error
    loaded: false,
    model: "",
    modelName: "",
    loadMs: 0,
    bridgeError: "",
    basePrompt: true,
    promptPath: "",
    models: [],
    acting: false,
    actingModel: "",
    actionLabel: "",
    message: "",
    error: "",
  }

  let disposed = false
  let refreshing = false

  const snapshot = () =>
    JSON.stringify([
      state.online,
      state.status,
      state.loaded,
      state.model,
      state.modelName,
      state.loadMs,
      state.bridgeError,
      state.basePrompt,
      state.promptPath,
      state.models.map((m) => [m.id, m.name, m.tier, m.size_bytes]),
      state.acting,
      state.actingModel,
      state.actionLabel,
      state.message,
      state.error,
    ])

  const notify = () => {
    try {
      changed.Fire()
    } catch (_) {}
  }

  const notice = (kind, title, description) => {
    try {
      if (kind === "success" && Toast && Toast.Success) Toast.Success(title, description)
      else if (kind === "error" && Toast && Toast.Error) Toast.Error(title, description)
      else if (Toast && Toast.Info) Toast.Info(title, description)
    } catch (_) {}
  }

  async function getJson(path, timeout) {
    try {
      const res = await Http.FetchAsync({ url: base + path, method: "GET", timeout: timeout || 2 })
      let json = res.json
      if (json === undefined && res.text) {
        try {
          json = JSON.parse(res.text)
        } catch (_) {
          json = undefined
        }
      }
      return { ok: !!res.ok, status: res.status, json, text: res.text || "", error: res.error || "" }
    } catch (e) {
      return { ok: false, status: 0, json: undefined, text: "", error: String((e && e.message) || e) }
    }
  }

  async function postJson(path, body, timeout) {
    try {
      const res = await Http.FetchAsync({
        url: base + path,
        method: "POST",
        json: body || {},
        timeout: timeout || 30,
      })
      let json = res.json
      if (json === undefined && res.text) {
        try {
          json = JSON.parse(res.text)
        } catch (_) {
          json = undefined
        }
      }
      return { ok: !!res.ok, status: res.status, json, text: res.text || "", error: res.error || "" }
    } catch (e) {
      return { ok: false, status: 0, json: undefined, text: "", error: String((e && e.message) || e) }
    }
  }

  async function refresh() {
    if (refreshing || disposed) return
    refreshing = true
    const before = snapshot()
    try {
      const h = await getJson("/health", 1.5)
      if (h.ok && h.json && h.json.ok) {
        const j = h.json
        const wasOnline = state.online
        state.online = true
        state.status = String(j.status || "idle")
        state.loaded = !!j.loaded
        state.model = String(j.model || "")
        state.modelName = String(j.model_name || "")
        state.loadMs = Number(j.load_ms || 0)
        state.bridgeError = String(j.error || "")
        state.basePrompt = j.base_prompt !== false
        state.promptPath = String(j.base_prompt_path || "")
        if (!wasOnline || state.models.length === 0) {
          const m = await getJson("/v1/models", 2)
          if (m.ok && m.json && Array.isArray(m.json.data)) {
            state.models = m.json.data.map((x) => ({
              id: String(x.id || ""),
              name: String(x.name || x.id || ""),
              tier: String(x.tier || ""),
              size_bytes: Number(x.size_bytes || 0),
            }))
          }
        }
      } else {
        state.online = false
        state.status = "offline"
        state.loaded = false
        state.bridgeError = ""
        state.models = []
      }
    } catch (_) {
    } finally {
      refreshing = false
    }
    if (snapshot() !== before) notify()
  }

  async function waitForHealth(predicate, seconds) {
    const deadline = Date.now() + seconds * 1000
    let last = null
    while (Date.now() < deadline && !disposed) {
      const h = await getJson("/health", 1.2)
      if (h.ok && h.json && h.json.ok) {
        last = h.json
        if (predicate(last)) return last
      }
      await task.wait(0.6)
    }
    return last
  }

  async function ensureBridgeAndLoad(targetModel) {
    if (state.acting || disposed) return false
    const target = targetModel || defaultModel
    state.acting = true
    state.actingModel = target
    state.actionLabel = "Battlemage: starting…"
    state.message = ""
    state.error = ""
    notify()
    let toast = null
    try {
      if (Toast && Toast.Show) {
        toast = Toast.Show({
          title: "Battlemage",
          description: `Loading ${target} …`,
          variant: "loading",
          persistent: true,
        })
      }
    } catch (_) {
      toast = null
    }
    let ok = false
    try {
      const h = await getJson("/health", 1.5)
      if (!(h.ok && h.json && h.json.ok)) {
        // Launch the bridge detached; it discovers models and loads the requested one.
        state.actionLabel = "Battlemage: launching…"
        state.message = `Launching bridge on 127.0.0.1:${port} …`
        notify()
        Process.Spawn({
          program: python,
          args: [cliPath, "serve", "--port", String(port), "--ctx", String(ctxTokens), "--model", target],
          cwd: projectDir,
          env: { PYTHONUNBUFFERED: "1" },
          detached: true,
          stderrFile: true,
        })
        state.actionLabel = `Battlemage: loading ${target}…`
        notify()
        const finalHealth = await waitForHealth((x) => x.loaded || x.status === "error", 120)
        if (!finalHealth) throw new Error(`bridge did not answer on 127.0.0.1:${port}`)
        if (finalHealth.status === "error" || !finalHealth.loaded) {
          throw new Error(finalHealth.error || "model load failed")
        }
        state.loadMs = Number(finalHealth.load_ms || 0)
        state.message = `Loaded ${target} in ${(state.loadMs / 1000).toFixed(1)} s`
        ok = true
      } else if (h.json.loaded && h.json.model === target) {
        state.message = `Already loaded: ${target}`
        ok = true
      } else {
        state.actionLabel = `Battlemage: loading ${target}…`
        state.message = `Loading ${target} (ctx ${ctxTokens}) …`
        notify()
        const res = await postJson("/admin/load", { model: target }, 600)
        const j = res.json || {}
        if (!res.ok || !j.ok) throw new Error(j.error || res.error || `HTTP ${res.status}`)
        state.loadMs = Number(j.load_ms || 0)
        state.message = `Loaded ${j.model || target} in ${(state.loadMs / 1000).toFixed(1)} s`
        ok = true
      }
      if (ok) notice("success", "Battlemage model loaded", `${target}${state.loadMs ? " · " + (state.loadMs / 1000).toFixed(1) + " s" : ""}`)
    } catch (e) {
      const errText = String((e && e.message) || e)
      state.error = errText
      state.message = `Load failed: ${errText}`
      notice("error", "Battlemage load failed", errText)
    } finally {
      if (toast && toast.Dismiss) {
        try {
          toast.Dismiss()
        } catch (_) {}
      }
      state.acting = false
      state.actingModel = ""
      state.actionLabel = ""
      await refresh()
      notify()
    }
    return ok
  }

  async function unloadModel() {
    if (state.acting || disposed) return
    state.acting = true
    state.actionLabel = "Battlemage: unloading…"
    state.error = ""
    notify()
    try {
      const res = await postJson("/admin/unload", {}, 120)
      const j = res.json || {}
      if (!res.ok || !j.ok) throw new Error(j.error || res.error || `HTTP ${res.status}`)
      state.message = "Model unloaded from VRAM"
      notice("success", "Battlemage", "Model unloaded")
    } catch (e) {
      state.error = String((e && e.message) || e)
      state.message = `Unload failed: ${state.error}`
      notice("error", "Battlemage unload failed", state.error)
    } finally {
      state.acting = false
      state.actionLabel = ""
      await refresh()
      notify()
    }
  }

  async function toggleBasePrompt() {
    if (!state.online || state.acting || disposed) return
    state.error = ""
    try {
      const res = await postJson("/admin/prompt", { inject: !state.basePrompt }, 15)
      const j = res.json || {}
      if (!res.ok || !j.ok) throw new Error(j.error || res.error || `HTTP ${res.status}`)
      state.basePrompt = !!j.inject
      state.message = `Hosted base prompt ${state.basePrompt ? "enabled" : "disabled"}`
    } catch (e) {
      state.error = String((e && e.message) || e)
      state.message = `Base prompt toggle failed: ${state.error}`
    }
    await refresh()
    notify()
  }

  function fmtBytes(n) {
    if (!n || n <= 0) return ""
    const units = ["B", "KB", "MB", "GB", "TB"]
    let x = n
    let i = 0
    while (x >= 1024 && i < units.length - 1) {
      x /= 1024
      i++
    }
    return `${x.toFixed(1)} ${units[i]}`
  }

  function shortModel(id) {
    if (!id) return "model"
    return id.length > 26 ? id.slice(0, 25) + "…" : id
  }

  function buildPanel(view) {
    const loading = state.acting || (state.online && state.status === "loading")
    let badgeText = "offline"
    let badgeVariant = "neutral"
    if (loading) {
      badgeText = "loading"
      badgeVariant = "warning"
    } else if (state.online && state.status === "error") {
      badgeText = "error"
      badgeVariant = "danger"
    } else if (state.online && state.loaded) {
      badgeText = "loaded"
      badgeVariant = "success"
    } else if (state.online) {
      badgeText = "bridge idle"
      badgeVariant = "accent"
    }

    const children = []
    children.push(
      ui.row({ w: "full", align: "center", gap: 8, key: "hdr" }, [
        ui.icon("battlemage:bolt", { size: 16, color: state.loaded ? "accent" : "text-weak" }),
        ui.text("Battlemage", { size: 14, weight: "semibold", color: "text-strong" }),
        ui.spacer(),
        ui.badge({ text: badgeText, variant: badgeVariant }),
      ])
    )
    const infoLines = [
      state.online ? `127.0.0.1:${port} · ctx ${ctxTokens}` : `bridge offline · 127.0.0.1:${port}`,
    ]
    if (state.online && state.loaded) {
      infoLines.push(
        `loaded: ${state.model}${state.loadMs ? " (" + (state.loadMs / 1000).toFixed(1) + " s)" : ""}`
      )
    }
    if (state.online && state.bridgeError) infoLines.push(`error: ${state.bridgeError}`)
    children.push(
      ui.col(
        { w: "full", gap: 2, key: "info" },
        infoLines.map((line, i) =>
          ui.text(line, {
            key: `line-${i}`,
            size: 11,
            color: i === 0 ? "text-weak" : "text-weaker",
            mono: true,
            wrap: true,
          })
        )
      )
    )

    const actions = []
    if (!state.online) {
      actions.push(
        ui.button({
          key: "launch",
          text: `Launch & load ${shortModel(defaultModel)}`,
          size: "small",
          variant: "primary",
          disabled: state.acting,
          onPress: view.Handler(() => {
            task.spawn(() => ensureBridgeAndLoad(defaultModel))
          }),
        })
      )
    } else if (!state.loaded) {
      actions.push(
        ui.button({
          key: "load-default",
          text: `${state.status === "error" ? "Retry load" : "Load"} ${shortModel(defaultModel)}`,
          size: "small",
          variant: "primary",
          disabled: state.acting || state.status === "loading",
          onPress: view.Handler(() => {
            task.spawn(() => ensureBridgeAndLoad(defaultModel))
          }),
        })
      )
    }
    actions.push(
      ui.button({
        key: "refresh",
        text: "Refresh",
        size: "small",
        variant: "ghost",
        disabled: state.acting,
        onPress: view.Handler(() => {
          task.spawn(() => refresh())
        }),
      })
    )
    if (state.online && state.loaded) {
      actions.push(ui.spacer())
      actions.push(
        ui.button({
          key: "unload",
          text: "Unload",
          size: "small",
          variant: "outline",
          disabled: state.acting,
          onPress: view.Handler(() => {
            task.spawn(() => unloadModel())
          }),
        })
      )
    }
    children.push(ui.row({ w: "full", align: "center", gap: 8, key: "actions" }, actions))
    children.push(ui.divider({ key: "div-models" }))
    children.push(ui.text("Models", { size: 12, weight: "semibold", color: "text-base", key: "models-title" }))

    const list =
      state.models.length > 0
        ? state.models
        : [{ id: defaultModel, name: defaultModel, tier: "", size_bytes: 0 }]
    for (const m of list.slice(0, 24)) {
      const isLoaded = state.online && state.loaded && state.model === m.id
      const isLoading =
        (state.acting && state.actingModel === m.id) ||
        (state.online && state.status === "loading" && state.model === m.id)
      const meta = []
      if (m.name && m.name !== m.id) meta.push(m.id)
      if (m.tier) meta.push(m.tier)
      if (m.size_bytes) meta.push(fmtBytes(m.size_bytes))
      children.push(
        ui.frame(
          {
            key: `model-${m.id}`,
            w: "full",
            direction: "row",
            align: "center",
            gap: 8,
            px: 10,
            py: 8,
            border: isLoaded ? "accent" : "border-weak",
            borderWidth: 1,
            fill: isLoaded ? "surface-selected" : "surface-1",
          },
          [
            ui.col({ grow: 1, gap: 2 }, [
              ui.text(m.name || m.id, {
                size: 12,
                weight: "semibold",
                color: isLoaded ? "text-strong" : "text-base",
                truncate: true,
              }),
              ui.text(meta.join(" · ") || m.id, {
                size: 10,
                color: "text-weaker",
                mono: true,
                truncate: true,
              }),
            ]),
            ui.button({
              text: isLoading ? "loading…" : isLoaded ? "Reload" : "Load",
              size: "small",
              variant: isLoaded ? "outline" : "primary",
              disabled: state.acting || isLoading || (state.online && state.status === "loading"),
              onPress: view.Handler(() => {
                task.spawn(() => ensureBridgeAndLoad(m.id))
              }),
            }),
          ]
        )
      )
    }

    children.push(
      ui.col({ w: "full", gap: 6, key: "prompt" }, [
        ui.divider(),
        ui.row({ w: "full", align: "center", gap: 8 }, [
          ui.text("Hosted base prompt", { size: 12, weight: "semibold", color: "text-base" }),
          ui.spacer(),
          ui.badge({
            text: state.online ? (state.basePrompt ? "injected" : "off") : "—",
            variant: state.online && state.basePrompt ? "success" : "neutral",
          }),
        ]),
        ui.text(state.promptPath || "base_prompt.md", {
          size: 10,
          color: "text-weaker",
          mono: true,
          wrap: true,
        }),
        ui.row({ gap: 8 }, [
          ui.button({
            text: state.basePrompt ? "Disable base prompt" : "Enable base prompt",
            size: "small",
            variant: "outline",
            disabled: !state.online || state.acting,
            onPress: view.Handler(() => {
              task.spawn(() => toggleBasePrompt())
            }),
          }),
        ]),
      ])
    )

    if (state.message) {
      children.push(
        ui.text(state.message, {
          key: "message",
          size: 11,
          color: state.error ? "status-danger" : "text-weak",
          wrap: true,
        })
      )
    }
    if (!state.online) {
      children.push(
        ui.text(
          "The button launches the local bridge (python opencode_battlemage.py serve) and loads the model into VRAM. The bridge injects base_prompt.md ahead of OpenCode's system prompt on every request.",
          { key: "hint", size: 11, color: "text-weaker", wrap: true }
        )
      )
    }

    return ui.col(
      { w: "full", h: "full", scrollY: true, pad: 14, gap: 10, fill: "bg-base" },
      children
    )
  }

  // ---- contributions ------------------------------------------------------
  ctx.AddTitlebarItem({
    id: "load",
    alwaysInTitlebar: true,
    show: () => {
      if (state.acting) {
        return { label: state.actionLabel || "Battlemage…", icon: "battlemage:bolt", busy: true }
      }
      if (state.online && state.status === "loading") {
        return { label: "Battlemage: loading…", icon: "battlemage:bolt", busy: true }
      }
      if (state.online && state.loaded) {
        return {
          label: `⚡ ${shortModel(state.model)}`,
          title: `Battlemage loaded: ${state.model} — click to open the Battlemage panel`,
          icon: "battlemage:bolt",
          pressed: true,
        }
      }
      if (state.online && state.status === "error") {
        return {
          label: "⚡ Retry Battlemage",
          title: state.bridgeError || "Battlemage model load failed",
          icon: "battlemage:bolt",
        }
      }
      return {
        label: "⚡ Load Battlemage",
        title: `Start the bridge (if needed) and load ${defaultModel}`,
        icon: "battlemage:bolt",
      }
    },
    run: () => {
      if (state.acting) return
      if (state.online && state.loaded) {
        Layout.OpenPanel("battlemage")
        return
      }
      task.spawn(() => ensureBridgeAndLoad(defaultModel))
    },
  })

  ctx.AddPanel({
    id: "battlemage",
    title: "Battlemage",
    description: "Load and switch local Battlemage models",
    icon: "battlemage:bolt",
    width: 330,
    order: 20,
    render: (view, props) =>
      view.Memo(
        "battlemage.panel",
        `${changed.Version()}:${Math.round(props.width || 0)}:${Math.round(props.height || 0)}`,
        () => buildPanel(view)
      ),
  })

  ctx.AddCommand({
    id: "load",
    title: "Battlemage: Load model",
    description: "Launch the bridge if needed and load the default Battlemage model into VRAM",
    group: "Battlemage",
    slash: { name: "battlemage" },
    run: () => {
      if (state.online && state.loaded) Layout.OpenPanel("battlemage")
      else task.spawn(() => ensureBridgeAndLoad(defaultModel))
    },
  })
  ctx.AddCommand({
    id: "panel",
    title: "Battlemage: Open panel",
    description: "Open the Battlemage model panel",
    group: "Battlemage",
    run: () => Layout.OpenPanel("battlemage"),
  })
  ctx.AddCommand({
    id: "unload",
    title: "Battlemage: Unload model",
    description: "Unload the Battlemage model from VRAM",
    group: "Battlemage",
    run: () => {
      task.spawn(() => unloadModel())
    },
  })

  // ---- polling ------------------------------------------------------------
  ctx.Disposing.Connect(() => {
    disposed = true
  })
  const pollTask = task.spawn(async () => {
    while (!disposed) {
      try {
        await refresh()
      } catch (_) {}
      await task.wait(state.online ? 2.5 : 4)
    }
  })
  task.spawn(() => refresh())

  return () => {
    disposed = true
    if (pollTask && pollTask.cancel) {
      try {
        pollTask.cancel()
      } catch (_) {}
    }
  }
})
