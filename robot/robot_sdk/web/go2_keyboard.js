"use strict";

// Manual input uses the same bounded jog commands and onboard guards as the wheels.
class Go2Keyboard {
  constructor(panel) {
    this.panel = panel;
    this.keys = new Set();
    this.enabled = false;
    this.engaging = false;
    this.epoch = 0;
    this.lastSequence = 0;
    this.freshAt = 0;
    this.find = selector => panel.find(selector);
    this.find('[data-keyboard="enable"]').onclick = () => this.enable(false);
    this.find('[data-keyboard="map"]').onclick = () => this.enable(true);
    this.find('[data-keyboard="disable"]').onclick = () => this.disable();
    window.addEventListener("keydown", e => this.key(e, true));
    window.addEventListener("keyup", e => this.key(e, false));
    for (const name of ["blur", "pagehide"]) window.addEventListener(name, () => this.disable());
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.disable(); });
    document.addEventListener("focusin", e => {
      if (e.target.closest?.("input, select, textarea, [contenteditable]")) this.disable();
    });
    setInterval(() => this.tick(), 135);
  }

  dog() { return this.panel.dogs?.find(d => d.id === this.panel.select.value); }
  available(unlocked = true) {
    const d = this.dog(), s = this.panel.state;
    return !!(d && s && d.provider === "go2" && d.online && d.linked && d.sdk && d.localised
      && d.motion_ready && d.capabilities?.includes("velocity") && (!unlocked || d.enabled)
      && !d.agent_busy && !this.panel.run && !s.mode && d.job?.status !== "running"
      && !["planning", "executing"].includes(s.goal?.state) && !document.hidden
      && Date.now() - this.freshAt < 3000);
  }

  update() {
    this.freshAt = Date.now();
    if ((this.enabled || this.engaging) && (!this.available(!this.engaging) || this.device !== this.panel.select.value)) {
      this.disable();
    }
    this.render();
  }

  render() {
    const busy = this.panel.busy || this.engaging;
    this.find('[data-keyboard="enable"]').disabled = !!(busy || this.enabled || !this.available(false));
    this.find('[data-keyboard="map"]').disabled = !!(busy || this.enabled || !this.available(false));
    this.find('[data-keyboard="disable"]').disabled = !this.enabled && !this.engaging;
    const lateral = this.dog()?.drive_model !== "differential" && this.dog()?.axes?.includes("y");
    this.find(".ground-keyboard-help").textContent = "按住 W/S 前后，A/D 左右转向，"
      + (lateral ? "Q/E 左右平移，" : "") + "松开停止，空格停车。离开窗口后需重新启用。";
    this.find(".ground-keyboard-state").textContent = this.engaging ? "正在启用键盘" : this.enabled
      ? (this.panel.state?.capture ? "键盘建图中" : "键盘控制已启用")
      : "键盘已关闭" + (this.panel.state?.capture && !this.panel.state?.mode ? " · 地图继续采集，可结束并保存" : "");
  }

  async action(action, fields = {}, keepalive = false) {
    const seq = this.lastSequence = Math.max(this.lastSequence + 1, Date.now() * 1000);
    const response = await fetch("/api/action", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ids: [this.device], seq, ...fields }),
      signal: AbortSignal.timeout(650), keepalive,
    });
    const data = await response.json();
    const error = data.results?.find(r => !r.ok)?.error;
    if (!response.ok || error) throw new Error(error || data.error || "键盘控制请求失败");
  }

  async enable(mapping) {
    if (this.enabled || this.engaging || !this.available(false) || this.panel.busy) return;
    this.device = this.panel.select.value;
    const epoch = ++this.epoch;
    this.engaging = true;
    this.render();
    try {
      // Unlocking is an explicit click. Backend ownership checks also reject Agent tasks.
      if (!this.dog().enabled) {
        await this.action("control", { on: true });
        if (epoch !== this.epoch) return;
        this.dog().enabled = true;
      }
      if (epoch !== this.epoch || !this.available(false)) return;
      if (mapping && !this.panel.state.capture) {
        this.panel.version++;
        await this.panel.fetch(this.panel.url, { action: "start" }, 6500);
        const state = await this.panel.fetch(this.panel.url);
        if (epoch !== this.epoch) return;
        this.panel.state = state;
        if (state.grid) this.panel.grid = state.grid;
        this.panel.preview = null;
        this.panel.render();
        if (!state.capture) throw new Error("未确认地图采集，请刷新后重试");
      }
      if (epoch !== this.epoch || !this.available(false)) return;
      window.clearInputs?.();
      this.keys.clear();
      this.enabled = true;
    } catch (e) { this.panel.error(e.message); }
    finally { if (epoch === this.epoch) this.engaging = false; this.render(); }
  }

  values() {
    const k = this.keys;
    const lateral = this.dog()?.drive_model !== "differential" && this.dog()?.axes?.includes("y");
    return [Number(k.has("KeyW")) - Number(k.has("KeyS")),
      lateral ? Number(k.has("KeyQ")) - Number(k.has("KeyE")) : 0, 0,
      Number(k.has("KeyA")) - Number(k.has("KeyD"))];
  }

  key(e, down) {
    const supported = ["KeyW", "KeyS", "KeyA", "KeyD", "KeyQ", "KeyE", "Space"];
    if (!this.enabled || !supported.includes(e.code)) return;
    if (!down) {
      this.keys.delete(e.code);
      if (!this.values().some(Boolean)) this.release();
      return;
    }
    if (!this.available() || e.ctrlKey || e.altKey || e.metaKey || e.isComposing
      || e.target.closest?.("input, select, textarea, [contenteditable]")) {
      this.disable();
      return;
    }
    e.preventDefault();
    if (e.code === "Space") { this.keys.clear(); this.release(); return; }
    if (e.repeat) return;
    this.keys.add(e.code);
    this.tick();
  }

  async tick() {
    if (!this.enabled) return;
    if (!this.available()) { this.disable(); return; }
    const axes = this.values();
    if (!axes.some(Boolean)) { this.release(); return; }
    if (this.sending) return;
    this.sending = true;
    this.moving = true;
    const epoch = this.epoch;
    try { await this.action("jog", { axes }); }
    catch (e) {
      if (epoch === this.epoch) { await this.disable(); this.panel.error(e.message); }
    } finally { this.sending = false; }
  }

  async release() {
    if (!this.moving) return;
    this.moving = false;
    try { await this.action("release", {}, true); }
    catch (e) { this.panel.error(e.message + "，机载速度指令将在超时后停止"); }
  }

  async disable() {
    ++this.epoch;
    this.enabled = this.engaging = false;
    this.keys.clear();
    this.render();
    await this.release();
  }
}
