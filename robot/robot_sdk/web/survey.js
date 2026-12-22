"use strict";

const SURVEY_API_VERSION = 2;

class SurveyPanel {
  constructor(request, notify) {
    this.request = request;
    this.notify = notify;
    this.root = document.getElementById("survey-panel");
    this.unavailable = document.getElementById("survey-unavailable");
    this.device = this.find("device");
    this.height = this.find("height");
    this.canvas = this.find("slice");
    this.devices = [];
    this.state = null;
    this.geometry = null;
    this.target = null;
    this.busy = false;
    this.loading = false;
    this.version = 0;
    this.map3d = null;
    if (typeof VoxelView === "function") {
      try {
        this.map3d = new VoxelView(this.find("3d"));
      } catch {
        // Keep the waypoint slice available if the optional 3D view fails to initialize.
      }
    }
    this.find("3d").hidden = !this.map3d;
    this.resize = new ResizeObserver(() => this.drawSlice());
    this.resize.observe(this.canvas);
    this.device.addEventListener("change", () => { this.height.value = ""; this.clearTarget(); });
    this.height.addEventListener("change", () => this.clearTarget());
    this.canvas.addEventListener("click", event => this.selectPoint(event));
    this.find("start").addEventListener("click", () => this.action("start"));
    this.find("finish").addEventListener("click", () => this.action("finish", { name: this.find("name").value }));
    this.find("discard").addEventListener("click", () => this.action("discard"));
    this.find("cancel").addEventListener("click", () => this.action("cancel"));
    this.find("send").addEventListener("click", () => {
      if (!this.target || !this.canSend()) return;
      const { xyz, activation, token } = this.target;
      this.action("navigate", { target: xyz, activation, token });
    });
    this.find("import").addEventListener("click", () => this.find("file").click());
    this.find("file").addEventListener("change", event => {
      const file = event.target.files[0];
      event.target.value = "";
      if (file) this.run("/api/survey/import", "application/octet-stream", file);
    });
    setInterval(() => this.refresh(), 1200);
    this.refresh();
  }

  find(name) { return this.root.querySelector("#survey-" + name); }

  updateDevices(devices) {
    this.devices = devices.filter(device => ["owl", "demo", "go2"].includes(device.provider));
    const ids = this.devices.map(device => device.id);
    if (ids.join() !== [...this.device.options].slice(1).map(option => option.value).join()) {
      const previous = this.device.value;
      this.device.replaceChildren(new Option("请选择", ""), ...ids.map(id => new Option(id, id)));
      this.device.value = ids.includes(previous) ? previous : "";
      if (this.device.value !== previous) this.clearTarget();
    }
    this.renderControls();
  }

  selectedPose() { return this.state?.devices?.[this.device.value]; }

  sliceHeight() {
    if (this.target) return this.target.xyz[2];
    if (this.devices.some(d => d.id === this.device.value && d.provider === "go2"))
      return this.selectedPose()?.position?.[2] ?? 0.32;
    const locked = this.height.valueAsNumber;
    return Number.isFinite(locked) ? locked : (this.selectedPose()?.position?.[2] ?? 1);
  }

  clearTarget() {
    this.target = null;
    this.render();
    this.refresh();
  }

  async refresh() {
    if (this.loading || this.busy || document.hidden) return;
    const version = this.version;
    this.loading = true;
    try {
      const state = this.checkVersion(await this.request("/api/survey", { signal: AbortSignal.timeout(3000) }));
      if (version !== this.version) return;
      this.state = state;
      this.root.hidden = false;
      this.unavailable.hidden = true;
      if (this.target && (this.target.activation !== state.activation || this.target.token !== this.selectedPose()?.token)) {
        this.target = null;
      }
      const height = this.sliceHeight();
      const key = state.activation + "/" + Math.floor(height / .20);
      if (state.activation && this.geometry?.key !== key) {
        const preview = this.checkVersion(await this.request("/api/survey?height=" + encodeURIComponent(height),
                                                            { signal: AbortSignal.timeout(3500) }));
        if (version !== this.version) return;
        if (preview.activation === state.activation) this.geometry = { key, ...preview.map, activation: preview.activation };
      }
      this.render();
    } catch (error) {
      if (version === this.version) {
        this.root.hidden = true;
        this.unavailable.hidden = false;
        this.unavailable.textContent = "建图接口不可用 · " + error.message + "。请检查当前端口的服务并刷新。";
        this.state = null;
        this.geometry = null;
        this.target = null;
        this.renderControls();
      }
    } finally {
      this.loading = false;
      if (version !== this.version) this.refresh();
    }
  }

  checkVersion(state) {
    if (state?.api_version !== SURVEY_API_VERSION) {
      throw new Error("网页和建图接口版本不一致");
    }
    return state;
  }

  action(action, fields = {}) {
    return this.run("/api/survey/action", "application/json",
                    JSON.stringify({ action, device: this.device.value, ...fields }),
                    action === "finish" || action === "start");
  }

  async run(path, mime, body, resetName = false) {
    if (this.busy) return;
    this.busy = true;
    this.version++;
    this.renderControls();
    try {
      this.state = this.checkVersion(await this.request(path, {
        method: "POST", headers: { "Content-Type": mime, "X-Survey-API-Version": String(SURVEY_API_VERSION) }, body,
      }));
      this.target = null;
      if (resetName) this.find("name").value = "";
    } catch (error) {
      this.notify(error.message, true);
    } finally {
      this.busy = false;
      this.render();
      this.refresh();
    }
  }

  setDownload() {
    const download = this.find("download");
    const activation = this.state?.activation;
    download.hidden = !activation;
    if (activation) {
      download.href = "/api/survey/file?activation=" + encodeURIComponent(activation);
      download.download = this.state.saved_path?.split(/[\\/]/).pop() ||
        "owl-map-" + activation.slice(0, 8) + ".uavmap";
    }
  }

  renderControls() {
    const capture = this.state?.capture;
    const goals = this.state?.goals || {};
    const active = goal => ["planning", "executing"].includes(goal?.state);
    const device = this.devices.find(item => item.id === this.device.value);
    const goal = goals[this.device.value];
    const unavailable = this.busy || !this.state;
    const operating = Object.values(goals).some(active);
    this.find("start").disabled = unavailable || !!capture || operating || !device?.online || !device?.localised;
    this.find("name-field").hidden = !capture;
    this.find("name").disabled = unavailable || !capture;
    this.find("finish").disabled = unavailable || !capture?.frames;
    this.find("discard").hidden = !capture;
    this.find("discard").disabled = unavailable;
    this.find("import").disabled = unavailable || !!capture || operating;
    this.find("send").disabled = !this.canSend() || active(goal);
    this.find("cancel").disabled = unavailable || !active(goal);
    const stages = { planning: "规划中", executing: "飞往航点", arrived: "已到达", failed: "航点失败",
                     cancelled: "已取消", superseded: "航点已替换" };
    this.find("goal").textContent = goal ? [stages[goal.state] || goal.state, goal.error].filter(Boolean).join(" · ") : "";
  }

  canSend() {
    const pose = this.selectedPose();
    return Boolean(!this.busy && this.state?.activation === this.target?.activation && this.target
      && !this.state.capture && pose?.ready && pose.can_navigate && pose.token === this.target.token);
  }

  render() {
    this.setDownload();
    this.renderControls();
    const capture = this.state?.capture;
    const savedPath = this.state?.saved_path;
    const saved = this.find("saved-path");
    saved.hidden = !savedPath || !!capture;
    saved.textContent = savedPath ? "地图已保存到 " + savedPath : "";
    const map = this.geometry?.activation === this.state?.activation ? this.geometry : null;
    this.find("view").hidden = !map || !!capture;
    this.find("status").textContent = capture
      ? [capture.device + " · " + capture.frames + " 帧 · " + capture.points + " 个点",
         capture.stopped || capture.message].filter(Boolean).join(" · ")
      : map ? "地图来源 " + map.source + " · " + map.count + " 个建图点"
        : "选择已连接的设备开始建图，或导入已有地图。";
    if (!map || capture) return;
    const poses = this.state.devices;
    this.find("poses").replaceChildren(...this.devices.map(device => {
      const item = document.createElement("li");
      const pose = poses[device.id];
      item.textContent = device.id + " · " + (pose?.ready && pose.position
        ? pose.position.map(v => v.toFixed(2)).join(", ") + " m · 航向 " + Math.round(pose.heading * 180 / Math.PI) + "°"
        : pose?.message || "等待实时雷达扫描");
      return item;
    }));
    const ground = this.devices.some(d => d.id === this.device.value && d.provider === "go2");
    this.height.disabled = ground;
    this.height.placeholder = this.selectedPose()?.position?.[2]?.toFixed(2) || (ground ? "0.32" : "1.00");
    this.find("target").textContent = this.target
      ? "航点 " + this.target.xyz.map(v => v.toFixed(2)).join(", ") + " m"
      : this.selectedPose()?.ready && !this.selectedPose().can_navigate
        ? ground ? "已定位。请确认 Go2 允许运动、避障就绪并解锁控制。" : "已定位。发送航点前需起飞、解锁控制并确认 EGO 就绪。"
        : "在绿色的已观测空闲区选点。";
    if (this.map3d) {
      const markers = this.devices.filter(d => poses[d.id]?.ready && poses[d.id].position)
        .map(d => ({ id: d.id, color: d.color, ...poses[d.id] }));
      try {
        this.map3d.set(map.occupied.map(p => [...p, "#91abbd"]), markers, map.voxel_m);
      } catch {
        this.find("3d").hidden = true;
        this.map3d = null;
      }
    }
    this.drawSlice();
  }

  drawSlice() {
    this.project = null;
    const canvas = this.canvas;
    const map = this.geometry;
    if (!map || this.find("view").hidden || map.key !== this.state?.activation + "/" +
        Math.floor(this.sliceHeight() / .20)) return;
    const { clientWidth: width, clientHeight: height } = canvas;
    if (width < 10 || height < 10) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const [lo, hi] = map.bounds;
    const center = lo.map((value, i) => (value + hi[i]) / 2);
    const scale = Math.min((width - 20) / Math.max(hi[0] - lo[0], 0.8),
                           (height - 20) / Math.max(hi[1] - lo[1], 0.8));
    const project = ([x, y]) => [width / 2 + scale * (x - center[0]), height / 2 - scale * (y - center[1])];
    this.project = (x, y) => [(x - width / 2) / scale + center[0], (height / 2 - y) / scale + center[1]];
    const side = Math.max(1, map.voxel_m * scale);
    for (const [cells, color] of [[map.slice.free, "#acd6c4"], [map.slice.occupied, "#637c92"]]) {
      ctx.fillStyle = color;
      for (const point of cells) {
        const [x, y] = project(point);
        ctx.fillRect(x - side / 2, y - side / 2, side, side);
      }
    }
    for (const device of this.devices) {
      const pose = this.state.devices[device.id];
      if (!pose?.ready || !pose.position) continue;
      const [x, y] = project(pose.position);
      ctx.fillStyle = device.color;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = device.color;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + 14 * Math.cos(pose.heading), y - 14 * Math.sin(pose.heading));
      ctx.stroke();
      ctx.fillText(device.id, x + 7, y - 5);
    }
    if (this.target) {
      const [x, y] = project(this.target.xyz);
      ctx.strokeStyle = "#a74018";
      ctx.beginPath();
      ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y);
      ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6);
      ctx.stroke();
    }
  }

  selectPoint(event) {
    const pose = this.selectedPose();
    if (!this.project || !pose?.ready) return;
    const bounds = this.canvas.getBoundingClientRect();
    const [x, y] = this.project(event.clientX - bounds.left, event.clientY - bounds.top);
    this.target = { xyz: [x, y, this.sliceHeight()], activation: this.state.activation, token: pose.token };
    this.render();
  }
}
