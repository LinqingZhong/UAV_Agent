"use strict";

// Shared by the fleet and Agent pages. No commands are issued by the draw loop.
class GroundPanel {
  constructor(root) {
    this.root = root;
    root.innerHTML = `
      <div class="map-heading"><h2>机器狗地图</h2><select aria-label="机器狗设备"></select>
        <button class="button" data-op="expand">放大</button></div>
      <div class="survey-controls">
        <button class="button primary" data-op="auto">全局建图</button>
        <button class="button" data-op="start">手动采集</button>
        <button class="button" data-op="pause">暂停探索</button>
        <button class="button" data-op="resume">继续探索</button>
        <button class="button stop" data-op="stop">中止并保存</button>
        <input type="text" maxlength="60" placeholder="留空按时间命名" aria-label="地图名称">
        <button class="button" data-op="finish">结束并保存</button>
        <button class="button" data-op="discard">放弃采集</button>
        <button class="button" data-op="load">导入历史地图</button>
        <input type="file" hidden accept=".uavmap"><a hidden download>下载地图</a>
      </div>
      <div class="ground-keyboard">
        <div class="survey-controls">
          <button class="button" data-keyboard="enable" type="button" disabled>启用键盘</button>
          <button class="button primary" data-keyboard="map" type="button" disabled>键盘建图</button>
          <button class="button stop" data-keyboard="disable" type="button" disabled>退出键盘</button>
          <span class="ground-keyboard-state" role="status">键盘已关闭</span>
        </div>
        <p class="ground-keyboard-help muted"></p>
      </div>
      <p class="ground-status" role="status"></p><p class="ground-file muted"></p>
      <div class="ground-view" hidden>
        <div class="ground-key muted"><span>空闲</span><span>障碍</span><span>轨迹</span><span>规划路径</span><span>目标</span>留白为未知区域</div>
        <canvas aria-label="Go2 地面地图，点击预览目标，拖动平移，滚轮缩放"></canvas>
        <div class="survey-controls">
          <button class="button" data-op="in" aria-label="放大地图">＋</button>
          <button class="button" data-op="out" aria-label="缩小地图">−</button>
          <button class="button" data-op="fit">适应窗口</button>
          <span class="ground-pose muted"></span>
        </div>
        <p class="ground-hint"></p>
        <div class="survey-controls">
          <button class="button primary" data-op="navigate">确认导航</button>
          <button class="button stop" data-op="cancel">取消导航</button>
        </div>
      </div>
      <p class="ground-error" role="alert"></p>`;
    this.find = selector => root.querySelector(selector);
    this.button = op => this.find('[data-op="' + op + '"]');
    this.select = this.find("select");
    this.canvas = this.find("canvas");
    this.file = this.find("input[type=file]");
    this.name = this.find("input[type=text]");
    this.onAgent = document.body.classList.contains("agent-page");
    this.select.onchange = () => this.reset();
    this.file.onchange = () => {
      const file = this.file.files[0];
      if (file) this.perform("import", file);
      this.file.value = "";
    };
    root.addEventListener("click", event => {
      const op = event.target.dataset.op;
      if (!op) return;
      if (op === "expand") {
        this.button(op).textContent = root.classList.toggle("expanded") ? "收起" : "放大";
      } else if (op === "load") this.file.click();
      else if (op === "fit") this.fit();
      else if (op === "in" || op === "out") this.zoom(op === "in" ? 1.5 : 1 / 1.5);
      else this.perform(op);
    });
    this.bindCanvas();
    new ResizeObserver(() => this.draw()).observe(this.canvas);
    setInterval(() => this.refresh(), 850);
    this.version = 0;
    if (typeof Go2Keyboard === "function") this.keyboard = new Go2Keyboard(this);
  }

  updateDevices(devices) {
    this.dogs = devices.filter(d => d.provider === "go2");
    this.root.hidden = !this.dogs.length;
    if (this.root.hidden) { this.keyboard?.disable(); return; }
    const ids = this.dogs.map(d => d.id);
    if (JSON.stringify(ids) !== this.ids) {
      this.ids = JSON.stringify(ids);
      const previous = this.select.value;
      this.select.replaceChildren(...ids.map(id => new Option(id, id)));
      if (ids.includes(previous)) this.select.value = previous;
      this.reset();
    }
    this.keyboard?.update();
    this.render();
  }

  reset() {
    this.keyboard?.disable();
    this.version++;
    this.state = this.grid = this.preview = null;
    this.watch = null;
    this.url = "/api/ground?device=" + encodeURIComponent(this.select.value);
    this.error("");
    this.fit();
    this.refresh();
  }

  error(text) { this.find(".ground-error").textContent = text; }

  async fetch(url, body, timeout = 6500) {
    const options = { cache: "no-store", signal: AbortSignal.timeout(timeout) };
    if (body !== undefined) {
      const binary = body instanceof Blob;
      options.method = "POST";
      options.body = binary ? body : JSON.stringify(body);
      options.headers = { "Content-Type": binary ? "application/octet-stream" : "application/json" };
    }
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "地图请求失败");
    return result;
  }

  async refresh() {
    if (this.root.hidden || this.busy || this.loading || document.hidden) return;
    const version = this.version;
    this.loading = true;
    try {
      const next = await this.fetch(this.url + "&revision=" + encodeURIComponent(this.state?.revision || "") +
        (this.watch ? "&watch=" + encodeURIComponent(this.watch) : ""));
      if (version !== this.version) return;
      if (this.state?.activation !== next.activation) {
        this.grid = null;
        this.fit();
      }
      if (this.state?.token !== next.token || this.state?.activation !== next.activation) this.preview = null;
      if (next.grid) this.grid = next.grid;
      if (!["planning", "executing"].includes(next.goal?.state)) this.watch = null;
      this.state = next;
      if (this.keyboard?.enabled && !this.keyboard.available()) this.keyboard.disable();
      this.render();
    } catch (error) {
      if (version === this.version) {
        this.preview = this.state = null;
        this.keyboard?.disable();
        this.error(error.message);
        this.render();
      }
    } finally {
      this.loading = false;
      if (version !== this.version) this.refresh();
    }
  }

  async startAgent() {
    const device = this.select.value;
    const session = await this.fetch("/api/agent/sessions", { devices: [device] });
    const run = await this.fetch("/api/agent/sessions/" + session.id + "/runs",
      { device, instruction: "全局建图", request_id: crypto.randomUUID() });
    this.run = run.id;
    this.watchRun(run.id);
  }

  async watchRun(id) {
    // Only the initiating multi.html tab supplies pulses. Agent.html has its own watch.
    const url = "/api/agent/runs/" + id;
    while (this.run === id) {
      try {
        const beat = await this.fetch(url + "/presence", { paced: true, visibility: document.visibilityState }, 900);
        if (beat.ok && beat.paced) continue;
      } catch { /* Check for a completed or blocked run below. */ }
      try {
        const { run } = await this.fetch(url + "/events?after=2147483647");
        if (!run.acquired && run.status !== "preflight") {
          this.run = null;
          if (run.error) this.error(run.error);
          this.refresh();
          return;
        }
      } catch { this.error("任务连接中断，请核实机器狗状态"); }
      await new Promise(resolve => setTimeout(resolve, 250));
    }
  }

  async perform(action, value) {
    if (this.busy || !this.state) return;
    if (action === "discard" && !confirm("放弃本次采集？未保存的数据将丢失。")) return;
    this.busy = true;
    if (["auto", "navigate", "finish", "discard", "import"].includes(action)) await this.keyboard?.disable();
    this.version++;
    this.error("");
    const { activation, token } = this.state;
    const data = { action, activation, token };
    if (action === "finish") data.name = this.name.value;
    if (action === "preview") data.target = value;
    if (action === "navigate") data.target = this.preview?.target;
    this.preview = null;
    this.render();
    try {
      if (action === "auto") await this.startAgent();
      else if (action === "stop" && this.state.native_task) await this.fetch(this.url,
        { action: "native_cancel", task_id: this.state.native_task.task_id });
      else if (action === "stop") await this.fetch("/api/agent/runs/" + (this.run || this.state.run_id) + "/stop", {});
      else {
        const reply = await this.fetch(this.url, action === "import" ? value : data, 15000);
        if (reply.watch) this.watch = reply.watch;
        if (action === "preview") this.preview = { target: value, route: reply.route };
        if (action === "finish") this.name.value = "";
      }
    } catch (error) {
      this.error(error.message);
    } finally {
      this.busy = false;
      this.render();
      this.refresh();
    }
  }

  render() {
    const state = this.state || {};
    const dog = this.dogs.find(d => d.id === this.select.value);
    const goal = state.goal;
    const moving = ["planning", "executing"].includes(goal?.state);
    const auto = state.mode || this.run;
    const idle = !auto && !state.capture && !moving && !dog?.agent_busy;
    const manual = state.capture && !auto;
    const visible = {
      auto: !this.onAgent && !state.capture && !auto, start: !state.capture && !auto,
      load: !state.capture && !auto, pause: state.mode === "explore", resume: state.mode === "paused",
      stop: !!(this.run || state.run_id), finish: manual, discard: manual, cancel: moving, navigate: !moving
    };
    const ready = {
      auto: idle && dog?.motion_ready && dog.enabled, start: idle && dog?.online && dog.localised, load: idle,
      finish: state.frames && !moving, discard: !moving, navigate: this.preview && state.token && !moving,
      resume: state.token && !moving, pause: true, stop: true, cancel: moving
    };
    this.select.disabled = !!(this.busy || this.run || this.watch);
    this.name.hidden = !manual;
    for (const [op, show] of Object.entries(visible)) {
      this.button(op).hidden = !show;
      this.button(op).disabled = !!(this.busy || !this.state || !ready[op]);
    }
    const file = this.find("a");
    file.hidden = !state.activation || !!state.capture;
    file.href = this.url + "&download=" + encodeURIComponent(state.activation);
    file.download = state.saved_path?.split(/[\\/]/).pop() || this.select.value + ".uavmap";
    this.find(".ground-file").textContent = state.saved_path || "";
    const mode = { explore: "自主探索中", onboard: "机载自主任务运行中", paused: "已暂停探索", navigate: "探索已暂停 · 选点导航中", finishing: "正在结束探索" };
    const progress = state.progress || {};
    const status = [mode[state.mode] || (state.capture ? "实时采集" : state.result ?
      (state.result.complete ? "可达视点探索完成" : "探索未完成，已保留采集数据") :
      this.run ? "等待任务状态" : state.activation ? "历史地图" :
      this.onAgent ? "发送“全局建图”启动自主探索" : "连接并解锁 Go2 后可启动全局建图")];
    if (state.capture) status.push(state.frames + " 帧");
    if (progress.observed_m2) status.push("已观测 " + progress.observed_m2 + " m²");
    if (progress.unvisited_views != null) status.push("候选视点 " + progress.unvisited_views);
    if (state.message) status.push(state.message);
    if (state.result?.error) status.push(state.result.error);
    if (state.native_task) {
      const task = state.native_task;
      status.push("任务 " + task.task_id.slice(0, 8), "阶段 " + task.phase);
      status.push(task.returned_home ? "已返回起点" : "机载结果可在重连后读取");
      if (state.mode === "onboard") status.push("关闭本页后机载任务继续运行");
    } else if (state.native_mapping) {
      status.push("机载采集 " + state.native_mapping.mapping_id.slice(0, 8));
      if (state.native_mapping.status === "capturing") status.push("关闭本页后采集继续，键盘行走停止");
    } else if (this.watch || this.run) status.push("任务执行期间请保持此页在前台");
    this.find(".ground-status").textContent = status.join(" · ");
    this.find(".ground-view").hidden = !this.grid;
    const xy = point => point.map(n => n.toFixed(2)).join(", ") + " m";
    this.find(".ground-pose").textContent = state.position ?
      xy(state.position) + " · 航向 " + Math.round(state.heading * 180 / Math.PI) + "°" : "定位未就绪";
    const stages = { planning: "等待停车", executing: "导航中", cancelled: "已取消", arrived: "已到达", failed: "导航失败" };
    this.find(".ground-hint").textContent = this.preview ?
      "目标 " + xy(this.preview.target) + (state.mode === "explore" ? " · 确认后暂停探索" : "") :
      goal ? [stages[goal.state], xy(goal.target), goal.error].filter(Boolean).join(" · ") :
      state.token ? "点击空闲区域预览路径，拖动平移，滚轮缩放" : state.native_task ?
      "机载地图已同步。结束后可下载并导入地图进行选点导航。" : "定位确认后可选点";
    this.draw();
    this.keyboard?.render();
  }

  bindCanvas() {
    const c = this.canvas;
    c.onpointerdown = e => {
      if (e.button !== 0) return;
      c.setPointerCapture(e.pointerId);
      this.drag = { x: e.clientX, y: e.clientY, pan: this.pan };
    };
    c.onpointermove = e => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      if (Math.hypot(dx, dy) > 4 || this.drag.moved) {
        this.drag.moved = true;
        this.pan = [this.drag.pan[0] + dx, this.drag.pan[1] + dy];
        this.draw();
      }
    };
    c.onpointercancel = () => { this.drag = null; };
    c.onpointerup = e => {
      if (!this.drag) return;
      const click = !this.drag.moved;
      this.drag = null;
      if (!click || !this.unproject || !this.state?.token || !this.button("cancel").hidden) return;
      const rect = c.getBoundingClientRect();
      this.perform("preview", this.unproject(e.clientX - rect.left, e.clientY - rect.top));
    };
    c.onwheel = e => {
      e.preventDefault();
      this.zoom(e.deltaY < 0 ? 1.2 : 1/1.2);
    };
    this.fit();
  }

  fit() { this.scale = 1; this.pan = [0,0]; this.draw(); }
  zoom(factor) {
    const scale = Math.max(0.5, Math.min(24, this.scale * factor));
    this.pan = this.pan.map(v => v * scale / this.scale);
    this.scale = scale;
    this.draw();
  }

  draw() {
    const grid = this.grid, s = this.state;
    const c = this.canvas, w = c.clientWidth, h = c.clientHeight;
    if (!grid || !s || !w || !h) return;
    let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
    for (const cells of [grid.free, grid.occupied]) for (const [x,y] of cells) {
      left = Math.min(left,x); right = Math.max(right,x+1);
      bottom = Math.min(bottom,y); top = Math.max(top,y+1);
    }
    const ratio = window.devicePixelRatio || 1;
    c.width = w * ratio; c.height = h * ratio;
    if (!Number.isFinite(left)) return;
    const ctx = c.getContext("2d"), m = grid.cell_m;
    ctx.scale(ratio,ratio);
    const px = this.scale * Math.min((w-30)/(right-left),(h-30)/(top-bottom));
    const ox = w/2 + this.pan[0] - px*(left+right)/2, oy = h/2 + this.pan[1] + px*(bottom+top)/2;
    const project = ([x,y]) => [ox + px*x/m, oy - px*y/m];
    this.unproject = (x,y) => [(x-ox)*m/px,(oy-y)*m/px];
    for (const [cells,color] of [[grid.free,"#a1d5bf"],[grid.occupied,"#424d56"]]) {
      ctx.fillStyle = color;
      for (const [x,y] of cells) ctx.fillRect(ox+x*px,oy-(y+1)*px,px+0.4,px+0.4);
    }
    const line = (points,color,width) => {
      if (!points?.length) return;
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = width;
      for (const p of points) ctx.lineTo(...project(p));
      ctx.stroke();
    };
    line(s.track,"#c79548",2.5);
    line(this.preview?.route || s.goal?.route,"#3155bc",2.8);
    line(s.local_route,"#087675",2);
    const target = this.preview?.target || s.goal?.target || s.exploration_target;
    if (target) {
      ctx.beginPath(); ctx.arc(...project(target),6,0,2*Math.PI);
      ctx.strokeStyle = "#b2412d"; ctx.lineWidth = 3; ctx.stroke();
    }
    if (s.position) {
      ctx.translate(...project(s.position)); ctx.rotate(-s.heading);
      ctx.fillStyle = "#154b73"; ctx.strokeStyle = "white"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(12,0); ctx.lineTo(-8,-7); ctx.lineTo(-5,0); ctx.lineTo(-8,7); ctx.closePath();
      ctx.fill(); ctx.stroke();
    }
  }
}
window.groundPanel = new GroundPanel(document.getElementById("ground-panel"));
