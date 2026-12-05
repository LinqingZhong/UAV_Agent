"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const clone = id => $(`#${id}`).content.firstElementChild.cloneNode(true);
const deviceCards = new Map();
const feeds = new Map();
const individualCards = new Map();
const mapCards = new Map();
const cameras = new Map();
const maps = new Map();
// An unavailable map asset must not prevent device discovery and reconnection.
const globalMapView = createGlobalMapView();
let surveyPanel = null;
const mapPalette = [[141, 187, 221], [232, 171, 148], [185, 169, 225], [144, 201, 182], [220, 198, 136], [225, 168, 196]];
let mapSnapshot = null;
let mapBusy = false;
let mapDevicesKey = "";
const pending = new Set();
const uncertainBackends = new Set();
const backendNames = { native: "Native", ego_planner: "EGO Planner", captain: "Captain" };
const axes = [
  { key: "x", label: "前后", negative: "后退", positive: "前进" },
  { key: "y", label: "平移", negative: "左移", positive: "右移", sign: -1 },
  { key: "yaw", label: "转向", negative: "左转", positive: "右转", sign: -1 },
  { key: "z", label: "升降", negative: "下降", positive: "上升" },
];
const commandAxes = ["x", "y", "z", "yaw"];
const keyMap = {
  w: ["x", 1], s: ["x", -1], a: ["y", 1], d: ["y", -1],
  q: ["yaw", 1], e: ["yaw", -1], r: ["z", 1], f: ["z", -1],
  ArrowUp: ["x", 1], ArrowDown: ["x", -1], ArrowLeft: ["y", 1], ArrowRight: ["y", -1],
};
const heldKeys = new Set();
let devices = [];
let movement = null;
let gesture = null;
let pollBusy = false;
let lastSequence = 0;
let noticeTimer;

function notify(message, error = false) {
  const notice = $("#notice");
  clearTimeout(noticeTimer);
  notice.textContent = message;
  notice.classList.toggle("error", error);
  notice.hidden = false;
  noticeTimer = setTimeout(() => { notice.hidden = true; }, error ? 6500 : 2800);
}

async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

async function send(action, ids, fields = {}, options = {}) {
  if (!ids.length) return [];
  const { results } = await request("/api/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, ids, ...fields }),
    ...options,
  });
  const errors = results.filter(result => !result.ok);
  if (errors.length) {
    throw new Error(errors.map(result => `${result.id} · ${result.error}`).join("；"));
  }
  return results;
}

function sequence() {
  lastSequence = Math.max(lastSequence + 1, Date.now() * 1000);
  return lastSequence;
}

function getDevice(id) {
  return devices.find(device => device.id === id);
}

function members(scope) {
  if (scope === "group") {
    return devices.filter(device => device.linked && device.sdk && device.online && device.enabled && !device.agent_busy);
  }
  const device = getDevice(scope);
  return device && device.enabled && device.online && !device.agent_busy ? [device] : [];
}

function canMove(targets, capability, axis, execution = "live") {
  return targets.length > 0 && targets.every(device => {
    const ready = device.provider === "unitree" && capability === "velocity" ? device.chassis?.manual_ready
      : device.localised && (device.motion_ready || (device.provider === "unitree" && capability === "waypoint"
          && execution === "preview" && device.action_available));
    return ready && device.capabilities.includes(capability) && device.job?.status !== "running"
      && (!axis || device.axes.includes(axis));
  });
}

function canTakeoff(device) {
  const batteryReady = device.min_takeoff_battery == null
    || (Number.isFinite(device.battery) && device.battery >= device.min_takeoff_battery);
  return device.enabled && device.online && device.localised && device.landed_state === 1
    && !device.armed && batteryReady && device.job?.status !== "running" && !pending.has(device.id);
}

function flightTargets() {
  const flight = devices.filter(device => device.capabilities.includes("flight"));
  const active = flight.filter(device => device.linked && device.sdk && device.online && !device.agent_busy);
  return {
    configured: flight.length > 0,
    takeoff: active.filter(device => device.enabled),
    landing: active.filter(device => device.armed),
  };
}

function renderGroupFlight() {
  const { configured, takeoff, landing } = flightTargets();
  $("#group-flight").hidden = !configured;
  $("#group-takeoff").disabled = !takeoff.length || !takeoff.every(canTakeoff);
  const landingReady = landing.length && !landing.some(device => pending.has(device.id));
  $("#group-land").disabled = !landingReady;
  $("#group-land-smooth").disabled = !landingReady;
  const labels = [];
  if (takeoff.length && takeoff.every(canTakeoff)) labels.push(`起飞 ${takeoff.map(device => device.id).join("、")}`);
  if (landing.length) labels.push(`降落 ${landing.map(device => device.id).join("、")}`);
  $("#group-flight-targets").textContent = labels.join(" · ") || "等待无人机上线并解锁控制";
}

function groupFlight(action) {
  const { takeoff, landing } = flightTargets();
  const launching = action === "takeoff";
  const targets = launching ? takeoff : landing;
  if (launching && !targets.every(canTakeoff)) return;
  clearInputs();
  perform(action, targets.map(device => device.id), launching ? { height: $("#group-height").valueAsNumber } : {});
}

function release() {
  if (!movement) return;
  const { ids } = movement;
  movement = null;
  send("release", ids, { seq: sequence() }, { keepalive: true }).catch(error => notify(error.message, true));
}

function clearInputs() {
  heldKeys.clear();
  if (gesture) {
    gesture.button.style.setProperty("--wheel-offset", "0%");
    gesture = null;
  }
  release();
}

async function heartbeat() {
  const active = movement;
  if (!active || active.waiting) return;
  active.waiting = true;
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), 640);
  try {
    await send("jog", active.ids, { axes: active.values, gesture: active.gesture, seq: sequence() }, { signal: timeout.signal });
  } catch (error) {
    if (movement === active) {
      clearInputs();
      notify(error.name === "AbortError" ? "控制心跳超时，已停止发送移动指令" : error.message, true);
    }
  } finally {
    clearTimeout(timer);
    active.waiting = false;
  }
}

function move(scope, values) {
  const targets = members(scope);
  const allowed = commandAxes.every((axis, index) => !values[index] || canMove(targets, "velocity", axis));
  if (!values.some(Boolean) || !allowed) {
    release();
    return;
  }
  const ids = targets.map(device => device.id);
  if (movement && (movement.scope !== scope || movement.ids.join() !== ids.join())) release();
  if (movement) {
    movement.values = values;
  } else {
    movement = { scope, values, ids, waiting: false, gesture: sequence() };
    heartbeat();
  }
}

function makeWheel(axis, scope) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "wheel";
  button.setAttribute("aria-label", `${axis.label}滚轮`);
  button.innerHTML = '<span class="wheel-axis"></span><span class="wheel-track"><i class="wheel-cursor"></i></span>'
    + '<span class="wheel-labels"><span></span><span></span></span>';
  $(".wheel-axis", button).textContent = axis.label;
  $(".wheel-labels span:first-child", button).textContent = axis.negative;
  $(".wheel-labels span:last-child", button).textContent = axis.positive;
  button.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !canMove(members(scope), "velocity", axis.key)) return;
    event.preventDefault();
    clearInputs();
    gesture = { button, pointerId: event.pointerId, start: event.clientX };
    button.setPointerCapture(event.pointerId);
  });
  button.addEventListener("pointermove", event => {
    if (gesture?.button !== button || gesture.pointerId !== event.pointerId) return;
    const distance = (event.clientX - gesture.start) / (button.clientWidth * 0.38);
    const amount = Math.abs(distance) < 0.13 ? 0 : Math.max(-1, Math.min(1, distance));
    const values = [0, 0, 0, 0];
    values[commandAxes.indexOf(axis.key)] = amount * (axis.sign ?? 1);
    button.style.setProperty("--wheel-offset", `${amount * 38}%`);
    move(scope, values);
  });
  const end = event => {
    if (gesture?.button === button && gesture.pointerId === event.pointerId) clearInputs();
  };
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(name, end);
  return button;
}

function makeControls(scope) {
  const root = clone("controls-template");
  const wheels = new Map(axes.map(axis => [axis.key, makeWheel(axis, scope)]));
  $(".wheels", root).append(...wheels.values());
  const form = $(".waypoint", root);
  const ranges = [...form.querySelectorAll("input")];
  const go2Mode = $(".go2-execution", form);
  const execution = $("select", go2Mode);
  const submit = $("button", form);
  function offset() {
    return ranges.map(input => input.disabled ? 0 : input.valueAsNumber);
  }
  function refresh() {
    const targets = members(scope);
    go2Mode.hidden = !targets.some(device => device.provider === "unitree");
    if (go2Mode.hidden) execution.value = "live";
    submit.textContent = go2Mode.hidden ? "执行航点" : execution.value === "live" ? "执行航点（Go2 实机）" : "执行航点（Go2 预览）";
    for (const [axis, button] of wheels) button.disabled = !canMove(targets, "velocity", axis);
    ranges.forEach((input, index) => {
      input.disabled = !canMove(targets, "waypoint", commandAxes[index], execution.value);
      $("output", input.parentElement).textContent = (input.disabled ? 0 : input.valueAsNumber).toFixed(2);
    });
    submit.disabled = !offset().some(Boolean);
  }
  form.addEventListener("input", refresh);
  form.addEventListener("submit", event => {
    event.preventDefault();
    const values = offset();
    if (!values.some(Boolean)) return;
    clearInputs();
    perform("waypoint", members(scope).map(device => device.id), {
      offset: values, go2_execution: execution.value, task_id: crypto.randomUUID()
    });
  });
  return { root, refresh, offset };
}

async function perform(action, ids, fields = {}) {
  if (!ids.length || ids.some(id => pending.has(id))) return;
  for (const id of ids) pending.add(id);
  render();
  try {
    await send(action, ids, fields);
    return true;
  } catch (error) {
    if (action === "set_backend" && (error instanceof TypeError || error.name === "AbortError")) {
      for (const id of ids) uncertainBackends.add(id);
    }
    notify(error.message, true);
  } finally {
    for (const id of ids) pending.delete(id);
    poll();
    render();
  }
}

function colorize(node, device) {
  node.style.setProperty("--device-color", device.color);
  return node;
}

function go2JobText(job) {
  if (!job) return "";
  const phases = { submitting: "等待接单", tracking: "跟踪中", succeeded: "终点已到达并停稳",
    canceled: "已取消", aborted: "已中止", cancel_requested: "正在取消", cancel_unconfirmed: "取消未确认", failed: "失败" };
  const index = job.current_waypoint;
  return [job.id, job.params?.execution === "live" ? "实机" : "预览", phases[job.phase] || job.status,
    index == null ? "" : `航点 ${index + 1}/${job.total_waypoints}`,
    job.result?.missed_waypoints?.length ? "未完成航点 "+job.result.missed_waypoints.map(i=>i+1).join("、") : "",
    job.odom_motion ? "里程计已确认运动" : "", job.drive_stop_reason || job.error?.message].filter(Boolean).join(" · ");
}

function go2Telemetry(d) {
  const battery = d.monitor?.battery, motion = d.monitor?.motion;
  const fmt = (v, digits) => Number.isFinite(v) ? v.toFixed(digits) : "—";
  const xyz = (v, digits) => v?.map(n => fmt(n, digits)).join(", ") || "—";
  return [battery?.age_s < 2 ? `电池 ${fmt(battery.soc_pct, 0)}% / ${fmt(battery.bus_voltage_v, 2)} V` : "等待电池数据",
    motion?.age_s < 2 ? `模式 ${motion.mode} / 步态 ${motion.gait_type} · 运动故障码 ${motion.error_code} · 机身高度 ${fmt(motion.body_height_m, 2)} m · 速度 ${xyz(motion.velocity_mps, 2)} m/s · 姿态 ${xyz(motion.rpy_deg, 1)}°` : "等待运动状态",
    d.localised ? `位置 ${xyz(d.position, 2)} m` : "等待定位",
    d.chassis?.ready && d.chassis?.lease_confirmed ? "底盘就绪 · 租约已确认" : d.chassis?.reason || "底盘未就绪",
    d.online && d.chassis?.front_guard ? (Number.isFinite(d.chassis.front_guard.clearance_m)
      ? `前向读数 ${fmt(d.chassis.front_guard.range_m, 2)} m · 机头净距约 ${fmt(d.chassis.front_guard.clearance_m, 2)} m${d.chassis.front_guard.blocked ? " · 手动前进受限" : ""}`
      : "前向无有效读数 · 雷达停车未触发") : "",
    d.job?.status !== "running" ? d.chassis?.manual_stop_reason : "",
    go2JobText(d.job)].filter(Boolean).join(" · ");
}

function makeGo2Route(id) {
  const root = clone("go2-route-template");
  const { entry, dx, dy, frame, execution, points } = root.elements;
  const toggleKeys = $(".go2-keys", root), keysHelp = $(".go2-keys-help", root);
  toggleKeys.onclick = () => {
    clearInputs();
    const select = $("#keyboard-target");
    select.value = select.value === id ? "" : id;
    toggleKeys.blur();
    render();
  };
  const submit = $("button[type=submit]", root), cancel = $(".cancel-route", root);
  const storageKey = "fleet-go2-route:" + id;
  let retry = JSON.parse(sessionStorage.getItem(storageKey) || "null");
  if (retry) {
    entry.value = "route";
    frame.value = retry.frame;
    execution.value = retry.execution;
    points.value = retry.points.map(p => p.join(", ")).join("\n");
  }
  function forget() {
    retry = null;
    sessionStorage.removeItem(storageKey);
  }
  function refresh() {
    const d = getDevice(id);
    if (!d) return;
    if (retry && d.job?.params?.task_id === retry.task_id) forget();
    const live = execution.value === "live";
    const running = d.job?.status === "running";
    const busy = pending.has(id);
    const keyTarget = $("#keyboard-target").value;
    const keyboardOn = keyTarget === id || (keyTarget === "group" && d.enabled);
    toggleKeys.disabled = keyTarget !== id && (!d.enabled || !d.chassis?.manual_ready || !d.capabilities.includes("velocity") || busy || running);
    toggleKeys.textContent = keyTarget === id ? "关闭实机键盘" : "启用单机键盘";
    toggleKeys.setAttribute("aria-pressed", String(keyTarget === id));
    keysHelp.hidden = !keyboardOn;
    const quick = entry.value === "offset";
    $(".go2-offset", root).hidden = !quick;
    $(".route-frame", root).hidden = $(".route-points", root).hidden = quick;
    for (const field of [entry, ...execution]) field.disabled = busy;
    points.disabled = frame.disabled = quick || busy;
    for (const field of [dx, dy]) {
      field.disabled = !quick || busy;
      $("output", field.parentElement).value = field.valueAsNumber.toFixed(2);
    }
    submit.disabled = busy || running || keyboardOn || !d.enabled || !d.action_available || !d.localised
      || (live && !d.motion_ready) || (quick && !dx.valueAsNumber && !dy.valueAsNumber);
    submit.textContent = retry ? "重试同一任务" : live ? "提交实机航点" : "提交预览路线";
    cancel.disabled = busy || !running;
    $(".route-help", root).textContent = quick ? "相对位移（米），正值向前、向左。" : frame.value === "map" ? "地图坐标，z 填目标处的机身高度。" : "各点共用开始时的原点和朝向；x 向前、y 向左，平地 z 填 0。";
  }
  root.addEventListener("input", () => { forget(); refresh(); });
  root.addEventListener("submit", async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const quick = entry.value === "offset";
    const rows = quick ? [[dx.value, dy.value, "0"]]
      : points.value.trim().split(/\r?\n/).map(line => line.trim().split(/\s*[,，]\s*|\s+/));
    if (rows.some(row => row.length !== 3 || row.some(v => !v || !Number.isFinite(Number(v))))) {
      notify("每行需要填写三个有限数值 x, y, z", true);
      return;
    }
    retry ??= { frame: quick ? "base_link" : frame.value, execution: execution.value, points: rows.map(row => row.map(Number)), task_id: crypto.randomUUID() };
    sessionStorage.setItem(storageKey, JSON.stringify(retry));
    if (await perform("go2_route", [id], { route: retry })) forget();
    refresh();
  });
  cancel.onclick = () => perform("hover", [id]);
  return { root, refresh };
}

// The top-down view receives voxel centers, so floor echoes can straddle two height bins.
function go2FloorCutoff(map, motion) {
  const pose = map.position, voxel = map.voxel_m;
  if (!Array.isArray(pose) || !pose.every(Number.isFinite) || !Number.isFinite(pose[2]) || !(voxel > 0)) return null;
  const measured = motion?.age_s < .5 && Number.isFinite(motion.body_height_m)
    && motion.body_height_m > .1 && motion.body_height_m < .6;
  const estimate = pose[2] - (measured ? motion.body_height_m : .29);
  const bands = new Map();
  for (const [x, y, z] of map.occupied) {
    if (Math.abs(z - estimate) <= voxel && Math.hypot(x - pose[0], y - pose[1]) <= 1.5) {
      bands.set(z, (bands.get(z) || 0) + 1);
    }
  }
  let floor = estimate, best = 0;
  for (const [z, count] of bands) {
    if (count > best) {
      best = count;
      floor = Math.max(z - voxel / 2, Math.min(z + voxel / 2, estimate));
    }
  }
  if (best < 6 && !measured) return null;
  return (best < 6 ? estimate : floor) + voxel / 2 + .03;
}

const go2Trails = new WeakMap();

function drawGo2Plan(root, device) {
  const canvas = $("canvas", root), g = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(w * ratio), ch = Math.round(h * ratio);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  g.setTransform(cw / w, 0, 0, ch / h, 0, 0);
  g.clearRect(0, 0, w, h);
  const map = mapSnapshot?.local_maps?.[device.id];
  const lidar = map?.status === "ready" && map.frame_id === "odom" && performance.now() - mapReadAt < 4000;
  const floorCutoff = lidar ? go2FloorCutoff(map, device.monitor?.motion) : null;
  const running = device.job?.status === "running";
  const plan = running && device.job.planner_map?.frame === "odom" ? device.job.planner_map : null;
  const pair = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
  const pose = device.localised && pair(device.position) ? device.position : (lidar ? map.position : null);
  const target = plan?.target;
  const global = (plan?.global || []).filter(pair), local = (plan?.local || []).filter(pair);
  const focus = [pose, target, ...global, ...local].filter(pair);
  const mode = device.job?.params?.execution === "live" ? "实机" : "规划预览";
  $(".plan-state", root).textContent = [
    running ? mode + (global.length || local.length ? " · 规划中" : " · 等待规划路径") : "等待航点任务",
    !lidar ? "等待雷达图" : floorCutoff === null ? "等待地面高度" : ""
  ].filter(Boolean).join(" · ");
  if (!focus.length) {
    g.fillStyle = "#685f4f"; g.font = "14px sans-serif"; g.fillText("等待定位或规划数据", 16, h - 16); return;
  }
  const xs = focus.map(p => p[0]), ys = focus.map(p => p[1]);
  const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys);
  const scale = Math.min((w-52)/Math.max(4, xmax-xmin), (h-52)/Math.max(4, ymax-ymin));
  if (!(scale > 0)) return;
  const X = x => w/2 + (x - (xmin+xmax)/2)*scale;
  const Y = y => h/2 - (y - (ymin+ymax)/2)*scale;
  const step = 10 ** Math.ceil(Math.log10(28/scale));
  const pixels = step*scale;
  g.strokeStyle = "#e7e0cf"; g.lineWidth = 1; g.beginPath();
  for (let x = ((X(0)%pixels)+pixels)%pixels; x<w; x+=pixels) { g.moveTo(x,0); g.lineTo(x,h); }
  for (let y = ((Y(0)%pixels)+pixels)%pixels; y<h; y+=pixels) { g.moveTo(0,y); g.lineTo(w,y); }
  g.stroke();
  if (floorCutoff !== null) {
    g.fillStyle = "#78449c";
    const size = Math.max(2, Math.round(scale * map.voxel_m * .84));
    for (const [x, y, z] of map.occupied) {
      if (z > floorCutoff) g.fillRect(Math.round(X(x)-size/2), Math.round(Y(y)-size/2), size, size);
    }
  }
  if (lidar && device.localised && pair(pose)) {
    let trail = go2Trails.get(root);
    if (!trail || trail.epoch !== map.epoch) {
      trail = { epoch: map.epoch, points: [] };
      go2Trails.set(root, trail);
    }
    const previous = trail.points[trail.points.length - 1];
    if (!previous || Math.hypot(previous[0]-pose[0], previous[1]-pose[1]) > .025) {
      trail.points.push(pose.slice(0, 2));
      if (trail.points.length > 200) trail.points.shift();
    }
    g.save(); g.beginPath(); g.strokeStyle = "#397461"; g.lineWidth = 1.5; g.setLineDash([4, 3]);
    trail.points.forEach(([x,y],i) => i ? g.lineTo(X(x),Y(y)) : g.moveTo(X(x),Y(y)));
    g.stroke(); g.restore();
  }
  for (const [points, color, width] of [[global,"#2359a1",4],[local,"#bc580e",2.5]]) {
    g.strokeStyle=color; g.lineWidth=width; g.beginPath();
    points.forEach(([x,y],i) => i ? g.lineTo(X(x),Y(y)) : g.moveTo(X(x),Y(y))); g.stroke();
  }
  if (pair(target)) {
    g.beginPath(); g.arc(X(target[0]),Y(target[1]),7,0,2*Math.PI); g.strokeStyle="#923548"; g.lineWidth=3; g.stroke();
  }
  if (pair(pose)) {
    g.save(); g.translate(X(pose[0]),Y(pose[1])); g.fillStyle="#164e42"; g.beginPath();
    if (lidar && Number.isFinite(map.heading)) {
      g.rotate(-map.heading); g.moveTo(9,0); g.lineTo(-6,-5); g.lineTo(-4,0); g.lineTo(-6,5); g.closePath();
    } else { g.arc(0,0,4,0,2*Math.PI); }
    g.fill(); g.restore();
  }
  g.fillStyle="#524c40"; g.font="12px sans-serif"; g.fillText("每格 "+step+" m",9,h-8);
}

function deviceTile(device) {
  const node = colorize(clone("device-template"), device);
  $("h3", node).textContent = device.id;
  $(".device-address", node).textContent = [device.name, device.interface, device.address].filter(Boolean).join(" · ");
  const switches = new Map([...node.querySelectorAll("[data-switch]")].map(button => [button.dataset.switch, button]));
  for (const [action, button] of switches) {
    button.addEventListener("click", () => {
      clearInputs();
      perform(action, [device.id], { on: button.getAttribute("aria-checked") !== "true" });
    });
  }
  const choice = $(".backend-choice", node);
  const apply = $(".backend-apply", node);
  choice.addEventListener("change", () => {
    const current = getDevice(device.id);
    if (current) updateDevice(current);
  });
  apply.addEventListener("click", () => {
    const current = getDevice(device.id);
    if (!current || apply.disabled) return;
    if (current.sdk && !window.confirm(`切换 ${device.id} 到 ${backendNames[choice.value]} 会重启机上 SDK。继续？`)) return;
    clearInputs();
    perform("set_backend", [device.id], { backend: choice.value, running: current.sdk });
  });
  $("#devices").append(node);
  return { node, switches, choice, apply };
}

function updateDevice(device) {
  if (!deviceCards.has(device.id)) deviceCards.set(device.id, deviceTile(device));
  const card = deviceCards.get(device.id);
  const { node, switches, choice, apply } = card;
  const busy = pending.has(device.id);
  const backendPending = device.backend_pending || uncertainBackends.has(device.id);
  const states = { connect: device.linked, sdk: device.sdk, control: device.enabled };
  const disabled = {
    connect: (device.can_start && device.sdk) || device.enabled,
    sdk: backendPending || !device.linked || !device.can_start
      || (device.sdk && device.online && (device.landed_state !== 1 || device.armed)),
    control: backendPending || !device.controllable || (!device.enabled && (!device.online || !(device.localised || device.chassis?.manual_ready))),
  };
  for (const [action, button] of switches) {
    button.setAttribute("aria-checked", states[action]);
    button.disabled = busy || disabled[action] || Boolean(device.agent_busy && (action !== "connect" || device.linked));
  }
  const options = device.backend_options || [];
  $(".device-backend", node).hidden = !options.length && !backendPending;
  for (const option of choice.options) option.disabled = !options.includes(option.value);
  if (card.configuredBackend !== device.configured_backend) {
    card.configuredBackend = device.configured_backend;
    choice.value = options.includes(device.configured_backend) ? device.configured_backend : "";
  }
  const canSwitch = options.length > 0 && device.linked && !busy && !backendPending && !device.enabled && !device.agent_busy
    && device.job?.status !== "running" && (!device.sdk || (device.online && device.landed_state === 1 && !device.armed));
  choice.disabled = !canSwitch;
  apply.disabled = !canSwitch || !options.includes(choice.value) || choice.value === device.configured_backend;
  const runningBackend = backendNames[device.backend] || (device.sdk ? "待确认" : "SDK 已停止");
  const savedBackend = backendNames[device.configured_backend] || "待确认";
  const planner = device.backend === "ego_planner"
    ? (device.planner_ready ? " · EGO 规划器就绪" : " · EGO 规划器未就绪") : "";
  const upgrade = options.length && !options.includes("ego_planner") ? " · 机上 SDK 版本不支持 EGO Planner" : "";
  $(".backend-status", node).textContent = backendPending
    ? "切换结果待确认" : `运行 ${runningBackend} · 保存 ${savedBackend}${planner}${upgrade}`;
  $(".device-state", node).textContent = device.kind === "drone" ? "无人机" : device.kind === "dog" ? "机器狗" : device.kind;
  const battery = Number.isFinite(device.battery) ? `${Math.round(device.battery * 100)}%` : "";
  $(".device-status", node).textContent = busy ? "处理中…" : device.online
    ? [device.mode, battery, device.localised ? "" : "定位异常", device.armed ? "飞控已解锁" : ""].filter(Boolean).join(" · ")
    : device.linked ? (device.sdk ? "等待 SDK 遥测" : "已连接 · SDK 未运行") : "未连接";
  // Older services retain transport errors even after telemetry has recovered.
  const note = device.agent_busy ? "Agent 任务占用设备，请在 Agent 页面中止或降落。"
    : device.online && device.note?.startsWith("SDK 无响应") ? "" : device.note;
  $(".device-note", node).textContent = note;
  $(".device-note", node).hidden = !note;
  if (device.provider === "unitree" && device.online) $(".device-status", node).textContent = go2Telemetry(device);
}

function makeCamera(device) {
  const card = colorize(clone("camera-template"), device);
  $("b", card).textContent = device.id;
  $("img", card).alt = `${device.id} 相机`;
  return card;
}

function showCamera(card, device) {
  const url = cameras.get(device.id)?.url;
  const ready = device.online && device.capabilities.includes("camera") && url;
  const image = $("img", card);
  if (ready && image.getAttribute("src") !== url) image.src = url;
  image.hidden = !ready;
  const placeholder = $(".camera-placeholder", card);
  placeholder.hidden = Boolean(ready);
  placeholder.textContent = !device.capabilities.includes("camera") ? "无相机" : device.sdk ? "等待相机" : "SDK 未运行";
  $(".view-status", card).textContent = device.gimbal_warning || (ready ? "实时" : "");
}

let mapReadAt = -Infinity;

function makeIndividual(device) {
  const root = colorize(clone("individual-template"), device);
  $("h3", root).textContent = device.id;
  const camera = makeCamera(device);
  $(".individual-camera", root).append(camera);
  const controls = device.provider === "unitree" ? makeGo2Route(device.id) : makeControls(device.id);
  $(".individual-controls", root).append(controls.root);
  for (const button of root.querySelectorAll("[data-flight]")) {
    button.addEventListener("click", () => {
      clearInputs();
      const height = $(".height-label input", root).valueAsNumber;
      perform(button.dataset.flight, [device.id], { height });
    });
  }
  if (device.provider === "unitree") $(".individual-body", root).after(clone("go2-map-template"));
  $("#individual").append(root);
  return { root, camera, controls };
}

function updateIndividual(device) {
  if (!individualCards.has(device.id)) individualCards.set(device.id, makeIndividual(device));
  const { root, camera, controls } = individualCards.get(device.id);
  const flight = device.capabilities.includes("flight");
  $(".flight-buttons", root).hidden = !flight;
  for (const button of root.querySelectorAll("[data-flight]")) {
    button.disabled = pending.has(device.id) || (button.dataset.flight === "takeoff"
      ? !canTakeoff(device)
      : !device.armed);
  }
  const jobs = { takeoff: "起飞", hover: "停止移动", move_by: "航点", land: "降落", land_smooth: "平稳降落" };
  const jobText = { running: "执行中", done: "完成", error: "失败" };
  const waypointAcknowledged = device.job?.op === "move_by" && device.job.status === "done";
  $(".individual-status", root).textContent = device.job
    ? `${jobs[device.job.op] || device.job.op} · ${waypointAcknowledged ? "SDK 已回执" : (jobText[device.job.status] || device.job.status)}`
    : flight ? (device.motion_ready ? "空中" : "地面 · 可起飞") : (device.motion_ready ? "可移动" : "等待设备就绪");
  showCamera(camera, device);
  if (device.provider === "unitree") drawGo2Plan($(".go2-plan-map", root), device);
  if (device.provider === "unitree") $(".individual-status", root).textContent = go2JobText(device.job)
    || (device.enabled ? "等待提交航点" : "解锁设备控制后可提交航点");
  controls.refresh();
}

function removeAbsent(entries, ids, cleanup) {
  for (const [id, value] of entries) {
    if (!ids.has(id)) {
      cleanup(value);
      entries.delete(id);
    }
  }
}

function mixMapColors(ids, colors) {
  const sums = [0, 0, 0];
  let count = 0;
  for (const id of ids) {
    const color = colors.get(id);
    if (!color) continue;
    for (let i = 0; i < sums.length; i++) sums[i] += color[i];
    count++;
  }
  if (!count) return "#b9cbd7";
  const density = Math.min(1.2, 1 + 0.1 * (count - 1));
  return `rgb(${sums.map(sum => Math.round(255 - (255 - sum / count) * density)).join(", ")})`;
}

function createGlobalMapView() {
  try {
    return typeof VoxelView === "function" ? new VoxelView($("#fleet-map")) : null;
  } catch (error) {
    console.warn("三维地图初始化失败", error);
    return null;
  }
}

function renderMaps() {
  if (!globalMapView) {
    $("#map-frame").textContent = "地图组件加载失败，设备仍可连接；请重启本地控制台服务后刷新";
    return;
  }
  try {
    renderMapData();
  } catch (error) {
    $("#map-frame").textContent = "三维地图绘制失败，设备连接不受影响";
    console.warn("三维地图绘制失败", error);
  }
}

function renderMapData() {
  const global = mapSnapshot?.global_map;
  const local = mapSnapshot?.local_maps || {};
  const colors = new Map(devices.map((device, index) => [device.id, mapPalette[index % mapPalette.length]]));
  const fills = new Map();
  const fillFor = ids => {
    const key = ids.join("\0");
    if (!fills.has(key)) fills.set(key, mixMapColors(ids, colors));
    return fills.get(key);
  };
  const withMaps = devices.filter(device => device.linked &&
    (device.capabilities.includes("map3d") || device.capabilities.includes("map")));
  removeAbsent(mapCards, new Set(withMaps.map(device => device.id)), ({ node, view }) => {
    view.dispose();
    node.remove();
  });

  const contributors = new Set();
  const cells = (global?.occupied || []).map(([x, y, z, ids]) => {
    ids.forEach(id => contributors.add(id));
    return [x, y, z, fillFor(ids)];
  });
  const positions = Object.entries(global?.positions || {})
    .filter(([id]) => getDevice(id)?.linked)
    .map(([id, pose]) => ({ ...pose, id }));
  positions.forEach(({ id }) => contributors.add(id));
  $("#map-legend").replaceChildren(...devices.filter(device => contributors.has(device.id)).map(device => {
    const node = document.createElement("span");
    node.style.setProperty("--device-color", fillFor([device.id]));
    node.className = "device-label";
    const dot = document.createElement("i");
    dot.className = "device-dot";
    node.append(dot, device.id);
    return node;
  }));
  $("#map-frame").textContent = global?.count
    ? `${global.count.toLocaleString()} 个体素${global.anchor ? ` · ${global.anchor} 坐标` : ""}`
    : "等待地图数据";
  globalMapView.set(cells, positions, global?.voxel_m, "等待已对齐的占据数据");

  for (const device of withMaps) {
    if (!mapCards.has(device.id)) {
      const node = colorize(clone("map-template"), device);
      $("h3", node).textContent = device.id;
      const canvas = $("canvas", node);
      canvas.setAttribute("aria-label", `${device.id} 三维局部占据图`);
      canvas.title = "拖动旋转，滚轮缩放，双击复位";
      $("#device-maps").append(node);
      mapCards.set(device.id, { node, view: new VoxelView(canvas) });
    }
    const { node, view } = mapCards.get(device.id);
    const frame = local[device.id];
    const canvas = $("canvas", node);
    const image = $(".map-image", node);
    const url = maps.get(device.id)?.url;
    const ready = frame?.status === "ready";
    const status = { offline: "地图离线", stale: "定位或点云已过期", waiting: "等待局部图", unavailable: "设备地图接口未就绪" };
    const label = frame?.alignment === "reset" ? "定位已重置，待重新对齐"
      : frame?.alignment === "uncalibrated" ? "待标定全局位姿"
      : `${(frame?.occupied?.length || 0).toLocaleString()} 个体素`;
    $(".coordinates", node).textContent = ready ? label : status[frame?.status] || "等待局部图";
    canvas.hidden = !device.capabilities.includes("map3d") || (!ready && Boolean(url));
    const localColor = fillFor([device.id]);
    node.style.setProperty("--device-color", localColor);
    const localCells = (frame?.occupied || []).map(([x, y, z]) => [x, y, z, localColor]);
    const marker = ready && frame.position
      ? [{ id: device.id, position: frame.position, heading: frame.heading }]
      : [];
    view.set(localCells, marker, frame?.voxel_m, "等待局部占据数据");
    image.hidden = !url || !canvas.hidden;
    if (url && !image.hidden && image.getAttribute("src") !== url) image.src = url;
  }
}

async function pollMaps() {
  if (!globalMapView || mapBusy || document.hidden) return;
  mapBusy = true;
  try {
    mapSnapshot = await request("/api/maps", { signal: AbortSignal.timeout(2500) });
    mapReadAt = performance.now();
    renderMaps();
  } catch {
    // The 3D map is independent of command and telemetry polling.
  } finally {
    mapBusy = false;
  }
}

function render() {
  $("#group-individual-waypoints").disabled = members("group").length < 2;
  const linked = devices.filter(device => device.linked);
  const controlled = devices.filter(device => device.enabled && device.online && !device.agent_busy);
  const individuals = devices.filter(device => device.online && !device.agent_busy && (device.enabled || (device.provider === "unitree" && device.linked)));
  const mapKey = linked.map(device => `${device.id}:${device.online}`).join("|");
  if (mapKey !== mapDevicesKey) {
    mapDevicesKey = mapKey;
    renderMaps();
  }
  for (const device of devices) updateDevice(device);
  surveyPanel?.updateDevices(devices);
  $("#device-count").textContent = devices.length;
  $("#connection-count").textContent = linked.length;
  $("#control-count").textContent = controlled.length;
  $("#connection-dot").classList.toggle("online", linked.length > 0);
  $("#environment").hidden = !devices.some(device => device.provider === "demo");
  $("#camera-count").textContent = linked.length ? `${linked.length} 台已连接` : "";
  $("#feeds-empty").hidden = linked.length > 0;
  $("#individual-empty").hidden = individuals.length > 0;
  removeAbsent(feeds, new Set(linked.map(device => device.id)), node => node.remove());
  removeAbsent(individualCards, new Set(individuals.map(device => device.id)), ({ root }) => root.remove());
  for (const device of linked) {
    if (!feeds.has(device.id)) {
      const node = makeCamera(device);
      feeds.set(device.id, node);
      $("#feeds").append(node);
    }
    showCamera(feeds.get(device.id), device);
  }
  for (const device of individuals) updateIndividual(device);
  $("#group-targets").textContent = controlled.length ? controlled.map(device => device.id).join(" · ") : "解锁设备控制后可编组";
  $("#group-hold").disabled = !controlled.some(canStop);
  renderGroupFlight();
  const select = $("#keyboard-target");
  const selected = select.value;
  const selectable = controlled.filter(device => device.capabilities.includes("velocity")).map(device => device.id);
  const groupVelocity = controlled.length > 0 && controlled.length === selectable.length;
  select.options[1].disabled = !groupVelocity;
  if (selectable.join() !== [...select.options].slice(2).map(option => option.value).join()) {
    while (select.options.length > 2) select.remove(2);
    for (const id of selectable) select.add(new Option(id, id));
    select.value = selectable.includes(selected) || (selected === "group" && groupVelocity) ? selected : "";
  } else if (selected === "group" && !groupVelocity) {
    select.value = "";
  }
  groupControls.refresh();
}

async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    const result = await request("/api/fleet");
    devices = result.devices;
    for (const device of devices) {
      if (device.linked && !pending.has(device.id) && device.configured_backend) uncertainBackends.delete(device.id);
    }
    $("#config-changed").hidden = result.config_changed !== true;
    $("#source-changed").hidden = result.source_changed !== true;
    if (movement && movement.ids.some(id => !canMove(members(id), "velocity"))) clearInputs();
    render();
  } catch (error) {
    clearInputs();
    notify(error.message, true);
  } finally {
    pollBusy = false;
  }
}

async function fetchMedia(device, cache, endpoint) {
  if (!cache.has(device.id)) cache.set(device.id, {});
  const entry = cache.get(device.id);
  if (entry.loading) return;
  entry.loading = true;
  try {
    const response = await fetch(`/api/${endpoint}/${device.id}`, { signal: AbortSignal.timeout(2900) });
    if (!response.ok) {
      if (entry.url) URL.revokeObjectURL(entry.url);
      entry.url = null;
      return;
    }
    const blob = await response.blob();
    if (cache.get(device.id) !== entry) return;
    if (entry.url) URL.revokeObjectURL(entry.url);
    entry.url = URL.createObjectURL(blob);
    if (endpoint === "camera") {
      const card = feeds.get(device.id);
      if (card) showCamera(card, device);
      const individual = individualCards.get(device.id);
      if (individual) showCamera(individual.camera, device);
    }
  } catch {
    if (entry.url) URL.revokeObjectURL(entry.url);
    entry.url = null;
  } finally {
    entry.loading = false;
  }
}

function updateMedia(cache, capability) {
  if (document.hidden) return;
  const active = devices.filter(device => device.online && device.capabilities.includes(capability));
  removeAbsent(cache, new Set(active.map(device => device.id)), ({ url }) => { if (url) URL.revokeObjectURL(url); });
  for (const device of active) fetchMedia(device, cache, capability);
}

function keyboardValue(scope) {
  const targets = members(scope);
  const values = [0, 0, 0, 0];
  for (const key of heldKeys) {
    const [axis, direction] = keyMap[key];
    if (canMove(targets, "velocity", axis)) values[commandAxes.indexOf(axis)] += direction;
  }
  move(scope, values.map(value => Math.max(-1, Math.min(1, value))));
}

function canStop(device) {
  return device.motion_ready || (device.provider === "unitree" && (device.chassis?.manual_active || device.job?.status === "running"));
}

function keyboard(event, down) {
  const scope = $("#keyboard-target").value;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (!down && heldKeys.has(key)) {
    heldKeys.delete(key);
    keyboardValue(scope);
  }
  if (!scope || !down || event.target.closest?.("input, select, textarea, [contenteditable]")) return;
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey) return;
  if (key === " ") {
    if (event.target.closest?.("button")) return;
    event.preventDefault();
    clearInputs();
    if (!event.repeat) perform("hover", members(scope).filter(canStop).map(device => device.id));
  } else if (Object.hasOwn(keyMap, key)) {
    if (!canMove(members(scope), "velocity", keyMap[key][0])) return;
    event.preventDefault();
    if (gesture) clearInputs();
    heldKeys.add(key);
    keyboardValue(scope);
  }
}

const groupControls = makeControls("group");
if (typeof SurveyPanel === "function") {
  try {
    surveyPanel = new SurveyPanel(request, notify);
  } catch (error) {
    console.warn("Survey controls are unavailable", error);
  }
}
if (!surveyPanel) {
  $("#survey-unavailable").textContent = "地图功能加载失败。请在当前端口重启本机控制台服务后刷新。";
}
$("#group-controls").append(groupControls.root);
$("#group-takeoff").addEventListener("click", () => groupFlight("takeoff"));
$("#group-land-smooth").addEventListener("click", () => groupFlight("land_smooth"));
$("#group-land").addEventListener("click", () => groupFlight("land"));
$("#group-hold").addEventListener("click", () => {
  clearInputs();
  perform("hover", members("group").filter(canStop).map(device => device.id));
});
$("#keyboard-target").addEventListener("change", event => { clearInputs(); event.target.blur(); render(); });
window.addEventListener("keydown", event => keyboard(event, true));
window.addEventListener("keyup", event => keyboard(event, false));
window.addEventListener("blur", clearInputs);
window.addEventListener("pagehide", clearInputs);
document.addEventListener("visibilitychange", () => { if (document.hidden) clearInputs(); });
setInterval(heartbeat, 135);
setInterval(poll, 450);
setInterval(() => updateMedia(cameras, "camera"), 350);
setInterval(() => updateMedia(maps, "map"), 3000);
setInterval(pollMaps, 1200);
renderMaps();
pollMaps();
poll();

// Send the independently configured panels in one validated batch.
$("#group-individual-waypoints").addEventListener("click", async () => {
  const commands = members("group").map(device => ({
    action: "waypoint", ids: [device.id], offset: individualCards.get(device.id)?.controls.offset(),
  })).filter(command => command.offset?.some(Boolean));
  if (!commands.length || commands.some(command => pending.has(command.ids[0]))) return;
  clearInputs();
  for (const command of commands) pending.add(command.ids[0]);
  try {
    const { results } = await request("/api/action", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ commands }),
    });
    const failures = results.filter(result => !result.ok);
    if (failures.length) throw new Error(failures.map(result => `${result.id} · ${result.error}`).join("；"));
  } catch (error) {
    notify(error.message, true);
  } finally {
    for (const command of commands) pending.delete(command.ids[0]);
    poll();
  }
});
