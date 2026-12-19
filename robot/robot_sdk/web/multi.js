"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const clone = id => $(`#${id}`).content.firstElementChild.cloneNode(true);
const deviceCards = new Map();
const feeds = new Map();
const individualCards = new Map();
const mapCards = new Map();
const cameras = new Map();
const go2Preview = document.body?.hasAttribute("data-go2-preview") === true;
let fleetUpdated = 0;
let fleetLatency = 0;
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
    const fields = { axes: active.values, seq: sequence() };
    if (active.gesture !== undefined) fields.gesture = active.gesture;
    await send("jog", active.ids, fields, { signal: timeout.signal });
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
    movement = { scope, values, ids, waiting: false };
    if (targets.some(device => device.provider === "unitree")) movement.gesture = sequence();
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
    const targets = members(scope);
    const fields = { offset: values };
    if (targets.some(device => device.provider === "unitree")) {
      fields.go2_execution = execution.value;
      fields.task_id = crypto.randomUUID();
    }
    perform("waypoint", targets.map(device => device.id), fields);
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
  if (d.simTask) {
    return ["仿真设备 · 未连接实机", d.localised ? "位置 " + xy(d.position) : "等待定位",
      labelTask(d.simTask.status), d.simTask.id].filter(Boolean).join(" · ");
  }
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
  $(".device-note", node).hidden = !!device.simTask || !note;
  if (device.provider === "unitree" && device.online) $(".device-status", node).textContent = go2Telemetry(device);
}

// Display-only projection. This estimate must never enter the robot's calibrated fusion pipeline.
class Go2Projection {
  constructor(card) {
    this.card = card;
    this.canvas = $(".projection-layer", card);
    this.on = $(".projection-on", card);
    this.floor = $(".projection-floor", card);
    this.pause = $(".projection-pause", card);
    this.info = $(".projection-info", card);
    this.panel = $(".projection-tools", card);
    this.inputs = {};
    this.on.checked = new URLSearchParams(location.search).get("projection") === "1";
    $(".projection-toggle", card).hidden = false;
    const fields = [
      ["f", "焦距 px", 700, 1600, 5, 1100], ["cx", "主点 X", 800, 1120, 1, 965],
      ["cy", "主点 Y", 400, 680, 1, 525], ["k1", "径向 k₁", -.45, .2, .005, -.12],
      ["k2", "径向 k₂", -.08, .2, .005, .025], ["size", "点半径 px", 1, 9, .5, 4]
    ];
    for (const [key,title,min,max,step,value] of fields) {
      const label = document.createElement("label"), slider = document.createElement("input");
      const output = document.createElement("output");
      slider.type = "range";
      Object.assign(slider, {min,max,step,defaultValue:value,value});
      this.inputs[key] = slider;
      output.value = slider.value;
      slider.oninput = () => { output.value = slider.value; this.draw(); };
      label.append(title,slider,output);
      $(".projection-fields",card).append(label);
    }
    $(".projection-reset",card).onclick = () => {
      for (const slider of Object.values(this.inputs)) {
        slider.value = slider.defaultValue;
        slider.oninput();
      }
    };
    this.on.onchange = () => {
      this.panel.hidden = !this.on.checked;
      this.frozen = false;
      this.pause.textContent = "冻结画面";
      this.clear("等待同次采集的画面与点云");
    };
    this.on.onchange();
    this.floor.onchange = () => this.draw();
    this.pause.onclick = () => {
      this.frozen = !this.frozen;
      this.pause.textContent = this.frozen ? "恢复实时" : "冻结画面";
      if (this.frozen) this.draw();
      else this.clear("等待新画面");
    };
  }

  clear(reason) {
    this.canvas.hidden = true;
    this.data = null;
    this.info.textContent = reason;
    this.pause.disabled = true;
  }

  accept(packet, image) {
    if (!this.on.checked || this.frozen) return;
    const bytes = Uint8Array.from(atob(packet.xyz_mm), c => c.charCodeAt(0));
    if (bytes.length !== 8*packet.count || packet.source !== "go2_front" ||
        image.naturalWidth !== 1920 || image.naturalHeight !== 1080) throw Error("相机或点云格式不匹配");
    this.data = {image, points:new DataView(bytes.buffer), skew:packet.skew_ms};
    this.pause.disabled = false;
    this.draw();
  }

  draw() {
    if (!this.data || !this.on.checked) return;
    const {image,points,skew} = this.data;
    const {f,cx,cy,k1,k2,size} = Object.fromEntries(Object.entries(this.inputs).map(([k,e])=>[k,+e.value]));
    const ctx = this.canvas.getContext("2d");
    ctx.drawImage(image,0,0);
    const colors = ["#ff6540","#ffd439","#2fe4bb","#46cfff"];
    const buckets = colors.map(()=>[]);
    let count = 0;
    for (let i=0; i<points.byteLength; i+=8) {
      const x = points.getInt16(i,true);
      if (x<=80 || (!this.floor.checked && points.getInt16(i+6,true)<65)) continue;
      const a=-points.getInt16(i+2,true)/x, b=-points.getInt16(i+4,true)/x;
      const r2=a*a+b*b;
      const scale=f*(1+k1*r2+k2*r2*r2);
      if (r2>2.25 || 1+3*k1*r2+5*k2*r2*r2<=0) continue;
      const u=cx+a*scale, v=cy+b*scale;
      if (u<0 || u>=1920 || v<0 || v>=1080) continue;
      const range=x*Math.sqrt(1+r2);
      buckets[range<2000?0:range<3500?1:range<5000?2:3].push([u,v]);
      count++;
    }
    for (let j=3; j>=0; --j) {
      ctx.beginPath();
      for (const [u,v] of buckets[j]) {
        ctx.moveTo(u+size,v);
        ctx.arc(u,v,size,0,2*Math.PI);
      }
      ctx.strokeStyle="rgba(10,26,37,.7)";
      ctx.lineWidth=2;
      ctx.stroke();
      ctx.fillStyle=colors[j];
      ctx.fill();
    }
    this.canvas.hidden=false;
    this.info.textContent=(this.frozen?"冻结 · ":"")+count+" 点 · 接收时差 "+skew+" ms";
    $(".view-status",this.card).textContent=this.frozen?"已冻结":"实时";
  }
}

function makeCamera(device) {
  const card = colorize(clone("camera-template"), device);
  $("b", card).textContent = device.id;
  $("img", card).alt = `${device.id} 相机`;
  return card;
}

function showCamera(card, device) {
  const entry = cameras.get(device.id);
  const url = entry?.url;
  const preview = go2Preview && device.provider === "unitree" && !card.projection?.on.checked;
  const ready = (device.online || preview) && device.capabilities.includes("camera") && url;
  const image = $("img", card);
  if (ready && image.getAttribute("src") !== url) image.src = url;
  image.hidden = !ready;
  const placeholder = $(".camera-placeholder", card);
  placeholder.hidden = Boolean(ready);
  placeholder.textContent = !device.capabilities.includes("camera") ? "无相机" : device.sdk ? "等待相机" : "SDK 未运行";
  $(".view-status", card).textContent = card.projection?.frozen ? "已冻结" : device.gimbal_warning || (ready ? "实时" : "");
  if (preview && ready && !card.projection?.frozen) {
    const age = performance.now() - entry.frameAt;
    const status = $(".view-status", card);
    const stale = !device.online || entry.failed || age > 1500;
    status.textContent = stale
      ? `画面过期 · 保留末帧 ${(age / 1000).toFixed(1)} s`
      : `${entry.fps || "—"} FPS · 请求 ${entry.latency} ms`;
    status.style.color = stale ? "#d97706" : "";
  }
  if (!ready && !card.projection?.frozen && card.projection?.data) card.projection.clear("等待相机");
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

// Go2 has a route editor with its own preview and execution controls.
function offsetPanelMembers() {
  return members("group").filter(device => device.provider !== "unitree");
}

function render() {
  $("#group-individual-waypoints").disabled = offsetPanelMembers().length < 2;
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
  if (!go2Preview) $("#camera-count").textContent = linked.length ? `${linked.length} 台已连接` : "";
  $("#feeds-empty").hidden = linked.length > 0;
  $("#individual-empty").hidden = individuals.length > 0;
  removeAbsent(feeds, new Set(linked.map(device => device.id)), node => node.remove());
  removeAbsent(individualCards, new Set(individuals.map(device => device.id)), ({ root }) => root.remove());
  for (const device of linked) {
    if (!feeds.has(device.id)) {
      const node = makeCamera(device);
      if (device.provider === "unitree" && !device.simTask) {
        node.projection = new Go2Projection(node);
        if (node.projection.on.checked) document.body.classList.add("go2-projection");
      }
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

const taskLabels = {
  idle: "就绪", pending: "准备中", planning: "解析任务", executing: "执行中", cancelling: "正在取消",
  cancelled: "已取消", completed: "已完成", found: "发现目标", blocked: "受阻", failed: "失败",
  not_found: "未找到", inconclusive: "未确认", move: "移动", inspect: "观察", return_home: "返回起点",
  approach_target: "接近目标", find: "搜索", survey: "巡视", wait: "等待", status: "状态", takeoff: "起飞", land: "降落",
};
const labelTask = key => taskLabels[key] || key;
const xy = p => p ? "(" + p.slice(0, 2).map(v => v.toFixed(2)).join(", ") + ") m" : "—";

// All layers are mission-local metres. Keep history separate from the live fleet map.
class Go2TaskMap {
  constructor(root) {
    this.root = root;
    const cv = this.canvas = root.querySelector("canvas");
    this.zoom = 1;
    this.pan = [0,0];
    this.selected = null;
    this.layers = new Set(["cells","global","local","track","goals","seen","hidden","camera"]);
    for (const button of root.querySelectorAll("[data-layer]")) button.onclick = () => {
      const key = button.dataset.layer;
      if (this.layers.has(key)) this.layers.delete(key); else this.layers.add(key);
      button.setAttribute("aria-pressed", String(this.layers.has(key)));
      this.draw();
    };
    for (const b of root.querySelectorAll("[data-zoom]")) b.onclick = () => {
      if (b.dataset.zoom === "fit") { this.pan = [0,0]; this.zoom = 1; }
      else this.scale(Number(b.dataset.zoom));
      this.draw();
    };
    cv.onwheel = e => {
      if (!this.state) return;
      e.preventDefault();
      this.scale(e.deltaY < 0 ? 1.2 : 1/1.2, e.offsetX-cv.clientWidth/2, e.offsetY-cv.clientHeight/2);
      this.draw();
    };
    cv.onpointerdown = e => {
      if (!this.state) return;
      cv.setPointerCapture(e.pointerId);
      this.drag = [e.clientX-this.pan[0], e.clientY-this.pan[1]];
    };
    cv.onpointermove = e => {
      if (!this.drag) return;
      this.pan = [e.clientX-this.drag[0], e.clientY-this.drag[1]];
      this.draw();
    };
    cv.onlostpointercapture = () => { this.drag = null; };
    new ResizeObserver(() => this.draw()).observe(cv);
  }
  scale(factor,x=0,y=0) {
    const z = Math.max(.6, Math.min(8, this.zoom*factor));
    this.pan = [x,y].map((v,i) => v+(this.pan[i]-v)*z/this.zoom);
    this.zoom = z;
  }
  set(state) {
    if (state.id !== this.state?.id) {
      this.pan = [0,0]; this.zoom = 1; this.selected = null; this.key = null;
    }
    this.state = state;
    const jobs = state.task_map?.jobs || [];
    this.goals = jobs.filter(j => j.turn == null);
    const key = jobs.map(j => j.id + j.status).join();
    if (key !== this.key) {
      this.key = key;
      const list = this.root.querySelector(".task-stops");
      list.replaceChildren();
      this.goals.forEach((j,i) => {
        const b = document.createElement("button");
        b.textContent = (i+1) + " · " + ({done:"到达",error:"中止",running:"执行中"}[j.status] || "未确认");
        b.title = xy(j.point);
        b.onclick = () => { this.selected = this.selected === j.id ? null : j.id; this.draw(); };
        list.append(b);
      });
    }
    this.draw();
  }
  draw() {
    const state = this.state, cv = this.canvas, w = cv.clientWidth, h = cv.clientHeight;
    if (!state || !w || !h) return;
    const m = state.task_map || {}, cells = m.cells || [], goals = this.goals;
    const path = state.path, pose = m.pose || path.at(-1) || [0,0];
    const turns = (m.jobs || []).filter(j => j.turn != null);
    const dpr = window.devicePixelRatio || 1, g = cv.getContext("2d");
    cv.width = w*dpr; cv.height = h*dpr; g.scale(dpr,dpr);
    const layers = this.layers, selected = goals.find(j => j.id === this.selected);
    let l=-1.5,r=1.5,t=1.5,b=-1.5;
    const include = ([x,y]) => {l=Math.min(l,x); r=Math.max(r,x); t=Math.max(t,y); b=Math.min(b,y);};
    [...path,pose,...cells].forEach(include);
    const coverage = !m.invalid && m.coverage;
    const span = coverage?.range_m || 0;
    if (coverage) {
      for (const name of ["seen","hidden"]) {
        for (const [i,j] of coverage[name]) include([i*coverage.step, j*coverage.step]);
      }
      for (let i=0; i<=12; ++i) {
        const a = state.heading + (i/12-.5)*coverage.fov_deg*Math.PI/180;
        include([pose[0]+span*Math.cos(a),pose[1]+span*Math.sin(a)]);
      }
    }
    for (const j of goals) [j.point, j.target, ...j.initial||[], ...j.global||[], ...j.local||[]].filter(Boolean).forEach(include);
    const z = Math.min((w-60)/(r-l),(h-64)/(t-b))*this.zoom;
    if (z <= 0) return;
    const ox=w/2-(l+r)*z/2+this.pan[0], oy=h/2+(b+t)*z/2+this.pan[1];
    const px=([x,y])=>[ox+x*z, oy-y*z];
    const step = z>=65 ? .5 : z>=29 ? 1 : 2;
    g.fillStyle="#fbfaf4"; g.fillRect(0,0,w,h);
    g.strokeStyle="#e8e4d7"; g.lineWidth=1; g.beginPath();
    for (let x=ox%(step*z); x<w; x+=step*z) {g.moveTo(x,0);g.lineTo(x,h);}
    for (let y=oy%(step*z); y<h; y+=step*z) {g.moveTo(0,y);g.lineTo(w,y);}
    g.stroke();
    if (coverage) {
      const side = coverage.step*z;
      for (const [name,color] of [["seen","#9edcb482"],["hidden","#efba46a6"]]) {
        if (!layers.has(name)) continue;
        g.fillStyle=color;
        for (const [i,j] of coverage[name]) {
          const [a,b]=px([i*coverage.step, j*coverage.step]);
          g.fillRect(a-side/2,b-side/2,side+.25,side+.25);
        }
      }
      if (layers.has("camera")) {
        const [a,b]=px(pose), half=coverage.fov_deg*Math.PI/360, yaw=-(state.heading||0);
        g.beginPath(); g.moveTo(a,b); g.arc(a,b,span*z,yaw-half,yaw+half); g.closePath();
        g.fillStyle="#479bfa24"; g.fill();
        g.strokeStyle="#377dcc"; g.lineWidth=1.5; g.stroke();
      }
    }
    if (layers.has("cells")) {
      const size = Math.max(2, (m.resolution||.15)*z*.91);
      g.fillStyle="#ac6448"; g.globalAlpha=.83;
      for (const p of cells) { const [x,y]=px(p); g.fillRect(x-size/2,y-size/2,size,size); }
      g.globalAlpha=1;
    }
    const line=(points,color,width,dash=[])=>{
      if (!points || points.length<2) return;
      g.beginPath(); g.lineWidth=width; g.lineJoin="round"; g.lineCap="round";
      g.strokeStyle=color; g.setLineDash(dash);
      points.forEach((p,i)=> i ? g.lineTo(...px(p)) : g.moveTo(...px(p)));
      g.stroke(); g.setLineDash([]);
    };
    if (layers.has("track")) {line(path,"#fff",6);line(path,"#007c70",3.6);}
    for (const j of selected?[selected]:goals) {
      if (layers.has("global")) line(j===selected ? j.global : j.initial || j.global,"#3864d4",2.5,[6,5]);
      if (layers.has("local") && (j===selected || j===goals.at(-1))) line(j.local,"#ec851c",2.4,[2,4]);
    }
    const circle=(p,rad,fill,stroke,width=2)=>{
      g.beginPath();g.arc(...px(p),rad,0,2*Math.PI);g.fillStyle=fill;g.fill();
      g.strokeStyle=stroke;g.lineWidth=width;g.stroke();
    };
    circle([0,0],8,"#fff","#167347",3);
    if (layers.has("goals")) {
      g.font="bold 12px system-ui";g.textAlign="center";
      const placed=[];
      goals.forEach((j,i)=>{
        if (selected && j!==selected) g.globalAlpha=.35;
        const [a,b]=px(j.point);
        let x=a,y=b;
        for (let k=0; k<16 && (Math.hypot(x-ox,y-oy)<21 || Math.hypot(x-px(pose)[0],y-px(pose)[1])<23 ||
             placed.some(([u,v])=>Math.hypot(x-u,y-v)<23)); k++) {
          x=a+Math.cos(k*2.4-1.57)*(27+Math.floor(k/6)*20);
          y=b+Math.sin(k*2.4-1.57)*(27+Math.floor(k/6)*20);
        }
        placed.push([x,y]);
        if (x!==a || y!==b) {
          g.beginPath();g.moveTo(a,b);g.lineTo(x,y);g.strokeStyle="#566a92";g.lineWidth=1.3;g.stroke();
        }
        g.beginPath();g.arc(x,y,10,0,2*Math.PI);
        g.fillStyle=j.status==="error"?"#b23d30":"#284491";g.fill();
        g.strokeStyle="#fff";g.lineWidth=2;g.stroke();
        g.fillStyle="#fff";g.fillText(i+1,x,y+4);g.globalAlpha=1;
      });
      for (const j of turns) {
        const [x,y]=px(j.point);
        g.beginPath(); g.moveTo(x+15*Math.cos(j.turn),y-15*Math.sin(j.turn));
        g.lineTo(x+26*Math.cos(j.turn),y-26*Math.sin(j.turn));
        g.strokeStyle=j.status==="error"?"#a73e2d":"#9b6815";g.lineWidth=3;g.stroke();
      }
    }
    g.textAlign="left";g.fillStyle="#18624e";g.font="bold 12px system-ui";
    g.fillText("起点",ox+12,oy+19);
    const [x,y]=px(pose);
    g.save();g.translate(x,y);g.rotate(-state.heading || 0);
    g.beginPath();g.moveTo(13,0);g.lineTo(-9,-8);g.lineTo(-5,0);g.lineTo(-9,8);g.closePath();
    g.fillStyle="#005d54";g.strokeStyle="#fff";g.lineWidth=2;g.fill();g.stroke();g.restore();
    g.fillStyle="#544e41";g.font="12px system-ui";g.textAlign="left";
    g.fillRect(14,h-17,z*step,2);g.fillText(step+" m",15,h-23);
    this.root.querySelector(".task-grid").textContent = m.invalid ? "地图坐标已重置" :
      coverage ? "估计视距 "+span+" m · 平移 "+coverage.moves+"/"+coverage.move_limit+" · 观察 "+coverage.looks+"/"+coverage.look_limit :
      cells.length ? (state.running?"实时":"任务记录")+" · "+cells.length+" 个障碍栅格" : "等待本次雷达数据";
    this.root.querySelector("#agent-position").textContent = "位置 "+xy(pose)+" · 已走 "+
      state.metrics.distance_traveled_m.toFixed(2)+" m · "+goals.length+" 个航点 · "+turns.length+" 次转向"+
      (selected?" · 选中 "+xy(selected.point):"");
    this.root.querySelectorAll(".task-stops button").forEach((btn,i)=>btn.setAttribute("aria-pressed",String(goals[i]===selected)));
  }
}
let go2TaskMap;

function drawTaskTrack(state, goals) {
  const canvas = $("#agent-track"), ctx = canvas.getContext("2d");
  const [lo, hi] = state.bounds;
  const X = p => (p[0] - lo[0]) * canvas.width / (hi[0] - lo[0]);
  const Y = p => (hi[1] - p[1]) * canvas.height / (hi[1] - lo[1]);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#e4ddcf";
  for (let x = lo[0]; x <= hi[0]; x += .5) ctx.fillRect(X([x]), 0, 2, canvas.height);
  for (let y = lo[1]; y <= hi[1]; y += .5) ctx.fillRect(0, Y([0,y]), canvas.width, 2);
  ctx.fillStyle = "#c46b44";
  for (const o of state.obstacles) {
    const a = [o.x0,o.y1], b = [o.x1,o.y0];
    ctx.fillRect(X(a), Y(a), X(b)-X(a), Y(b)-Y(a));
  }
  ctx.beginPath();
  for (const p of state.path) ctx.lineTo(X(p), Y(p));
  ctx.lineWidth = 7;
  ctx.strokeStyle = "#2674b5";
  ctx.stroke();
  ctx.setLineDash([8,7]);
  ctx.strokeStyle = "#966612";
  ctx.lineWidth = 4;
  for (const p of goals) {
    ctx.beginPath(); ctx.arc(X(p), Y(p), 21, 0, 2*Math.PI); ctx.stroke();
  }
  ctx.setLineDash([]);
  const p = state.path.at(-1);
  ctx.fillStyle = "#006e5c";
  ctx.save();
  ctx.translate(X(p), Y(p));
  ctx.rotate(-(state.heading || 0));
  ctx.beginPath(); ctx.moveTo(18,0); ctx.lineTo(-13,-14);
  ctx.lineTo(-7,0); ctx.lineTo(-13,14); ctx.fill();
  ctx.restore();
  $("#agent-position").textContent = "位置 " + xy(p) + " · 已走 " + state.metrics.distance_traveled_m.toFixed(2) + " m";
}

let lastTaskRender = "", taskId, submittingTask = false;

// Read-only diagnostics for a single Go2. Coordinates are mapped via the recorded odom origin.
class FarMap {
  constructor() {
    this.canvas = $("#far-map");
    this.ctx = this.canvas.getContext("2d");
    this.layers = {};
    for (const [key,name,color] of [
      ["terrain","地形点云","#687c9d"], ["free","空闲采样","#168969"], ["obs","障碍点","#cd602a"],
      ["lines","障碍轮廓","#a3294b"], ["goal","原始航点","#5732a4"], ["path","FAR 路径","#1661cc"]]) {
      const label = document.createElement("label"), input = document.createElement("input");
      input.type = "checkbox"; input.checked = true; input.style.accentColor = color;
      input.onchange = () => this.draw();
      label.append(input, name); $("#far-layers").append(label);
      this.layers[key] = {input,color};
    }
    this.canvas.onwheel = e => {
      e.preventDefault();
      this.zoom = Math.max(.4, Math.min(8, this.zoom*Math.exp(-e.deltaY*.0014)));
      this.draw();
    };
    this.canvas.onpointerdown = e => {
      this.drag = [e.offsetX,e.offsetY,...this.pan];
      this.canvas.setPointerCapture(e.pointerId);
    };
    this.canvas.onpointermove = e => {
      if (!this.drag) return;
      const [x,y,a,b] = this.drag;
      this.pan = [a+e.offsetX-x,b+e.offsetY-y]; this.draw();
    };
    this.canvas.onpointercancel = () => this.drag=null;
    this.canvas.onpointerup = e => {
      if (this.drag && this.world && Math.hypot(e.offsetX-this.drag[0],e.offsetY-this.drag[1])<4) {
        this.index = -1; this.probe = this.world(e.offsetX,e.offsetY);
      }
      this.drag=null; this.draw();
    };
    $("#far-freeze").onclick = () => {
      this.frozen = !this.frozen;
      $("#far-freeze").textContent = this.frozen ? "继续实时" : "冻结";
      if (this.frozen) $("#far-state").textContent = "已冻结";
      else this.poll();
    };
    $("#far-reset").onclick = this.canvas.ondblclick = () => { this.reset(); this.draw(); };
    this.reset();
    new ResizeObserver(()=>this.draw()).observe(this.canvas);
    this.poll(); setInterval(()=>this.poll(),1100);
  }
  reset() { this.zoom=1; this.pan=[0,0]; this.index=null; this.probe=null; }
  async poll() {
    if (this.busy || this.frozen || this.disabled || document.hidden) return;
    this.busy=true;
    try {
      const d=await request("/api/far",{signal:AbortSignal.timeout(3000)});
      if (this.frozen) return;
      if (d.disabled) { this.disabled=true; return; }
      $("#far-panel").hidden=false;
      if (d.waiting || !d.pose) throw Error("等待 FAR 数据");
      if (this.data?.history?.id !== d.history?.id) this.reset();
      for (const k of ["terrain","free","obs"]) {
        if (d[k]) d[k].xyz = new Int16Array(Uint8Array.from(atob(d[k].data),c=>c.charCodeAt(0)).buffer);
      }
      this.data=d;
      $("#far-state").textContent = ["terrain","free","obs","lines"].every(k=>d[k]) ?
        "实时 · "+new Date(d.ts*1000).toLocaleTimeString() : "部分图层无数据";
      this.draw();
    } catch (err) {
      if (!this.frozen) $("#far-state").textContent = "数据中断 · "+(this.data ? "保留末帧" : "等待连接");
    } finally { this.busy=false; }
  }
  draw() {
    const d=this.data, cv=this.canvas, ctx=this.ctx, w=cv.clientWidth, h=cv.clientHeight;
    if (!d || !w || !h) return;
    const ratio=window.devicePixelRatio||1;
    cv.width=w*ratio; cv.height=h*ratio; ctx.scale(ratio,ratio);
    const hist=d.history, goals=hist?.goals||[];
    const [x,y,yaw]=hist?.home || [d.pose[0],d.pose[1],0], c=Math.cos(yaw), s=Math.sin(yaw);
    const local=([a,b])=>[(a-x)*c+(b-y)*s,(b-y)*c-(a-x)*s];
    const pts=[d.pose,...goals.map(g=>g.xy),...(d.goal?[d.goal]:[])].map(local);
    const span=i=>[Math.min(0,...pts.map(p=>p[i])),Math.max(0,...pts.map(p=>p[i]))];
    const [l,r]=span(0), [b,t]=span(1);
    const z=Math.min(w/Math.max(8,r-l+3),h/Math.max(6,t-b+3))*this.zoom;
    const ox=w/2+this.pan[0]-z*(l+r)/2, oy=h/2+this.pan[1]+z*(t+b)/2;
    const px=point=>{const [u,v]=local(point);return [ox+z*u,oy-z*v];};
    this.world=(a,b)=>[x+((a-ox)*c+(b-oy)*s)/z,y+((a-ox)*s-(b-oy)*c)/z];
    const active=k=>this.layers[k].input.checked, color=k=>this.layers[k].color;
    ctx.lineWidth=1;ctx.strokeStyle="#e2dfd2";ctx.fillStyle="#877f6a";ctx.font="11px system-ui";
    const step=z>120?.5:z<38?2:1;
    for(let a=ox%(z*step);a<w;a+=z*step) {
      ctx.beginPath();ctx.moveTo(a,0);ctx.lineTo(a,h);ctx.stroke();
      ctx.fillText(+((a-ox)/z).toFixed(1)+"",a+3,h-6);
    }
    for(let a=oy%(z*step);a<h;a+=z*step) {
      ctx.beginPath();ctx.moveTo(0,a);ctx.lineTo(w,a);ctx.stroke();
      ctx.fillText(+((oy-a)/z).toFixed(1)+"",5,a-4);
    }
    if(this.index===null) this.index=goals.findIndex(g=>g.status==="error");
    const probe=this.probe || goals[this.index]?.xy || d.goal;
    const stats=[];
    for(const k of ["free","terrain","obs"]) {
      if(!d[k]) {stats.push("—");continue;}
      const {xyz,origin}=d[k], size=Math.max(2,Math.min(16,z*({free:.11,terrain:.039,obs:.056})[k]));
      ctx.fillStyle=color(k);ctx.globalAlpha=({free:.34,terrain:.82,obs:.68})[k];
      let count=0;
      for(let i=0;i<xyz.length;i+=3) {
        const a=origin[0]+xyz[i]*.01, v=origin[1]+xyz[i+1]*.01;
        if(probe && (a-probe[0])**2+(v-probe[1])**2<=.09) count++;
        if (!active(k)) continue;
        const u=ox+z*((a-x)*c+(v-y)*s), j=oy-z*((v-y)*c-(a-x)*s);
        if(u>=0 && j>=0 && u<w && j<h) ctx.fillRect(u-size/2,j-size/2,size,size);
      }
      stats.push(count);
    }
    ctx.globalAlpha=1;
    for(const k of ["lines","path"]) if(active(k)&&d[k]) {
      ctx.beginPath();ctx.lineWidth=k==="lines"?2:3;ctx.strokeStyle=color(k);
      d[k].forEach((p,i)=>{if(!i || (k==="lines" && i%2===0)) ctx.moveTo(...px(p)); else ctx.lineTo(...px(p));});
      ctx.stroke();
    }
    const dot=(point,col,label,rad=10)=>{
      const [a,v]=px(point);ctx.beginPath();ctx.arc(a,v,rad,0,2*Math.PI);
      ctx.fillStyle=col;ctx.fill();ctx.strokeStyle="#fff";ctx.lineWidth=2;ctx.stroke();
      ctx.fillStyle="white";ctx.textAlign="center";ctx.font="bold 12px system-ui";ctx.fillText(label,a,v+4);
    };
    const buttons=$("#far-points");
    if (this.id!==hist?.id || buttons.childElementCount!==goals.length) {
      this.id=hist?.id;buttons.replaceChildren();
      goals.forEach((g,i)=>{
        const el=document.createElement("button");el.className=g.status==="error"?"failed":"";
        el.textContent=(i+1)+" · "+(g.status==="error"?"中止":g.status==="done"?"完成":"未确认");
        el.onclick=()=>{this.index=i;this.probe=null;this.draw();};buttons.append(el);
      });
    }
    goals.forEach((g,i)=>{
      buttons.children[i].setAttribute("aria-pressed",String(i===this.index));
      if(active("goal")) dot(g.xy,g.status==="error"?"#aa3620":"#605779",i+1);
    });
    if(d.goal&&active("goal")) dot(d.goal,color("goal"),"原",13);
    if(d.path&&active("path")) dot(d.path.at(-1),color("path"),"终",13);
    if(probe && (active("goal")||this.probe)){
      ctx.beginPath();ctx.arc(...px(probe),.30*z,0,2*Math.PI);ctx.strokeStyle=color("goal");ctx.lineWidth=2;ctx.stroke();
      if(this.index>=0) dot(probe,color("goal"),this.index+1);
    }
    ctx.save();ctx.translate(...px(d.pose));ctx.rotate(yaw-d.pose[2]);
    ctx.beginPath();ctx.moveTo(16,0);ctx.lineTo(-10,-9);ctx.lineTo(-6,0);ctx.lineTo(-10,9);ctx.closePath();
    ctx.fillStyle="#073d38";ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=2;ctx.stroke();ctx.restore();
    $("#far-source").textContent = (hist ? "历史航点 "+hist.id+" · 起点坐标系" : "odom · 以当前机位为原点")+" · 每格 "+step+" m";
    $("#far-info").textContent=probe ? (this.index>=0?"航点 "+(this.index+1):"查点")+"　("+local(probe).map(n=>n.toFixed(2)).join(", ")+") m　半径 0.30 m 内　空闲 "+stats[0]+"　地形 "+stats[1]+"　障碍 "+stats[2] : "点击地图查看附近点数";
  }
}
let farView;

let liveInput = false, livePreview = null;
const liveDialog = $("#go2-confirm");
$("#agent-text").addEventListener("input", () => {
  $("#go2-results").hidden = true;
  $("#go2-feedback").textContent = "";
});
$("#go2-compare").onclick = async () => {
  if (!liveInput || liveRunning || submittingTask) return;
  const instruction = $("#agent-text").value.trim();
  submittingTask = true;
  $("#go2-results").hidden = true;
  $("#go2-feedback").textContent = "正在对比，不会启动机器狗…";
  try {
    const data = await request("/api/agent", {method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({action:"compare", instruction})});
    if (instruction !== $("#agent-text").value.trim() || liveRunning) return;
    $("#go2-raw").textContent = data.model_output;
    $("#go2-hybrid").textContent = data.hybrid.join(" → ");
    $("#go2-feedback").textContent = "";
    $("#go2-results").hidden = false;
  } catch (err) { $("#go2-feedback").textContent = err.message; }
  finally { submittingTask = false; }
};
async function previewLiveTask(instruction) {
  if (submittingTask || !liveInput) return;
  submittingTask = true;
  $("#agent-run").disabled = true;
  $("#agent-run").textContent = "解析中…";
  $("#go2-feedback").textContent = "正在本机拆解指令，尚未启动";
  try {
    const plan = await request("/api/agent", {method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({action:"preview", instruction})});
    if (!liveInput || instruction !== $("#agent-text").value.trim() || liveRunning) return;
    livePreview = {action:"run", instruction, ticket:plan.ticket};
    $("#go2-original").textContent = instruction;
    $("#go2-steps").replaceChildren(...plan.labels.map(label => {
      const li = document.createElement("li"); li.textContent = label; return li;
    }));
    $("#go2-warning").textContent = plan.moving ?
      (plan.returning ? "将从当前位置出发，最后尝试返回本次起点。" : "本次没有返程步骤，结束后将停在任务终点。") +
      "请确认场地已清空、遥控器已回中且可立即停车。" : "本次计划没有移动步骤。";
    $("#go2-feedback").textContent = "";
    liveDialog.showModal();
  } catch (err) { $("#go2-feedback").textContent = err.message; }
  finally {
    submittingTask = false;
    $("#agent-run").textContent = "预览实机任务";
    $("#agent-run").disabled = liveRunning;
  }
}
let liveRunning = false;
$("#go2-back").onclick = () => liveDialog.close();
liveDialog.onclose = () => { livePreview = null; };
$("#go2-start").onclick = () => {
  const task = livePreview;
  liveDialog.close();
  if (liveInput && !liveRunning && task && task.instruction === $("#agent-text").value.trim()) sendTask(task);
};
let searchExpiry;
function renderGo2Search(state) {
  let panel = $("#go2-search");
  const search = state.running && state.status !== "cancelling" && state.search;
  if (!panel && !search) return;
  if (!panel) {
    panel = document.createElement("div");
    panel.id = "go2-search";
    panel.innerHTML = '<b></b><figure><img alt="识别取样帧"><i></i><figcaption></figcaption></figure>';
    $("#agent-plan").after(panel);
  }
  clearTimeout(searchExpiry);
  const sample = search?.sample, box = sample?.box;
  const valid = sample?.jpeg && Array.isArray(box) && box.length === 4 &&
    box.every(n => Number.isFinite(n) && n >= 0 && n <= 1000) && box[0] < box[2] && box[1] < box[3];
  panel.hidden = !search?.phase && !valid;
  $("b", panel).textContent = search?.phase || "";
  const figure = $("figure", panel);
  figure.hidden = !valid;
  if (valid) {
    const key = [state.id, sample.captured, sample.label].join("/");
    if (figure.dataset.frame !== key) {
      figure.dataset.frame = key;
      $("img", figure).src = "data:image/jpeg;base64," + sample.jpeg;
      $("figcaption", figure).textContent = sample.label + " · 取样帧";
      Object.assign($("i", figure).style, {
        left: box[0] / 10 + "%", top: box[1] / 10 + "%",
        width: (box[2] - box[0]) / 10 + "%", height: (box[3] - box[1]) / 10 + "%"
      });
    }
  }
  searchExpiry = setTimeout(() => { panel.hidden = true; }, 2500);
}

function renderTask(state) {
  if (state?.live_watch && !farView) farView = new FarMap();
  if (!state?.simulation && !state?.live_watch) return;
  document.body.classList.add("agent-sim");
  $("#environment").hidden = false;
  $("#environment").textContent = state.live_watch ? "Go2 实机 · 任务监控" : "本地仿真 · 每次从原点出发";
  liveInput = !!(state.live_watch && state.live_input);
  liveRunning = !!state.running;
  $("#go2-live-help").hidden = !liveInput;
  $("#go2-compare").disabled = liveRunning || submittingTask;
  if (liveRunning) $("#go2-results").hidden = true;
  $("#agent-run").hidden = !!state.live_watch && !liveInput;
  $("#agent-text").readOnly = !!state.live_watch && (!liveInput || liveRunning);
  if (liveInput) {
    $("#environment").textContent = "Go2 实机 · " + (liveRunning ? "任务执行中" : "确认后启动");
    if (!submittingTask) $("#agent-run").textContent = "预览实机任务";
    if (liveRunning) {
      if (liveDialog.open) liveDialog.close();
      $("#agent-text").value = state.instruction;
    }
  }
  if (state.live_watch) {
    $("#agent-stop").textContent = "取消实机任务";
    $("#agent-track").setAttribute("aria-label", "起点坐标系下的实机轨迹");
    $(".agent-history").hidden = true;
  }
  $("#agent-panel").hidden = false;
  $("#agent-run").disabled = state.running || submittingTask;
  $("#agent-stop").disabled = !state.running || state.status === "cancelling" || (submittingTask && !liveInput);
  const goals = state.events.filter(e => e.event === "waypoint_submitted").map(e => e.data.position);
  $(".agent-body").classList.toggle("lidar-live", !!state.live_watch);
  $(".task-tools").hidden = $(".task-legend").hidden = !state.live_watch;
  if (state.live_watch) {
    $("#task-map-title").textContent = "雷达融合 · 航点与轨迹";
    go2TaskMap ??= new Go2TaskMap($(".task-lidar"));
    go2TaskMap.set(state);
    renderGo2Search(state);
  } else drawTaskTrack(state, goals);
  const stamp = [state.id, state.status, state.events.at(-1)?.seq, state.inference].join("-");
  if (lastTaskRender === stamp) return;
  if (!lastTaskRender && state.instruction && $("#agent-text").value === $("#agent-text").defaultValue) {
    $("#agent-text").value = state.instruction;
  }
  lastTaskRender = stamp;
  taskId = state.id;
  $("#agent-model").textContent = [state.device, state.model, state.inference || "本地解析与视觉推理"].join(" · ");
  $("#agent-id").textContent = state.id || "";
  $("#agent-state").textContent = labelTask(state.status);
  const log = $("#agent-events");
  const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 25;
  log.replaceChildren();
  function item(title, value, problem = false) {
    const row = document.createElement("li"), tag = document.createElement("b");
    tag.textContent = title;
    if (problem) row.className = "problem";
    row.append(tag, document.createTextNode(value));
    log.append(row);
  }
  $("#agent-plan").textContent = state.running ? "正在解析指令…" : state.live_watch ? "等待实机任务" : "输入任务后在这里查看执行步骤";
  if (state.instruction) item("指令", state.instruction);
  for (const {event, data: d} of state.events) {
    if (event === "instruction_planned") {
      $("#agent-plan").textContent = d.steps.map(s => labelTask(s.skill) +
        (s.skill === "move" ? " " + xy(s.offset) : s.skill === "find" ? " " + s.text : "")).join(" → ");
    } else if (event === "view_selected") {
      const source = {edge_model: "模型选择", only_eligible: "唯一可用", nearest_available: "就近回退"};
      if (state.live_watch) source.frontier_priority = "覆盖优先";
      item(source[d.source] || "视点选择", d.candidate_count + " 个候选 → " + d.id);
    }
    else if (state.live_watch && event === "view_preplanned") item("预规划", xy(d.offset_m) + " · 待最新地图校验");
    else if (state.live_watch && event === "preplan_validated") item("预规划通过", d.waypoint);
    else if (state.live_watch && event === "transit_planned") item("连续通过", xy(d.via) + " → " + xy(d.destination));
    else if (state.live_watch && event === "transit_fallback") item("分段执行", "地图变化，重新检查单段航点");
    else if (state.live_watch && event === "moving_hint_recheck") item("保留朝向", "行进预判有候选，继续静止复核");
    else if (state.live_watch && event === "moving_observation") item("行进预判", d.candidate ? "发现候选，等待静止复核" : "未确认");
    else if (state.live_watch && event === "settling_reused") item("到点预检", "已复用停稳期间的首帧");
    else if (state.live_watch && event === "capture_dwell_reused") item("接近测距", "已确认停稳，使用新采集的图像和点云");
    else if (state.live_watch && event === "observation_site") item("换位选点", "距离 " + d.distance_m.toFixed(2) + " m · 转向净空余量 " + d.turn_margin_m.toFixed(2) + " m");
    else if (state.live_watch && event === "scan_continued") item("连续扫视", "中间方向无候选，继续转向");
    else if (state.live_watch && event === "sweep_started") item("连续扫视", "计划转角 " + d.degrees + "°");
    else if (state.live_watch && event === "sweep_stopped") item("扫视停稳", (d.reason === "candidate" ? "出现候选，静止复核" : "保留漂移余量") + " · 已转 " + d.swept_deg + "°");
    else if (state.live_watch && event === "clear_negative") item("快速搜索", "首帧明确未检出，继续搜索");
    else if (event === "observation") item("视觉检测", (d.confirmed ? "匹配" : d.uncertain ? "不确定" : "未确认") +
      " · " + d.target + " · " + Math.round(d.model_latency_s * 1000) + " ms");
    else if (event === "alternate_view_requested") item("疑似遮挡", "第 " + d.attempt + " 次换位评估 · 目标方位 " + d.bearing_deg + "°");
    else if (event === "alternate_view_options") item("侧方视点", d.options.length ?
      d.options.map(o => xy(o.offset_m)).join(" / ") : "无合适侧向位置，恢复常规搜索");
    else if (event === "arrival_observation" || event === "turn_observation")
      item(event === "arrival_observation" ? "到点观察" : "转向取帧",
        "里程计航向 " + Math.round(d.heading_rad * 180 / Math.PI) + "° · " +
        (d.confirmed ? "候选匹配，等待静止复核" : d.uncertain ? "疑似目标" : "未确认"));
    else if (event === "turn_recheck") item("回看候选", "相对起点朝向 " + Math.round(d.yaw_deg) + "°");
    else if (event === "turn_frame_skipped") item("跳过转向帧", d.reason);
    else if (event === "observation_turn") item("调整朝向", "修正 " + d.correction_deg + "°");
    else if (event === "observation_aligned") item("朝向已确认", "偏差 " + d.error_deg + "°");
    else if (event === "waypoint_submitted") item(d.turn_only ? "下发转向" : "下发航点", xy(d.position) + " · " + d.goal_id);
    else if (event === "waypoint_arrived") item(d.turn_only ? "转向停稳" : "确认到达", xy(d.state.position) + " · " + d.waypoint);
    else if (event === "capture_retry") item("等待机身稳定", "舍弃第 " + d.attempt + " 帧");
    else if (event === "tree_center" || event === "object_center") item("目标居中", "修正 " + d.correction_deg.toFixed(1) + "°");
    else if (event === "tree_observe" || event === "object_observe") item(d.remembered ? "沿记忆方位接近" : "方位接近", xy(d.offset) + (Number.isFinite(d.leg_m) ? " · " + d.leg_m.toFixed(2) + " m" : ""));
    else if (event === "target_heading") item("行进朝向", (d.outside ? "到点需纠偏" : "已对准") + " · 偏差 " + d.correction_deg.toFixed(1) + "°");
    else if (event === "target_range") item("里程计估距", "距固定目标 " + d.distance_m.toFixed(2) + " m");
    else if (event === "approach_fix" && Number.isFinite(d.matched_points)) {
      item("融合定位", "框内 " + d.in_box + " · 离地 " + d.above_floor + " · 投影有效 " + d.projection_valid +
        (d.fusion_mode === "box_depth" ? " · 框内候选 " : " · 颜色匹配 ") + d.matched_points + (d.returns ? " · 已定位" : " · " + d.reason), !d.returns);
    }
    else if (event === "approach_fix") item("融合定位", d.returns ? d.returns + " 个匹配点" :
      (d.reason === "unconfirmed object in projection" ? "当前画面未通过目标复核" : d.reason), !d.returns);
    else if (event === "approach_goal") item(d.final ? "停靠航点" : "分段接近", "距目标 " + d.distance_m.toFixed(2) + " m" +
      (Number.isFinite(d.leg_m) ? " · 本段 " + d.leg_m.toFixed(2) + " m" : ""));
    else if (event === "scene_observed") item("模型观察", d.description);
    else if (event === "target_rejected") item("排除候选", d.target + " · 框内 " + d.ground_points + " 个贴地点，继续搜索");
    else if (event === "target_found") item("目标确认", d.target || d.waypoint);
    else if (event === "instruction_step") item("步骤 " + d.step, labelTask(d.skill) + " · " + labelTask(d.status));
    else if (event === "skill_failed") item("执行失败", d.error, true);
  }
  if (state.error) {
    if (!state.events.some(e => e.event === "instruction_planned")) $("#agent-plan").textContent = "未生成可执行计划";
    item("任务受阻", state.error, true);
  }
  if (!state.running && state.id) item("任务结束", labelTask(state.status) + " · 到达 " + state.metrics.routes_arrived + " 个航点");
  if (follow) log.scrollTop = log.scrollHeight;
  const done = state.history.filter(t => ["completed","found"].includes(t.status)).length;
  $("#agent-summary").textContent = "最近任务 · 完成 " + done + " / " + state.history.length + "　点击记录填入指令";
  $("#agent-history").replaceChildren(...state.history.map(t => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = labelTask(t.status) + "　" + t.instruction;
    b.onclick = () => { $("#agent-text").value = t.instruction; };
    return b;
  }));
}

async function sendTask(payload) {
  if (submittingTask) return;
  submittingTask = true;
  try {
    const state = await request("/api/agent", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)});
    submittingTask = false;
    renderTask(state);
  } catch (error) {
    if (liveInput) $("#go2-feedback").textContent = error.message;
    notify(error.message, true);
  }
  finally { submittingTask = false; }
}
$("#agent-form").addEventListener("submit", e => {
  e.preventDefault();
  if (liveInput) return previewLiveTask($("#agent-text").value.trim());
  if (!$("#agent-text").readOnly) sendTask({action: "run", instruction: $("#agent-text").value.trim()});
});
$("#agent-stop").onclick = () => sendTask({action: "cancel", id: taskId});

async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    const started = go2Preview ? performance.now() : 0;
    const result = await request("/api/fleet", go2Preview ? { signal: AbortSignal.timeout(3000) } : undefined);
    if (go2Preview) {
      fleetUpdated = performance.now();
      fleetLatency = Math.round(fleetUpdated - started);
    }
    devices = result.devices;
    for (const device of devices) {
      if (device.linked && !pending.has(device.id) && device.configured_backend) uncertainBackends.delete(device.id);
    }
    $("#config-changed").hidden = result.config_changed !== true;
    $("#source-changed").hidden = result.source_changed !== true;
    if (result.agent?.simulation) {
      for (const d of devices) if (d.id === result.agent.device) d.simTask = result.agent;
    }
    if (movement && movement.ids.some(id => {
      const device = getDevice(id);
      return device?.provider === "unitree" ? !canMove(members(id), "velocity")
        : !device?.enabled || !device.motion_ready;
    })) clearInputs();
    render();
    renderTask(result.agent);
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
  const overlay = endpoint === "camera" && feeds.get(device.id)?.projection;
  if (overlay?.frozen) return;
  const preview = go2Preview && device.provider === "unitree" && endpoint === "camera" && !overlay?.on.checked;
  const started = go2Preview ? performance.now() : 0;
  if (go2Preview && endpoint === "camera") {
    if (started < (entry.nextFrame || 0)) return;
    entry.nextFrame = started + (preview ? 195 : 345);
  }
  entry.loading = true;
  try {
    let response;
    if (overlay?.on.checked) {
      try {
        const packet = await request("/api/projection-preview/"+device.id,{signal:AbortSignal.timeout(2700)});
        if (cache.get(device.id)!==entry || overlay.frozen || !overlay.on.checked) return;
        const blob = new Blob([Uint8Array.from(atob(packet.jpeg), c=>c.charCodeAt(0))],{type:"image/jpeg"});
        const image = new Image();
        image.src = URL.createObjectURL(blob);
        try { await image.decode(); overlay.accept(packet,image); }
        finally { URL.revokeObjectURL(image.src); }
        response = new Response(blob);
      } catch (error) {
        if (overlay.frozen) return;
        overlay.clear("仅 RGB · "+error.message);
      }
    }
    response ??= await fetch(`/api/${endpoint}/${device.id}`, { signal: AbortSignal.timeout(2900) });
    if (!response.ok) {
      if (preview) throw new Error("Go2 预览暂不可用");
      if (entry.url) URL.revokeObjectURL(entry.url);
      entry.url = null;
      return;
    }
    const blob = await response.blob();
    if (cache.get(device.id) !== entry) return;
    if (preview) {
      if (overlay?.on.checked || overlay?.frozen) return;
      const now = performance.now();
      const key = response.headers.get("X-Preview-Frame");
      if (key && entry.url && key === entry.key) return;
      entry.failed = false;
      entry.key = key;
      entry.frameAt = now;
      entry.latency = Math.round(now - started);
      entry.arrivals = (entry.arrivals || []).filter(t => now - t < 4000);
      entry.arrivals.push(now);
      const span = now - entry.arrivals[0];
      entry.fps = span > 500 ? ((entry.arrivals.length - 1) * 1000 / span).toFixed(1) : null;
    } else if (go2Preview) {
      entry.key = null;
      entry.frameAt = performance.now();
      entry.latency = Math.round(entry.frameAt - started);
    }
    if (entry.url) URL.revokeObjectURL(entry.url);
    entry.url = URL.createObjectURL(blob);
    if (endpoint === "camera") {
      const card = feeds.get(device.id);
      if (card) showCamera(card, device);
      const individual = individualCards.get(device.id);
      if (individual) showCamera(individual.camera, device);
    }
  } catch {
    if (preview) {
      entry.failed = true;
      entry.nextFrame = performance.now() + 400;
      return;
    }
    if (entry.url) URL.revokeObjectURL(entry.url);
    entry.url = null;
  } finally {
    entry.loading = false;
  }
}

function updateMedia(cache, capability) {
  if (document.hidden) return;
  const active = devices.filter(device => device.online && device.capabilities.includes(capability));
  const retain = go2Preview && cache === cameras ? devices.filter(d => d.linked) : active;
  removeAbsent(cache, new Set(retain.map(device => device.id)), ({ url }) => { if (url) URL.revokeObjectURL(url); });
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
setInterval(() => updateMedia(cameras, "camera"), go2Preview ? 50 : 350);
if (go2Preview) setInterval(() => {
  if (document.hidden) return;
  const age = performance.now() - fleetUpdated;
  const stale = !fleetUpdated || age > 2000 || !devices.some(d => d.online);
  const badge = $("#camera-count");
  badge.textContent = stale ? "状态中断 · 正在重连" : `端侧 ${document.body.dataset.go2Preview} · 状态请求 ${fleetLatency} ms`;
  badge.style.color = stale ? "#d97706" : "";
  for (const d of devices) {
    const card = feeds.get(d.id);
    if (card && !card.projection?.on.checked) showCamera(card, d);
  }
}, 500);
setInterval(() => updateMedia(maps, "map"), 3000);
setInterval(pollMaps, 1200);
renderMaps();
pollMaps();
poll();

// Send the independently configured panels in one validated batch.
$("#group-individual-waypoints").addEventListener("click", async () => {
  const commands = offsetPanelMembers().map(device => ({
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
