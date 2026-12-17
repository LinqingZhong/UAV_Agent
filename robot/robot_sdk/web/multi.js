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
let agentVision = {};
let visionRevision = 0;
const uncertainBackends = new Set();
const backendNames = { native: "Native", ego_planner: "EGO Planner", captain: "Captain" };
const tunnelLabels = {
  connecting: "云端视觉连接中…", reconnecting: "SSH 隧道断开，正在重连…",
  ready: "云端视觉已连接。", model_missing: "云端未提供指定模型。",
  service_unavailable: "SSH 已连接，正在等待模型服务。",
  port_busy: "本地端口已占用，正在等待模型服务。",
  ssh_unavailable: "无法启动 SSH，请检查本机 OpenSSH。",
};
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

function canMove(targets, capability, axis) {
  return targets.length > 0 && targets.every(device =>
    device.motion_ready && device.localised && device.capabilities.includes(capability)
    && device.job?.status !== "running" && (!axis || device.axes.includes(axis))
  );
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
    await send("jog", active.ids, { axes: active.values, seq: sequence() }, { signal: timeout.signal });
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
  const submit = $("button", form);
  function offset() {
    return ranges.map(input => input.disabled ? 0 : input.valueAsNumber);
  }
  function refresh() {
    const targets = members(scope);
    for (const [axis, button] of wheels) button.disabled = !canMove(targets, "velocity", axis);
    ranges.forEach((input, index) => {
      input.disabled = !canMove(targets, "waypoint", commandAxes[index]);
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
    perform("waypoint", members(scope).map(device => device.id), { offset: values });
  });
  return { root, refresh, offset };
}

async function perform(action, ids, fields = {}) {
  if (!ids.length || ids.some(id => pending.has(id))) return;
  for (const id of ids) pending.add(id);
  render();
  try {
    await send(action, ids, fields);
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

function updateVision(id, card, busy) {
  const settings = agentVision[id];
  const group = $(".device-vision", card.node);
  group.hidden = !settings;
  if (!settings) return;
  const cloud = settings.mode === "cloud_vision";
  const available = settings.options.includes("cloud_vision");
  const locked = busy || settings.busy || card.visionPending;
  card.local.setAttribute("aria-pressed", String(!cloud));
  card.cloud.setAttribute("aria-pressed", String(cloud));
  card.local.disabled = Boolean(locked);
  card.cloud.disabled = Boolean(locked || !available);
  const hint = $(".vision-hint", group);
  const text = card.visionPending ? "正在切换视觉模式…"
    : !available ? "此设备未配置云端视觉。"
    : cloud ? (tunnelLabels[settings.tunnel] || "请先连接云端服务。") + "找物和目标拍照会上传相机图像。" : "";
  if (hint.textContent !== text) hint.textContent = text;
  hint.hidden = !text;
}

async function setVision(id, mode) {
  const card = deviceCards.get(id);
  const settings = agentVision[id];
  if (!settings || settings.mode === mode || card.visionPending || settings.busy) return;
  card.visionPending = true;
  updateDevice(getDevice(id));
  try {
    const result = await request("/api/agent/vision", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device: id, vision_mode: mode }),
      signal: AbortSignal.timeout(4000),
    });
    // Ignore a fleet snapshot requested before this acknowledgement.
    visionRevision++;
    if (agentVision[id]) agentVision[id].mode = result.vision_mode;
    notify(id + (mode === "cloud_vision" ? " 已选择云端视觉" : " 已选择本地视觉"));
  } catch (error) {
    notify(error.message, true);
  } finally {
    card.visionPending = false;
    if (getDevice(id)) updateDevice(getDevice(id));
    poll();
  }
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
  const local = $(".vision-local", node);
  const cloud = $(".vision-cloud", node);
  $(".vision-options", node).setAttribute("aria-label", device.id + " 的 Agent 视觉模式");
  local.addEventListener("click", () => setVision(device.id, "edge"));
  cloud.addEventListener("click", () => setVision(device.id, "cloud_vision"));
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
  return { node, switches, choice, apply, local, cloud };
}

function updateDevice(device) {
  if (!deviceCards.has(device.id)) deviceCards.set(device.id, deviceTile(device));
  const card = deviceCards.get(device.id);
  const { node, switches, choice, apply } = card;
  const busy = pending.has(device.id);
  updateVision(device.id, card, busy || device.agent_busy);
  const backendPending = device.backend_pending || uncertainBackends.has(device.id);
  const states = { connect: device.linked, sdk: device.sdk, control: device.enabled };
  const disabled = {
    connect: (device.can_start && device.sdk) || device.enabled,
    sdk: backendPending || !device.linked || !device.can_start
      || (device.sdk && device.online && (device.landed_state !== 1 || device.armed)),
    control: backendPending || !device.controllable || (!device.enabled && (!device.online || !device.localised)),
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

function makeIndividual(device) {
  const root = colorize(clone("individual-template"), device);
  $("h3", root).textContent = device.id;
  const camera = makeCamera(device);
  $(".individual-camera", root).append(camera);
  const controls = makeControls(device.id);
  $(".individual-controls", root).append(controls.root);
  for (const button of root.querySelectorAll("[data-flight]")) {
    button.addEventListener("click", () => {
      clearInputs();
      const height = $(".height-label input", root).valueAsNumber;
      perform(button.dataset.flight, [device.id], { height });
    });
  }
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
    renderMaps();
  } catch {
    // The 3D map is independent of command and telemetry polling.
  } finally {
    mapBusy = false;
  }
}

function render() {
  window.updateRecordingDevices?.(devices);
  $("#group-individual-waypoints").disabled = members("group").length < 2;
  const linked = devices.filter(device => device.linked);
  const controlled = devices.filter(device => device.enabled && device.online && !device.agent_busy);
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
  $("#individual-empty").hidden = controlled.length > 0;
  removeAbsent(feeds, new Set(linked.map(device => device.id)), node => node.remove());
  removeAbsent(individualCards, new Set(controlled.map(device => device.id)), ({ root }) => root.remove());
  for (const device of linked) {
    if (!feeds.has(device.id)) {
      const node = makeCamera(device);
      feeds.set(device.id, node);
      $("#feeds").append(node);
    }
    showCamera(feeds.get(device.id), device);
  }
  for (const device of controlled) updateIndividual(device);
  $("#group-targets").textContent = controlled.length ? controlled.map(device => device.id).join(" · ") : "解锁设备控制后可编组";
  $("#group-hold").disabled = !controlled.some(device => device.motion_ready);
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
  const revision = visionRevision;
  try {
    const result = await request("/api/fleet");
    if (revision === visionRevision) agentVision = result.agent_vision || {};
    devices = result.devices;
    for (const device of devices) {
      if (device.linked && !pending.has(device.id) && device.configured_backend) uncertainBackends.delete(device.id);
    }
    $("#config-changed").hidden = result.config_changed !== true;
    $("#source-changed").hidden = result.source_changed !== true;
    if (movement && movement.ids.some(id => !getDevice(id)?.enabled || !getDevice(id)?.motion_ready)) clearInputs();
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

function keyboard(event, down) {
  const scope = $("#keyboard-target").value;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (!down && heldKeys.has(key)) {
    heldKeys.delete(key);
    keyboardValue(scope);
  }
  if (!scope || !down || event.target.closest?.("input, select, textarea, [contenteditable]")) return;
  if (key === " ") {
    if (event.target.closest?.("button")) return;
    event.preventDefault();
    clearInputs();
    if (!event.repeat) perform("hover", members(scope).filter(device => device.motion_ready).map(device => device.id));
  } else if (Object.hasOwn(keyMap, key)) {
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
  perform("hover", members("group").filter(device => device.motion_ready).map(device => device.id));
});
$("#keyboard-target").addEventListener("change", clearInputs);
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
