"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const clone = id => $(`#${id}`).content.firstElementChild.cloneNode(true);
const deviceCards = new Map();
const feeds = new Map();
const individualCards = new Map();
const mapCards = new Map();
const traces = new Map();
const cameras = new Map();
const maps = new Map();
const pending = new Set();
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
    return devices.filter(device => device.linked && device.sdk && device.online && device.enabled);
  }
  const device = getDevice(scope);
  return device && device.enabled && device.online ? [device] : [];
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
  const active = flight.filter(device => device.linked && device.sdk && device.online);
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
  return { root, refresh };
}

async function perform(action, ids, fields = {}) {
  if (!ids.length || ids.some(id => pending.has(id))) return;
  for (const id of ids) pending.add(id);
  render();
  try {
    await send(action, ids, fields);
  } catch (error) {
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
  $("#devices").append(node);
  return { node, switches };
}

function updateDevice(device) {
  if (!deviceCards.has(device.id)) deviceCards.set(device.id, deviceTile(device));
  const { node, switches } = deviceCards.get(device.id);
  const busy = pending.has(device.id);
  const states = { connect: device.linked, sdk: device.sdk, control: device.enabled };
  const disabled = {
    connect: (device.can_start && device.sdk) || device.enabled,
    sdk: !device.linked || !device.can_start || (device.sdk && device.online && (device.landed_state !== 1 || device.armed)),
    control: !device.controllable || (!device.enabled && (!device.online || !device.localised)),
  };
  for (const [action, button] of switches) {
    button.setAttribute("aria-checked", states[action]);
    button.disabled = busy || disabled[action];
  }
  $(".device-state", node).textContent = device.kind === "drone" ? "无人机" : device.kind === "dog" ? "机器狗" : device.kind;
  const battery = Number.isFinite(device.battery) ? `${Math.round(device.battery * 100)}%` : "";
  $(".device-status", node).textContent = busy ? "处理中…" : device.online
    ? [device.mode, battery, device.localised ? "" : "定位异常", device.armed ? "飞控已解锁" : ""].filter(Boolean).join(" · ")
    : device.linked ? (device.sdk ? "等待 SDK 遥测" : "已连接 · SDK 未运行") : "未连接";
  $(".device-note", node).textContent = device.note;
  $(".device-note", node).hidden = !device.note;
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
  $(".view-status", card).textContent = ready ? "实时" : "";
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

function displayPosition(point, pose) {
  if (!pose) return point;
  const [offsetX, offsetY, offsetZ, yaw] = pose;
  const angle = yaw * Math.PI / 180;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [offsetX + c * point[0] - s * point[1], offsetY + s * point[0] + c * point[1], offsetZ + point[2]];
}

function track(device) {
  if (!device.linked) {
    traces.delete(device.id);
    return;
  }
  if (!device.localised || !device.position || !device.capabilities.includes("track")) return;
  if (!traces.has(device.id)) traces.set(device.id, []);
  const trail = traces.get(device.id);
  const last = trail.at(-1);
  if (!last || Math.hypot(...device.position.map((value, index) => value - last[index])) >= 0.012) {
    trail.push(device.position);
    if (trail.length > 240) trail.shift();
  }
}

function drawMap(canvas, list, aggregate) {
  const size = canvas.getBoundingClientRect();
  if (!size.width || !size.height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(size.width * ratio);
  canvas.height = Math.round(size.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const { width: w, height: h } = size;
  const lines = list.map(device => {
    const pose = aggregate ? device.map_pose : null;
    return {
      device,
      points: (traces.get(device.id) || []).map(point => displayPosition(point, pose)),
      current: displayPosition(device.position, pose),
      origin: displayPosition([0, 0, 0], pose),
    };
  });
  const points = lines.flatMap(line => [line.origin, line.current, ...line.points]);
  const xs = points.map(point => point[0]);
  const ys = points.map(point => point[1]);
  const minX = Math.min(-0.75, ...xs), maxX = Math.max(0.75, ...xs);
  const minY = Math.min(-0.75, ...ys), maxY = Math.max(0.75, ...ys);
  const scale = Math.min((w - 44) / (maxX - minX), (h - 36) / (maxY - minY));
  const x = value => w / 2 + (value - (minX + maxX) / 2) * scale;
  const y = value => h / 2 - (value - (minY + maxY) / 2) * scale;
  const step = [0.25, 0.5, 1, 2, 5, 10, 20].find(value => scale * value >= 24) || 50;
  ctx.strokeStyle = "#e6dcc5";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let g = Math.ceil((minX - 1) / step) * step; g <= maxX + 1; g += step) {
    ctx.moveTo(x(g), 0);
    ctx.lineTo(x(g), h);
  }
  for (let g = Math.ceil((minY - 1) / step) * step; g <= maxY + 1; g += step) {
    ctx.moveTo(0, y(g));
    ctx.lineTo(w, y(g));
  }
  ctx.stroke();
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#74654a";
  ctx.fillText(lines.length ? `网格 ${step} m` : "等待位置数据", 8, h - 9);
  lines.forEach(({ device, points: positions, current }, index) => {
    ctx.strokeStyle = device.color;
    ctx.fillStyle = device.color;
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    positions.forEach(([px, py], pointIndex) => pointIndex ? ctx.lineTo(x(px), y(py)) : ctx.moveTo(x(px), y(py)));
    ctx.stroke();
    ctx.save();
    ctx.translate(x(current[0]), y(current[1]));
    ctx.rotate(-(device.heading || 0) - (aggregate ? (device.map_pose?.[3] || 0) * Math.PI / 180 : 0));
    ctx.beginPath();
    ctx.moveTo(7, 0);
    ctx.lineTo(-4, -4);
    ctx.lineTo(-4, 4);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    if (aggregate) ctx.fillText(device.id, Math.min(x(current[0]) + 9, w - 49), y(current[1]) - 7 - index % 4 * 12);
  });
}

function renderMaps() {
  const mapped = devices.filter(device => device.online && device.localised && device.position && device.capabilities.includes("track"));
  const withMaps = devices.filter(device => device.online && (mapped.includes(device) || device.capabilities.includes("map")));
  removeAbsent(mapCards, new Set(withMaps.map(device => device.id)), node => node.remove());
  const legend = $("#map-legend");
  legend.replaceChildren(...mapped.map(device => {
    const node = colorize(document.createElement("span"), device);
    node.className = "device-label";
    const dot = document.createElement("i");
    dot.className = "device-dot";
    node.append(dot, device.id);
    return node;
  }));
  $("#map-frame").textContent = mapped.length && mapped.every(device => device.map_pose) ? "已配置共享坐标" : "局部原点叠加";
  drawMap($("#fleet-map"), mapped, true);
  for (const device of withMaps) {
    if (!mapCards.has(device.id)) {
      const node = colorize(clone("map-template"), device);
      $("h3", node).textContent = device.id;
      $("canvas", node).setAttribute("aria-label", `${device.id} 局部轨迹`);
      $("#device-maps").append(node);
      mapCards.set(device.id, node);
    }
    const node = mapCards.get(device.id);
    const canvas = $("canvas", node);
    canvas.hidden = !mapped.includes(device);
    $(".coordinates", node).textContent = device.position?.map(value => value.toFixed(2)).join(" / ") || "";
    if (!canvas.hidden) drawMap(canvas, [device], false);
    const image = $(".map-image", node);
    const url = maps.get(device.id)?.url;
    image.hidden = !url;
    if (url && image.getAttribute("src") !== url) image.src = url;
  }
}

function render() {
  const linked = devices.filter(device => device.linked);
  const controlled = devices.filter(device => device.enabled && device.online);
  for (const device of devices) updateDevice(device);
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
  if (selectable.join() !== [...select.options].slice(2).map(option => option.value).join()) {
    while (select.options.length > 2) select.remove(2);
    for (const id of selectable) select.add(new Option(id, id));
    select.value = selectable.includes(selected) || selected === "group" ? selected : "";
  }
  groupControls.refresh();
  renderMaps();
}

async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    const result = await request("/api/fleet");
    devices = result.devices;
    for (const device of devices) track(device);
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
poll();
