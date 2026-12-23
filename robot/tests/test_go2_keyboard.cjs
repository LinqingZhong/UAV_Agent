const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

function fixture() {
  const listeners = new Map(), elements = new Map(), sent = [], timers = [];
  let respond = async () => ({ ok: true, json: async () => ({ results: [{ ok: true }] }) });
  const document = {
    hidden: false,
    addEventListener(name, handler) { listeners.set(name, handler); },
  };
  const window = { addEventListener(name, handler) { listeners.set(name, handler); } };
  const context = { window, document, Date, AbortSignal, setInterval(f) { timers.push(f); },
    async fetch(url, options) {
      const body = JSON.parse(options.body);
      sent.push({ url, ...body });
      return respond(body);
    },
  };
  const dog = { id: "GO2-01", provider: "go2", linked: true, sdk: true, online: true,
    enabled: true, localised: true, motion_ready: true, capabilities: ["velocity"],
    axes: ["x", "y", "yaw"], drive_model: "differential", agent_busy: false };
  const panel = {
    dogs: [dog], select: { value: dog.id }, state: { capture: false, mode: null }, version: 0,
    url: "/api/ground?device=GO2-01", error(s) { this.message = s; },
    find(s) { if (!elements.has(s)) elements.set(s, {}); return elements.get(s); },
    async fetch(url, body) { return body ? {} : { capture: true, grid: { free: [] } }; },
    render() {},
  };
  vm.runInNewContext(readFileSync(__dirname + "/../robot_sdk/web/go2_keyboard.js", "utf8")
    + "\nthis.Keyboard = Go2Keyboard;", context);
  const keyboard = panel.keyboard = new context.Keyboard(panel);
  keyboard.update();
  return { keyboard, panel, dog, document, listeners, sent,
    respond(fn) { respond = fn; },
    key(code, down = true, fields = {}) {
      const event = { code, target: {}, preventDefault() {}, ...fields };
      keyboard.key(event, down);
    },
  };
}
const flush = () => new Promise(resolve => setImmediate(resolve));

test("keys remain inert until explicit enable and differential Go2 uses A/D steering", async () => {
  const f = fixture();
  f.key("KeyW");
  await flush();
  assert.equal(f.sent.length, 0);
  await f.keyboard.enable(false);
  f.key("KeyW"); await flush();
  f.key("KeyA"); await flush();
  assert.deepEqual(f.sent.filter(s => s.action === "jog").map(s => s.axes), [[1,0,0,0], [1,0,0,1]]);
  f.key("KeyW", false); f.key("KeyA", false); await flush();
  assert.equal(f.sent.at(-1).action, "release");
  const n = f.sent.length;
  f.key("KeyQ"); await flush();
  assert.equal(f.sent.length, n);
});

test("Agent tasks and clicked navigation cannot be armed or stopped by keyboard", async () => {
  for (const mode of ["agent", "explore", "navigate", "job"]) {
    const f = fixture();
    if (mode === "agent") f.dog.agent_busy = true;
    else if (mode === "explore") f.panel.state.mode = "explore";
    else if (mode === "navigate") f.panel.state.goal = { state: "executing" };
    else f.dog.job = { status: "running" };
    await f.keyboard.enable(true); f.key("Space"); f.key("KeyW");
    await flush();
    assert.equal(f.keyboard.enabled, false);
    assert.equal(f.sent.length, 0);
  }
});

test("keyboard mapping starts a capture once and preserves it after exiting", async () => {
  const f = fixture(), captures = [];
  f.panel.fetch = async (url, body) => { if (body) captures.push(body); return { capture: true }; };
  await f.keyboard.enable(true);
  assert.equal(f.keyboard.enabled, true);
  assert.deepEqual(JSON.parse(JSON.stringify(captures)), [{ action: "start" }]);
  await f.keyboard.disable();
  assert.equal(f.panel.state.capture, true);
  await f.keyboard.enable(true);
  assert.equal(captures.length, 1);
  assert.equal(f.sent.length, 0);
});

test("Space, blur, visibility, page exit, focus and disconnected telemetry stop held input", async () => {
  for (const reason of ["space", "blur", "visibilitychange", "pagehide", "focusin", "offline", "stale"]) {
    const f = fixture();
    await f.keyboard.enable(false); f.key("KeyW"); await flush();
    if (reason === "space") f.key("Space");
    else if (reason === "offline") { f.dog.online = false; f.keyboard.update(); }
    else if (reason === "stale") { f.keyboard.freshAt = 0; await f.keyboard.tick(); }
    else {
      if (reason === "visibilitychange") f.document.hidden = true;
      f.listeners.get(reason)({ target: { closest: () => true } });
    }
    await flush();
    assert.equal(f.sent.at(-1).action, "release", reason);
    const n = f.sent.length;
    f.key("KeyW", true, { repeat: true });
    await f.keyboard.tick(); await flush();
    assert.equal(f.sent.length, n, reason);
  }
});

test("a delayed positive command has an earlier sequence than key release", async () => {
  const f = fixture();
  let reply;
  f.respond(body => body.action === "jog" ? new Promise(resolve => { reply = resolve; })
    : Promise.resolve({ ok: true, json: async () => ({ results: [{ ok: true }] }) }));
  await f.keyboard.enable(false); f.key("KeyW"); f.key("KeyW", false);
  await flush();
  assert.equal(f.sent.length, 2);
  assert.ok(f.sent[1].seq > f.sent[0].seq);
  assert.equal(f.sent[1].action, "release");
  reply({ ok: true, json: async () => ({ results: [{ ok: true }] }) });
  await flush(); await f.keyboard.tick(); await flush();
  assert.equal(f.sent.length, 2);
});

test("blur while enable or mapping is pending never activates movement", async () => {
  const f = fixture();
  f.dog.enabled = false;
  let reply;
  f.respond(() => new Promise(resolve => { reply = resolve; }));
  const enabling = f.keyboard.enable(true);
  f.listeners.get("blur")();
  reply({ ok: true, json: async () => ({ results: [{ ok: true }] }) });
  await enabling;
  assert.equal(f.keyboard.enabled, false);
  assert.equal(f.panel.state.capture, false);
  assert.deepEqual(f.sent.map(s => s.action), ["control"]);
});

test("HTTP rejection disarms without retrying positive commands", async () => {
  const f = fixture();
  f.respond(async body => ({ ok: true, json: async () => ({ results: [{ ok: body.action !== "jog", error: "任务占用" }] }) }));
  await f.keyboard.enable(false); f.key("KeyW"); await flush(); await flush();
  assert.equal(f.keyboard.enabled, false);
  assert.equal(f.sent.at(-1).action, "release");
  f.key("KeyW", true, { repeat: true }); await f.keyboard.tick();
  assert.equal(f.sent.filter(s => s.action === "jog").length, 1);
});

test("both pages load keyboard before ground panel and existing drone bindings stay intact", () => {
  for (const page of ["multi", "agent"]) {
    const html = readFileSync(__dirname + "/../robot_sdk/web/" + page + ".html", "utf8");
    assert.ok(html.indexOf('src="/go2_keyboard.js"') < html.indexOf('src="/ground.js"'));
  }
  const source = readFileSync(__dirname + "/../robot_sdk/web/multi.js", "utf8");
  const start = source.indexOf("const keyMap = "), end = source.indexOf("const heldKeys", start);
  const original = vm.runInNewContext(source.slice(start, end) + "keyMap;");
  assert.deepEqual(JSON.parse(JSON.stringify([original.a, original.d, original.q, original.e, original.r, original.f])),
    [["y",1], ["y",-1], ["yaw",1], ["yaw",-1], ["z",1], ["z",-1]]);
});
