const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(__dirname + "/../robot_sdk/web/survey.js", "utf8");

function boot(request) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, {
        handlers: new Map(),
        value: "",
        valueAsNumber: NaN,
        addEventListener(name, handler) { this.handlers.set(name, handler); },
        getBoundingClientRect() { return { left: 10, top: 20 }; },
      });
    }
    return elements.get(id);
  }
  element("survey-panel").querySelector = element;
  const context = vm.createContext({
    document: { hidden: false, getElementById: element },
    ResizeObserver: class { observe() {} },
    AbortSignal,
    setInterval() {},
  });
  const Panel = vm.runInContext(source + "\nSurveyPanel", context);
  element("survey-panel").hidden = true;
  const panel = new Panel(request, () => {});
  panel.render = () => {};
  return { panel, element };
}

test("selecting a point requires confirmation and retains the selected map and alignment", async () => {
  const calls = [];
  const state = {
    api_version: 2,
    activation: "saved-map",
    devices: { "OWL-01": { ready: true, token: "alignment", can_navigate: true, position: [0, 0, 1.1] } },
  };
  const request = async (path, options) => {
    if (options?.method === "POST") calls.push([path, options.headers["X-Survey-API-Version"], JSON.parse(options.body)]);
    return state;
  };
  const { panel, element } = boot(request);
  await new Promise(setImmediate);
  element("#survey-device").value = "OWL-01";
  panel.project = (x, y) => [x / 10, y / 10];
  element("#survey-slice").handlers.get("click")({ clientX: 30, clientY: 40 });
  assert.equal(calls.length, 0);
  state.devices["OWL-01"].token = "new-alignment";
  element("#survey-send").handlers.get("click")();
  assert.equal(calls.length, 0);
  element("#survey-slice").handlers.get("click")({ clientX: 30, clientY: 40 });
  element("#survey-send").handlers.get("click")();
  assert.deepEqual(calls, [["/api/survey/action", "2", {
    action: "navigate", device: "OWL-01", target: [2, 2, 1.1], activation: "saved-map", token: "new-alignment",
  }]]);
  await new Promise(setImmediate);
});

test("older or incompatible survey services show a diagnostic, then recover when updated", async () => {
  let response = new Error("HTTP 404");
  const { panel, element } = boot(async () => {
    if (response instanceof Error) throw response;
    return response;
  });
  await new Promise(setImmediate);
  assert.equal(element("survey-panel").hidden, true);
  assert.match(element("survey-unavailable").textContent, /HTTP 404/);
  response = { api_version: 999 };
  await panel.refresh();
  assert.equal(element("survey-panel").hidden, true);
  assert.match(element("survey-unavailable").textContent, /版本不一致/);
  response = { api_version: 2, activation: null };
  await panel.refresh();
  assert.equal(element("survey-panel").hidden, false);
  assert.equal(element("survey-unavailable").hidden, true);
});

test("finish submits the optional name and displays the path returned by the console", async () => {
  const path = "D:\\UAV_agent\\maps\\survey\\走廊.uavmap";
  let ready = { api_version: 2, activation: null, capture: { device: "OWL-01", frames: 2 } };
  const { panel, element } = boot(async (_, options) => {
    if (options?.method === "POST") {
      assert.deepEqual(JSON.parse(options.body), { action: "finish", device: "OWL-01", name: "走廊" });
      ready = { api_version: 2, activation: "new-map", saved_path: path, map: null };
    }
    return ready;
  });
  await new Promise(setImmediate);
  panel.refresh = async () => {};
  panel.render = Object.getPrototypeOf(panel).render;
  element("#survey-device").value = "OWL-01";
  element("#survey-name").value = "走廊";
  await element("#survey-finish").handlers.get("click")();
  assert.equal(element("#survey-saved-path").hidden, false);
  assert.equal(element("#survey-saved-path").textContent, "地图已保存到 " + path);
  assert.equal(element("#survey-download").download, "走廊.uavmap");
});
