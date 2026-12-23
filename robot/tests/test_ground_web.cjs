const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

function panel() {
  const source = readFileSync(__dirname + "/../robot_sdk/web/ground.js", "utf8");
  const elements = new Map();
  const root = {
    hidden: true,
    querySelector(selector) {
      if (!elements.has(selector)) elements.set(selector, {});
      return elements.get(selector);
    },
    addEventListener() {},
  };
  const context = {
    window: {}, document: { getElementById: () => root, body: { classList: { contains: () => false } } },
    ResizeObserver: class { observe() {} }, setInterval() {},
  };
  vm.runInNewContext(source, context);
  const map = context.window.groundPanel;
  map.draw = () => {};
  map.dogs = [{ id: "Go2", enabled: true, motion_ready: true }];
  map.select.value = "Go2";
  map.state = { activation: "map", token: "pose", capture: true, frames: 3, mode: "explore" };
  map.url = "/api/ground?device=Go2";
  return map;
}

test("live preview retains exploration until separate click confirmation", async () => {
  const map = panel();
  const sent = [];
  map.fetch = async (url, body) => {
    sent.push(body);
    return { route: [[0,0], body.target] };
  };
  await map.perform("preview", [1, 2]);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].action, "preview");
  assert.equal(map.button("navigate").disabled, false);
  await map.perform("navigate");
  assert.deepEqual(JSON.parse(JSON.stringify(sent[1])), {
    action: "navigate", activation: "map", token: "pose", target: [1, 2],
  });
  assert.equal(map.button("navigate").disabled, true);
});

test("new alignment invalidates pending confirmation even on the same map", async () => {
  const map = panel();
  map.preview = { target: [1, 2], route: [] };
  map.root.hidden = false;
  map.fetch = async () => ({ activation: "map", token: "new-pose", revision: "2" });
  await map.refresh();
  assert.equal(map.preview, null);
  assert.equal(map.button("navigate").disabled, true);
});

test("a paused exploration can resume after arrival but not mid-navigation", () => {
  const map = panel();
  map.state.mode = "navigate";
  map.state.goal = { state: "executing", target: [1,2] };
  map.render();
  assert.equal(map.button("resume").hidden, true);
  assert.equal(map.button("cancel").hidden, false);
  map.state.mode = "paused";
  map.state.goal.state = "arrived";
  map.render();
  assert.equal(map.button("resume").hidden, false);
  assert.equal(map.button("resume").disabled, false);
});
