const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');

class Element {
  constructor(text = '', value = '') {
    this.textContent = text;
    this.value = value;
    this.dataset = {};
    this.children = [];
    this.classList = { toggle() {} };
  }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) {
    this.children = items;
    this.value = items[0]?.value || '';
  }
  addEventListener() {}
  setAttribute() {}
}

function boot() {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    createElement() { return new Element(); },
    addEventListener() {},
  };
  const context = vm.createContext({ document, Option: Element, console,
    setTimeout() {}, clearTimeout() {}, crypto: { randomUUID: () => 'request' },
    window: { addEventListener() {} }, URL, Map, Set });
  const source = readFileSync(`${__dirname}/../robot_sdk/web/agent.js`, 'utf8').replace(/poll\(\);\s*$/, '');
  vm.runInContext(source, context);
  vm.runInContext(`
    state.connected = true;
    state.configured = ['a', 'b'];
    state.session = {devices: ['a', 'b']};
    state.devices = new Map([['a', {online: true}], ['b', {online: true}]]);
    $('instruction').value = '查看状态';
  `, context);
  return { context, elements };
}

test('an online camera shows an out-of-range measurement until it recovers', () => {
  const { context } = boot();
  const summary = vm.runInContext(`deviceSummary({online:true, gimbal_warning:'云台越界 111.6°'})`, context);
  assert.match(summary, /^云台越界 111\.6°/);
  assert.doesNotMatch(vm.runInContext('deviceSummary({online:true})', context), /云台/);
});

test('one busy device does not disable a different device, but blocks broadcast', () => {
  const { context, elements } = boot();
  vm.runInContext(`state.activeRuns = [{id: 'run-b', device: 'b', status: 'running'}];
    $('run-device').value = 'a'; updateComposer();`, context);
  assert.equal(elements.get('submit-run').disabled, false);
  vm.runInContext(`$('run-device').value = 'b'; updateComposer();`, context);
  assert.equal(elements.get('submit-run').disabled, true);
  vm.runInContext(`$('run-device').value = '*'; updateComposer();`, context);
  assert.equal(elements.get('submit-run').disabled, true);
});

test('operator landing targets the selected run, not the first active aircraft', async () => {
  const { context, elements } = boot();
  vm.runInContext(`state.activeRuns = [
    {id: 'run-a', device: 'a', status: 'running', acquired: 1},
    {id: 'run-b', device: 'b', status: 'running', acquired: 1}];
    renderOperator(); $('operator-run').value = 'run-b'; renderOperator();
    var requests = [];
    api = async (path, body) => { requests.push(path); return {...state.active, status: 'landing'}; };
    refresh = async () => {};
  `, context);
  assert.equal(elements.get('operator-run').children.length, 2);
  await vm.runInContext(`operator('land')`, context);
  assert.deepEqual(Array.from(vm.runInContext('requests', context)), ['/api/agent/runs/run-b/land']);
});

test('page heartbeats cover every active task and stop when disconnected', async () => {
  const { context } = boot();
  vm.runInContext("state.activeRuns = [{id:'run-a'}, {id:'run-b'}]; var heartbeats = [];" +
    "api = async (path) => { heartbeats.push(path); if (path.includes('run-b')) throw Error('offline'); };", context);
  await vm.runInContext('presence()', context);
  assert.deepEqual(Array.from(vm.runInContext('heartbeats', context)), [
    '/api/agent/runs/run-a/presence', '/api/agent/runs/run-b/presence',
  ]);
  vm.runInContext('state.connected = false; heartbeats = [];', context);
  await vm.runInContext('presence()', context);
  assert.equal(vm.runInContext('heartbeats.length', context), 0);
});

test('OWL telemetry distinguishes lost RC from lost console without disabling landing', () => {
  const { context, elements } = boot();
  vm.runInContext(`
    state.session.devices = ['a'];
    state.devices.set('a', {provider:'owl', online:true, airborne:true, rc_ok:true});
    state.activeRuns = [{id:'run-a', device:'a', status:'running', acquired:1}];
    renderDevices(); renderOperator();
  `, context);
  const summary = () => elements.get('devices').children[0].children[1].textContent;
  assert.match(summary(), /收到遥控输入/);
  vm.runInContext("state.devices.get('a').rc_ok = false; renderDevices(); renderOperator();", context);
  assert.match(summary(), /空中.*未收到遥控输入/);
  assert.equal(elements.get('land-run').disabled, false);
  assert.equal(elements.get('stop-run').disabled, false);
  vm.runInContext('state.connected = false; renderDevices();', context);
  assert.match(summary(), /状态未知/);
  assert.doesNotMatch(summary(), /空中|收到遥控输入/);
});
