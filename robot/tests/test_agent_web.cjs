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
