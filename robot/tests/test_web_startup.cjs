// Run with: node --test robot/tests/test_web_startup.cjs
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');

const source = readFileSync(`${__dirname}/../robot_sdk/web/multi.js`, 'utf8');

// A minimal DOM for executing the complete console startup without a browser.
class Element {
  constructor() {
    this.children = [];
    this.nodes = new Map();
    this.attributes = new Map();
    this.handlers = new Map();
    this.style = { setProperty() {} };
    this.classList = { toggle() {} };
    this.options = [{ value: '' }, { value: 'group' }];
    this.value = '';
    this.textContent = '';
  }
  querySelector(selector) {
    if (!this.nodes.has(selector)) this.nodes.set(selector, new Element());
    return this.nodes.get(selector);
  }
  querySelectorAll(selector) {
    if (selector === '[data-switch]') {
      return ['connect', 'sdk', 'control'].map(action => {
        const button = this.querySelector(`[data-switch=${action}]`);
        button.dataset = { switch: action };
        return button;
      });
    }
    return [];
  }
  get content() { return { firstElementChild: this }; }
  cloneNode() { return new Element(); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name); }
  addEventListener(name, callback) { this.handlers.set(name, callback); }
}

async function boot(View, mapsAvailable = true) {
  const document = new Element();
  document.hidden = false;
  document.createElement = () => new Element();
  const requests = [];
  const intervals = [];
  const devices = ['OWL-01', 'OWL-02'].map(id => ({
    id, name: 'OWL mini3L', kind: 'drone', provider: 'owl',
    capabilities: ['flight', 'map3d'], axes: [], linked: false,
    sdk: false, online: false, enabled: false, note: '',
  }));
  const context = vm.createContext({
    document, window: new Element(), console: { warn() {} },
    AbortSignal, AbortController, setTimeout() {}, clearTimeout() {},
    setInterval(callback) { intervals.push(callback); },
    async fetch(path) {
      requests.push(path);
      return {
        ok: path !== '/api/maps' || mapsAvailable,
        async json() {
          if (path === '/api/fleet') return { devices };
          return mapsAvailable ? {} : { error: '找不到接口' };
        },
      };
    },
    ...(View ? { VoxelView: View } : {}),
  });
  context.window.showCameraFeed = () => {};
  vm.runInContext(source, context, { filename: 'multi.js' });
  await new Promise(setImmediate);
  return { document, requests, intervals, context, devices };
}

const healthyView = class { set() {} dispose() {} };
test('fleet shows read-only Qwen tunnel health without a mode switch', async () => {
  const { document, intervals, context, devices } = await boot(healthyView);
  const poll = intervals.find(callback => callback.name === 'poll');
  const [a, b] = document.querySelector('#devices').children;
  const hint = a.querySelector('.vision-hint');
  assert.equal(hint.hidden, true);
  const vision = {'OWL-01': {tunnel: 'reconnecting'}};
  context.fetch = async (path, options) => {
    assert.equal(path, '/api/fleet');
    assert.notEqual(options?.method, 'POST');
    return {ok: true, json: async () => ({devices, agent_vision: vision})};
  };
  await poll();
  assert.match(hint.textContent, /重连/);
  assert.equal(b.querySelector('.vision-hint').hidden, true);
  vision['OWL-01'].tunnel = 'ready';
  await poll();
  assert.match(hint.textContent, /Qwen 已连接/);
  assert.doesNotMatch(source, /vision-local|vision-cloud|api\/agent\/vision/);
});

const scenarios = [
  ['map script is missing (404)', undefined],
  ['map constructor throws', class { constructor() { throw Error('canvas unavailable'); } }],
  ['map drawing throws', class { set() { throw Error('draw failed'); } }],
  ['map API is missing on an older service', healthyView, false],
  ['map component works normally', healthyView],
];

for (const [name, View, mapsAvailable] of scenarios) {
  test(`device discovery and reconnection survive when ${name}`, async () => {
    const { document, requests, intervals } = await boot(View, mapsAvailable);
    const cards = document.querySelector('#devices').children;
    assert.equal(document.querySelector('#device-count').textContent, 2);
    assert.deepEqual(cards.map(card => card.querySelector('h3').textContent), ['OWL-01', 'OWL-02']);
    for (const card of cards) {
      const button = card.querySelector('[data-switch=connect]');
      assert.equal(button.disabled, false);
      assert.equal(button.getAttribute('aria-checked'), 'false');
      assert.equal(typeof button.handlers.get('click'), 'function');
    }
    // A later poll must continue working, rather than only the first render.
    const poll = intervals.find(callback => callback.name === 'poll');
    await poll();
    assert.equal(requests.filter(path => path === '/api/fleet').length, 2);
    assert.equal(document.querySelector('#devices').children.length, 2);
    assert.match(document.querySelector('#survey-unavailable').textContent, /当前端口重启/);
    if (!View || name.includes('constructor')) {
      assert.match(document.querySelector('#map-frame').textContent, /地图组件加载失败/);
      assert.equal(requests.includes('/api/maps'), false);
    } else if (name.includes('drawing')) {
      assert.match(document.querySelector('#map-frame').textContent, /绘制失败/);
    }
  });
}
