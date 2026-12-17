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
  vm.runInContext(source, context, { filename: 'multi.js' });
  await new Promise(setImmediate);
  return { document, requests, intervals, context, devices };
}

const healthyView = class { set() {} dispose() {} };
test('fleet vision selection updates just the chosen device without an SDK command', async () => {
  const { document, intervals, context, devices } = await boot(healthyView);
  const poll = intervals.find(callback => callback.name === 'poll');
  const [a, b] = document.querySelector('#devices').children;
  assert.equal(a.querySelector('.device-vision').hidden, true);
  const vision = {
    'OWL-01': {mode: 'edge', options: ['edge', 'cloud_vision']},
    'OWL-02': {mode: 'edge', options: ['edge']},
  };
  const writes = [];
  context.fetch = async (path, options) => {
    if (path === '/api/fleet') return {ok: true, json: async () => ({devices, agent_vision: vision})};
    const body = JSON.parse(options.body);
    writes.push([path, body]);
    vision[body.device].mode = body.vision_mode;
    return {ok: true, json: async () => body};
  };
  await poll();
  const local = a.querySelector('.vision-local');
  const cloud = a.querySelector('.vision-cloud');
  assert.equal(a.querySelector('.device-vision').hidden, false);
  assert.equal(local.getAttribute('aria-pressed'), 'true');
  assert.equal(cloud.disabled, false);
  assert.equal(b.querySelector('.vision-cloud').disabled, true);
  await cloud.handlers.get('click')();
  await new Promise(setImmediate);
  assert.deepEqual(writes, [['/api/agent/vision', {device: 'OWL-01', vision_mode: 'cloud_vision'}]]);
  assert.equal(cloud.getAttribute('aria-pressed'), 'true');
  assert.equal(b.querySelector('.vision-local').getAttribute('aria-pressed'), 'true');
  assert.match(a.querySelector('.device-vision').querySelector('.vision-hint').textContent, /上传相机图像/);
  vision['OWL-01'].tunnel = 'reconnecting';
  await poll();
  assert.match(a.querySelector('.device-vision').querySelector('.vision-hint').textContent, /重连/);
  vision['OWL-01'].tunnel = 'ready';
  await poll();
  assert.match(a.querySelector('.device-vision').querySelector('.vision-hint').textContent, /云端视觉已连接/);
  vision['OWL-01'].busy = true;
  await poll();
  assert.equal(local.disabled, true);
  await local.handlers.get('click')();
  assert.equal(writes.length, 1);
  vision['OWL-01'].busy = false;
  await poll();
  await local.handlers.get('click')();
  assert.equal(local.getAttribute('aria-pressed'), 'true');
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
