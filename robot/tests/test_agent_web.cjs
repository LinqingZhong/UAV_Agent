const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');

class Element {
  constructor(text = '', value = '') {
    this.textContent = text;
    this.value = value;
    this.dataset = {};
    this.handlers = {};
    this.children = [];
    this.classList = { toggle() {} };
  }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) {
    this.children = items;
    this.value = items[0]?.value || '';
  }
  addEventListener(name, callback) { this.handlers[name] = callback; }
  setAttribute(name, value) { this[name] = value; }
  removeAttribute(name) { delete this[name]; }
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
    window: { addEventListener() {}, showCameraFeed() {} }, URL, Map, Set });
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

test('global survey distinguishes transit, forecast, unobserved targets and backtrack reserve', () => {
  const { context } = boot();
  const turn = { events: new Element() };
  function title(event, data) {
    context.appendEvent({ id: 'run' }, turn, { event, data, timestamp: 0 });
    return turn.events.children.at(-1).children[0].children[0].textContent;
  }
  assert.match(title('initial_search_scan_completed', { remaining_actions: 24 }), /剩余探索动作 24 次/);
  assert.match(title('search_corridor_wait', {}), /等待新雷达扫描/);
  assert.match(title('search_corridor_replan', { retry: true, distance_m: 1.43 }), /重新验证原航点.*1.43 米/);
  assert.match(title('search_corridor_replan', { shortened: true, distance_m: 0.6 }), /更短.*0.6 米/);
  assert.match(title('search_corridor_unconfirmed', { fresh_scans: 0 }), /仍无法确认可飞通道.*0 次新扫描/);
  assert.match(title('search_mode_selected', { mode: 'saved_map' }), /按已加载地图规划搜索/);
  assert.match(title('search_mode_selected', { mode: 'live_mapping' }), /边建图边搜索/);
  assert.match(title('view_selected', { saved_map_goal_m: [1.3, 1.95, 0.9] }), /地图目标点 \(1.3, 1.95\)/);
  assert.match(title('search_map_saved', { path: 'D:\\maps\\search-test.uavmap' }), / · search-test.uavmap$/);
  assert.match(title('initial_scan_battery_warning', { battery_fraction: 0.32, return_battery_threshold: 0.3 }),
    /仅剩 2 个百分点/);
  assert.match(title('view_selected', { transit: true }), /中转/);
  assert.equal(title('map_area_planned', { survey_guide: '4091全局建图' }), '4091全局建图');
  assert.match(title('view_selected', { rescan_targets: [[2, 3]] }), /换角度补扫/);
  assert.match(title('frontier_exploration_finished', {
    reason: 'frontiers_exhausted', coverage_complete: true, remaining_frontier_groups: 0,
    remaining_frontier_unknown_cells: 0, connected_free_cells: 23,
    disconnected_frontier_unknown_cells: 4, rescan_count: 2,
  }), /未知格 0.*连通空闲格 23.*补扫 2 次.*不连通区域另有 4 个/);
  assert.match(title('view_selected', { lidar_gain: 1.27, frontier_unknown_cells: 8 }), /未知格 8.*收益 1.27/);
  assert.match(title('frontier_exploration_finished', {
    reason: 'frontiers_blocked', coverage_complete: false, remaining_frontier_groups: 3,
    remaining_frontier_unknown_cells: 8, deferred_frontier_unknown_cells: 5,
  }), /覆盖未完成.*未知格 8.*5 格已暂停补扫/);
  assert.match(title('return_battery_reserve_reached', {
    backtrack_m: 49.47, return_battery_threshold: 0.52,
  }), /回退路线 49.5 米.*52%/);
});

test('approach events show the range interval, verification failures and stationary retries', () => {
  const { context } = boot();
  const turn = { events: new Element() };
  function title(event, data) {
    context.appendEvent({ id: 'run' }, turn, { event, data, timestamp: 0 });
    return turn.events.children.at(-1).children[0].children[0].textContent;
  }
  assert.match(title('photo_distance_checked', {
    estimate: { source: 'visual_features', estimate_m: 2.86, lower_m: 2.57, upper_m: 3.20 },
    accepted: false,
  }), /特征点跟踪 2.86 米.*2.57～3.20 米.*未通过/);
  assert.match(title('candidate_verification_failed', { detail: 'required text unverified: ABC' }), /文字不匹配/);
  assert.match(title('photo_range_recheck', {}), /原地补测/);
  assert.match(title('approach_target_reacquire', { turn: false }), /保持朝向/);
});

test('Agent shows a single detection and review pipeline and discloses cloud uploads', () => {
  const { context, elements } = boot();
  vm.runInContext("$('run-device').value = '*'; updateComposer(); renderDevices();", context);
  assert.match(elements.get('composer-help').textContent, /云端 Qwen.*上传候选裁图.*相机画面/);
  for (const card of elements.get('devices').children) {
    assert.match(card.children[2].textContent, /OWLv2 检测.*Qwen 复核/);
  }
});

test('single and broadcast submissions omit vision settings and retries keep the request ID', async () => {
  const { context, elements } = boot();
  vm.runInContext(`$('run-device').value = 'a'; state.selected = 's'; updateComposer();
    var sent = [], sequence = 0;
    crypto.randomUUID = () => String(++sequence);
    refresh = async () => {};
    api = async (path, body) => { sent.push([path,body]); throw Error('timeout'); };`, context);
  const submit = () => elements.get('composer').handlers.submit({ preventDefault() {} });
  await submit();
  await submit();
  vm.runInContext("$('run-device').value = '*'; updateComposer()", context);
  await submit();
  const requests = JSON.parse(vm.runInContext('JSON.stringify(sent)', context));
  assert.ok(requests.every(([, body]) => !('vision_mode' in body)));
  assert.deepEqual(requests.map(([,body]) => body.request_id), ['1','1','2']);
  assert.match(requests[2][0], /\/batch$/);
  assert.deepEqual(Object.keys(requests[2][1].instructions), ['a','b']);
});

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

test('a stalled presence call cannot delay another aircraft or queue duplicates', async () => {
  const { context } = boot();
  vm.runInContext(`
    state.activeRuns = [{id:'one'}, {id:'two'}];
    var calls = [];
    api = (path) => {
      calls.push(path.split('/')[4]);
      return path.includes('/one/') ? new Promise(() => {}) : Promise.resolve({ok:true});
    };
  `, context);
  await vm.runInContext('presence()', context);
  await vm.runInContext('presence()', context);
  assert.deepEqual(Array.from(context.calls), ['one', 'two', 'two']);
});

test('paced replies drive fresh page beats without timers and never outlive the page or run', async () => {
  for (const stop of ['pageOpen = false', 'state.activeRuns = []', 'state.connected = false']) {
    const { context } = boot();
    vm.runInContext(`
      document.visibilityState = 'hidden';
      state.activeRuns = [{id:'one'}];
      var beats = [];
      api = async (path, body) => {
        beats.push(body);
        if (beats.length === 3) { ${stop}; }
        return {ok:true, paced:beats.length < 5};
      };
    `, context);
    await vm.runInContext('pulse(state.activeRuns[0])', context);
    assert.equal(context.beats.length, 3);
    assert.ok(context.beats.every(body => body.paced && body.visibility === 'hidden'));
    assert.equal(vm.runInContext('pendingPulses.size', context), 0);
  }
});

test('a refused pulse waits for the fallback tick', async () => {
  const { context } = boot();
  vm.runInContext(`
    state.activeRuns = [{id:'one'}];
    var calls = 0;
    api = async () => ({ok:false, paced:++calls < 4});
  `, context);
  await vm.runInContext('pulse(state.activeRuns[0])', context);
  assert.equal(context.calls, 1);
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

test('live cameras share a frame, align labels with letterboxing and clear old reviews', async () => {
  const window = { devicePixelRatio: 2 };
  const requests = [], strokes = [], labels = [];
  const flush = () => new Promise(resolve => setImmediate(resolve));
  let tick, serial = 0, fail = false;
  const boxes = [
    { target: '蓝色水瓶', score: 0.8137, box: [100, 200, 500, 800], verified: false },
    { target: '背包', score: 0.47, box: [625, 200, 950, 800], verified: true },
  ];
  const context = vm.createContext({
    window, document: { addEventListener() {} }, AbortSignal,
    setInterval(fn) { tick = fn; },
    URL: { createObjectURL: () => 'blob:' + (++serial), revokeObjectURL() {} },
    ResizeObserver: class { observe() {} disconnect() {} },
    async fetch(path) {
      requests.push(path);
      return {
        ok: !fail, blob: async () => ({}),
        headers: { get: name => name === 'X-Detections' && boxes.length ? JSON.stringify(boxes) : null },
      };
    },
  });
  vm.runInContext(readFileSync(`${__dirname}/../robot_sdk/web/camera.js`, 'utf8'), context);
  function camera(width, height) {
    const ctx = {
      scale() {}, measureText: text => ({ width: text.length * 6 }), fillRect() {},
      strokeRect(...args) { if (this.lineWidth === 2) strokes.push([this.strokeStyle, ...args]); },
      fillText(text) { labels.push(text); },
    };
    const canvas = { getContext: () => ctx }, placeholder = {};
    const image = Object.assign(new Element(), {
      parentElement: { querySelector: sel => sel === '.camera-overlay' ? canvas : placeholder },
      clientWidth: width, clientHeight: height, naturalWidth: 200, naturalHeight: 200,
      isConnected: true, decode: async () => {},
    });
    return { image, canvas, placeholder };
  }
  const a = camera(400, 200), b = camera(200, 400);
  window.showCameraFeed(a.image, 'OWL-01');
  window.showCameraFeed(b.image, 'OWL-01');
  await flush();
  assert.deepEqual(requests, ['/api/camera/OWL-01?overlay=1']);
  assert.equal(a.image.src, b.image.src);
  assert.equal(a.canvas.width, 800);
  assert.deepEqual(strokes[0], ['#ffce42', 120, 40, 80, 120]);
  assert.deepEqual(strokes[2], ['#ffce42', 20, 140, 80, 120]);
  assert.equal(strokes[1][0], '#42ed87');
  assert.deepEqual(labels.slice(0, 2), ['蓝色水瓶  81.4%', '✓ 背包  47.0%']);
  boxes[0].verified = true;
  tick();
  await flush();
  assert.equal(strokes[4][0], '#42ed87');
  assert.equal(labels[4], '✓ 蓝色水瓶  81.4%');
  window.showCameraFeed(a.image, null);
  assert.ok(a.image.hidden && a.canvas.hidden && !a.placeholder.hidden);
  assert.ok(!b.canvas.hidden);
  boxes.length = 0;
  tick();
  await flush();
  assert.ok(!b.image.hidden && b.canvas.hidden);
  fail = true;
  tick();
  await flush();
  assert.ok(b.image.hidden && b.canvas.hidden && !b.placeholder.hidden);
});
