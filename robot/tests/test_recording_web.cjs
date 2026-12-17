const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const vm = require('node:vm');

const source = readFileSync(`${__dirname}/../robot_sdk/web/recording.js`, 'utf8');
const drones = ['A', 'B'].map(id => ({ id, kind: 'drone', online: true, sdk: true, capabilities: ['camera'] }));

class Element {
  constructor(text = '', value = '') {
    this.value = value;
    this.textContent = text;
    this.classList = { toggle() {} };
  }
  addEventListener(name, callback) { this[name] = callback; }
  setAttribute(name, value) { this[name] = value; }
  replaceChildren(...options) { this.value = options[0]?.value || ''; }
}

async function page(fetch) {
  const elements = {};
  const window = new Element();
  let poll;
  const document = {
    addEventListener() {},
    getElementById(id) { return elements[id] ??= new Element(); },
  };
  vm.runInNewContext(source, {
    window, document, fetch, Option: Element, AbortSignal, crypto: require('node:crypto'),
    setInterval(callback) { poll = callback; }, setTimeout() {}, clearTimeout() {},
  });
  await new Promise(setImmediate);
  return {
    poll, update: window.updateRecordingDevices,
    button: elements['record-toggle'], selector: elements['record-device'],
    label: elements['record-label'], notice: elements['record-notice'],
  };
}

test('Agent starts on the current camera and fleet stops the same session after camera selection changes', async () => {
  let state = { status: 'idle', session: '' };
  const writes = [];
  const fetch = async (path, options) => {
    assert.equal(path, '/api/recording');
    if (options.body) {
      const action = JSON.parse(options.body);
      writes.push(action);
      state = action.action === 'start'
        ? { status: 'recording', session: 'one', device: action.device, seconds: 65 }
        : { status: 'idle', session: 'one', path: 'recordings/one' };
    }
    return { ok: true, json: async () => state };
  };
  const agent = await page(fetch);
  const fleet = await page(fetch);
  agent.update(drones, 'B');
  fleet.update(drones);
  assert.equal(agent.selector.hidden, true);
  assert.equal(fleet.selector.hidden, false);
  await agent.button.click();
  agent.update(drones, 'A');
  await fleet.poll();
  for (const tab of [agent, fleet]) {
    assert.equal(tab.button['aria-checked'], 'true');
    assert.match(tab.label.textContent, /B.*01:05/);
  }
  fleet.update([]);
  assert.equal(fleet.button.disabled, false);
  await fleet.button.click();
  await agent.poll();
  assert.deepEqual(writes, [{ action: 'start', device: 'B' }, { action: 'stop', session: 'one' }]);
  assert.equal(agent.button['aria-checked'], 'false');
  assert.match(agent.notice.textContent, /recordings\/one/);
  assert.equal(fleet.button.disabled, true);
});

test('an offline Agent camera never silently falls back to another drone', async () => {
  const agent = await page(async () => ({ ok: true, json: async () => ({ status: 'idle' }) }));
  agent.update(drones, 'A');
  assert.equal(agent.button.disabled, false);
  agent.update([{ ...drones[0], online: false }, drones[1]], 'A');
  assert.equal(agent.button.disabled, true);
});
