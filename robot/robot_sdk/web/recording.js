'use strict';

(() => {
  const toggle = document.getElementById('record-toggle');
  const label = document.getElementById('record-label');
  const selector = document.getElementById('record-device');
  const notice = document.getElementById('record-notice');
  const idleLabel = label.textContent;
  const page = crypto.randomUUID();
  let state = null;
  let choices = [];
  let pending = false;
  let polling = false;
  let revision = 0;
  let disconnected = false;
  let timer;

  function show(message, error = false) {
    clearTimeout(timer);
    notice.classList.toggle('error', error);
    notice.textContent = message;
    notice.hidden = !message;
    timer = setTimeout(() => { notice.hidden = true; }, 8000);
  }

  function render() {
    const active = state && state.status !== 'idle';
    const device = active ? state.device : selector.value;
    const saving = state?.status === 'saving';
    selector.hidden = active || choices.length < 2;
    selector.disabled = pending;
    toggle.disabled = !state || pending || saving || (disconnected && !active) || (!active && !device);
    toggle.setAttribute('aria-checked', String(Boolean(active)));
    toggle.title = active ? '停止并保存第一视角和屏幕视频'
      : device ? '录制 ' + device + ' 第一视角和当前显示器的完整屏幕'
        : '请先连接无人机并启动机上 SDK，在 Agent 页选择在线相机';
    if (disconnected) {
      label.textContent = '录制状态未知';
    } else if (active) {
      const seconds = state.seconds;
      const elapsed = [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, '0')).join(':');
      const action = saving ? '保存中' : state.status === 'starting' ? '准备中' : '录制中 ' + elapsed;
      label.textContent = device + ' · ' + action;
    } else {
      label.textContent = (device && choices.length === 1 ? device + ' · ' : '') + idleLabel;
    }
  }

  // The Agent camera is authoritative. Without one, offer the fleet's online drones.
  window.updateRecordingDevices = (devices, camera) => {
    const ids = devices.filter(d => (!camera || d.id === camera) && d.kind === 'drone'
      && d.online && d.sdk && d.capabilities?.includes('camera')).map(d => d.id);
    if (ids.join() === choices.join()) return;
    const selected = selector.value;
    choices = ids;
    selector.replaceChildren(...ids.map(id => new Option(id, id)));
    if (ids.includes(selected)) selector.value = selected;
    render();
  };

  function update(next) {
    if (disconnected) notice.hidden = true;
    if (next.status === 'idle' && state && (state.status !== 'idle' || next.session !== state.session)) {
      const saved = next.path ? '视频已保存至 ' + next.path : '';
      show([next.error, saved].filter(Boolean).join(' · '), Boolean(next.error));
    }
    state = next;
    disconnected = false;
    render();
  }

  async function request(body) {
    const options = { headers: { 'X-Console-Page': page }, signal: AbortSignal.timeout(4000) };
    if (body) {
      options.method = 'POST';
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    const response = await fetch('/api/recording', options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '控制台请求失败');
    return result;
  }

  async function poll() {
    if (polling || pending) return;
    polling = true;
    const current = revision;
    try {
      const next = await request();
      if (current === revision) update(next);
    } catch {
      if (current === revision && !disconnected) {
        show('无法获取录制状态，正在重新连接', true);
        disconnected = true;
        render();
      }
    } finally {
      polling = false;
    }
  }

  toggle.addEventListener('click', async () => {
    if (toggle.disabled) return;
    const action = state.status === 'idle'
      ? { action: 'start', device: selector.value }
      : { action: 'stop', session: state.session };
    revision++;
    pending = true;
    notice.hidden = true;
    render();
    try {
      update(await request(action));
    } catch (error) {
      show('录制操作失败 · ' + error.message, true);
    } finally {
      pending = false;
      render();
      poll();
    }
  });
  selector.addEventListener('change', render);
  window.addEventListener('pagehide', () => {
    if (!pending && state?.status === 'idle') return;
    fetch('/api/recording', {
      method: 'POST', keepalive: true,
      headers: { 'Content-Type': 'application/json', 'X-Console-Page': page },
      body: JSON.stringify({ action: 'leave' }),
    }).catch(() => {});
  });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
  setInterval(poll, 1000);
  poll();
})();
