'use strict';

const $ = (id) => document.getElementById(id);
const state = {
  configured: [], visionModes: {},
  sessions: [], devices: new Map(), turns: new Map(), active: null, activeRuns: [],
  selected: null, session: null, camera: null, pending: false, connected: false,
  request: null, refreshing: false, commandPending: false, deviceFingerprint: null,
};

const phases = {
  preflight: '预检中', running: '执行中', stopping: '正在中止', landing: '降落中',
  holding: '已悬停', unverified: '状态未确认', cancelled: '已中止', interrupted: '已中断',
  blocked: '任务受阻', clarification: '需要补充信息', completed: '已完成',
  found: '已找到目标', not_found: '未找到目标', inconclusive: '结果待确认',
};
const eventNames = {
  web_preflight_started: '开始预检', web_instruction_resolved: '解析指令',
  web_plan: '生成技能计划', web_preflight_passed: '预检通过', web_blocked: '预检或执行失败',
  mission_started: '任务开始', instruction_planned: '使用已生成的计划',
  instruction_step: '技能结果', takeoff_started: '下发起飞', takeoff_completed: '起飞完成',
  waypoint_submitted: '下发航点', waypoint_arrived: '到达航点', view_selected: '选择视点',
  map_area_planned: '建图范围',
  return_rejoined: '已接入较短返航路线', return_rejoin_blocked: '返航近路受阻，沿原航迹返回',
  frontier_exploration_finished: '连续探索结束',
  survey_settle_timeout: '建图停稳确认超时', survey_settled: '建图停稳已确认',
  frontier_waypoints_blocked: '前沿航点筛选详情',
  observation: '相机观测', target_found: '确认目标', photo_saved: '保存照片',
  photo_distance_checked: '拍照距离核验', target_distance_checked: '目标距离核验',
  photo_range_recheck: '距离区间跨越拍摄限制，原地补测',
  candidate_verification_failed: '候选目标复核未通过',
  fixed_camera_reframing: '固定相机调整构图',
  initial_search_scan_started: '开始原地环视', initial_search_scan_view: '环视方向检测',
  initial_search_scan_completed: '完成360°环视', initial_scan_observation_unresolved: '环视目标待确认',
  visual_detector_selected: '识别流程', open_detection_result: '检测器结果',
  view_corridor_unconfirmed: '航段通道未确认', search_corridor_wait: '等待新雷达扫描',
  search_corridor_replan: '重新选择探索航点', search_corridor_unconfirmed: '仍无法确认可飞通道',
  search_mode_selected: '选择搜索方式', search_mapping_started: '开始同步采集雷达地图',
  search_map_saved: '已保存搜索局部地图', search_map_unavailable: '搜索局部地图未能保存',
  return_time_reserve_reached: '已到预留返航时间', return_battery_reserve_reached: '已到返航电量阈值',
  area_mapped: '关键帧普查完成', object_overview_done: '家具巡视完成',
  candidate_rejected: '排除干扰物', final_closeup_checked: '近距复核', survey_unavailable: '云端普查不可用',
  approach_target_locked: '锁定抵近目标', approach_path_recheck: '复核目标抵近路径',
  approach_target_reacquire: '原地重新确认目标', approach_target_unavailable: '目标抵近暂不可完成',
  mission_blocked: '任务受阻', assignment_superseded: '撤销任务分配',
  mission_finished: '任务收尾', cleanup_failed: '收尾状态未确认',
  web_preflight_cancelled: '预检已中止', web_operator_requested: '控制请求已发送',
  web_link_warning: '心跳延迟', web_link_landing: '失联保护降落',
  web_operator_holding: '已确认悬停', web_operator_grounded: '已确认落地与锁桨',
};
const skillNames = {
  takeoff: '起飞', land: '降落', wait: '悬停等待', move: '移动或转向', find: '寻找目标',
  photograph_object: '拍照', inspect: '查看画面', survey: '巡检', continuous_survey: '连续探索', return_home: '返航',
  status: '读取状态', load_map: '加载地图', start_mapping: '开始建图', save_map: '保存地图',
  map_area: '环视与关键帧普查',
};
const frontierEndReasons = {
  frontiers_exhausted: '可达前沿已耗尽', frontiers_blocked: '仍有受阻前沿',
  survey_settle_timeout: '两次未能确认停稳，结束探索',
  return_battery_reserve_reached: '达到返航电量阈值', battery_below_motion_minimum: '电量低于移动下限',
  battery_unavailable: '电量遥测不可用', localization_unavailable: '定位不可用',
  exploration_map_unavailable: '实时地图不可用', mapping_capture_stopped: '地图采集停止',
  planner_unavailable: '避障规划不可用',
};

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content) node.textContent = content;
  return node;
}

async function api(path, body, timeout = 4000) {
  const options = { cache: 'no-store', signal: AbortSignal.timeout(timeout) };
  if (path.endsWith('/presence')) options.priority = 'high';
  if (body !== undefined) {
    options.method = 'POST';
    options.headers = { 'Content-Type': 'application/json' };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '控制台请求失败');
  return result;
}

function notify(message = '', id = 'notice') {
  $(id).textContent = message;
  $(id).hidden = !message;
}

function deviceSummary(device) {
  if (!state.connected) return '控制台连接中断，设备状态未知';
  if (!device || !device.online) return '设备离线';
  const battery = Number.isFinite(device.battery) ? Math.round(device.battery * 100) + '%' : '未知';
  const location = device.localised ? '定位可用' : '定位未就绪';
  const planner = device.planner_ready ? 'EGO 就绪' : 'EGO 未就绪';
  const flight = device.airborne ? '空中' : device.landed_state === 1
    ? (device.armed ? '地面已解锁' : '地面锁桨') : '落地状态未知';
  const fields = [battery, location, planner, flight];
  if (device.gimbal_warning) fields.unshift(device.gimbal_warning);
  if (device.provider === 'owl') {
    // RCIn freshness is independent of the browser heartbeat and doesn't prove takeover.
    fields.push(device.rc_ok === true ? '收到遥控输入'
      : device.rc_ok === false ? '近 1 秒未收到遥控输入' : '遥控输入未知');
  }
  return fields.join(' · ');
}

function renderSessions() {
  const container = $('sessions');
  const content = state.sessions.map((session) => {
    const button = element('button', 'agent-history-item');
    button.type = 'button';
    button.dataset.session = session.id;
    if (session.id === state.selected) button.setAttribute('aria-current', 'true');
    button.append(element('span', '', session.title), element('span', 'muted', session.devices.join(' · ')));
    return button;
  });
  container.replaceChildren(...content);
  $('history-empty').hidden = content.length > 0;
}

function fleetVision(id) {
  return state.visionModes[id] === 'cloud_vision' ? 'cloud_vision' : 'edge';
}

function updateComposer() {
  const selectedId = state.session ? $('run-device').value : '';
  const targets = selectedId === '*' ? (state.session?.devices || []) : [selectedId];
  const unavailable = !state.connected || !state.session || state.pending;
  $('new-session').disabled = !state.connected || !state.configured.length;
  $('instruction').disabled = unavailable;
  $('run-device').disabled = unavailable;
  const busy = state.activeRuns.find(run => targets.includes(run.device));
  const offline = targets.some(id => !state.devices.get(id)?.online || !state.configured.includes(id));
  $('submit-run').disabled = unavailable || !targets.length || offline || Boolean(busy)
    || !$('instruction').value.trim();
  const cloud = targets.filter(id => fleetVision(id) === 'cloud_vision');
  const help = busy
    ? busy.device + ' · ' + (phases[busy.status] || busy.status)
    : offline ? '请在集群控制台连接设备并启动机上 SDK。'
      : selectedId === '*' ? '各机独立预检并执行同一指令；不会自动分区或避让。'
        : '真机通过预检后自动执行；不同设备可并行运行。';
  $('composer-help').textContent = cloud.length
    ? help + ' ' + cloud.join('、') + ' 使用云端视觉，找物和目标拍照会上传相机图像。'
    : help;
}

function renderOperator() {
  const selector = $('operator-run');
  const previous = selector.value || state.active?.id;
  const signature = JSON.stringify(state.activeRuns.map(run => [run.id, run.device]));
  if (selector.dataset.signature !== signature) {
    selector.replaceChildren(...state.activeRuns.map(run => {
      const option = element('option', '', run.device);
      option.value = run.id;
      return option;
    }));
    if (state.activeRuns.some(run => run.id === previous)) selector.value = previous;
    selector.dataset.signature = signature;
  }
  selector.disabled = state.commandPending || !state.activeRuns.length;
  state.active = state.activeRuns.find(run => run.id === selector.value) || null;
  const active = state.active;
  $('manual-controls').dataset.busy = String(Boolean(active));
  const status = active
    ? active.device + ' · ' + (phases[active.status] || active.status)
      + (active.error ? ' · ' + active.error : '')
    : '暂无执行中的任务';
  if ($('operator-status').textContent !== status) $('operator-status').textContent = status;
  const disabled = !active || state.commandPending;
  $('stop-run').disabled = disabled || !['preflight', 'running', 'unverified'].includes(active.status)
    || active.intent === 'land';
  $('land-run').disabled = disabled || active.status === 'landing'
    || (!active.acquired && active.status !== 'preflight');
}

function renderDevices() {
  const devices = state.session?.devices || [];
  if (!devices.includes(state.camera)) state.camera = devices[0] || null;
  window.updateRecordingDevices?.([...state.devices.values()], state.camera);
  const cards = devices.map((id) => {
    const active = state.activeRuns.find(run => run.device === id);
    const mode = active?.vision_mode || state.visionModes[id];
    const vision = mode === 'edge' && state.visionModes[id] === 'open_vocabulary' ? 'open_vocabulary' : mode;
    return [id, deviceSummary(state.devices.get(id)), vision];
  });
  const fingerprint = JSON.stringify([cards, state.camera, state.activeRuns.map(run => run.device)]);
  if (fingerprint !== state.deviceFingerprint) {
    state.deviceFingerprint = fingerprint;
    const content = cards.map(([id, summary, vision]) => {
      const button = element('button', 'panel agent-device');
      button.type = 'button';
      button.dataset.camera = id;
      button.setAttribute('aria-pressed', String(id === state.camera));
      const title = element('span', 'agent-device-header');
      title.append(element('strong', '', id));
      if (state.activeRuns.some(run => run.device === id)) title.append(element('span', 'pill', '任务设备'));
      button.append(title, element('span', 'muted', summary));
      if (vision === 'cloud_vision') button.append(element('span', 'muted', '云端视觉 · 找物时发送相机图像'));
      if (vision === 'edge') button.append(element('span', 'muted', '本地视觉'));
      if (vision === 'open_vocabulary') button.append(element('span', 'muted', '本地 OWLv2 视觉'));
      return button;
    });
    $('devices').replaceChildren(...content);
    $('devices-empty').hidden = content.length > 0;
  }
  $('camera-panel').hidden = !state.camera;
  $('camera-label').textContent = state.camera || '';
  const image = $('camera');
  if (state.devices.get(state.camera)?.online) {
    if (image.dataset.device !== state.camera) {
      image.hidden = true;
      $('camera-placeholder').hidden = false;
    }
    image.dataset.device = state.camera;
    image.src = '/api/camera/' + encodeURIComponent(state.camera) + '?t=' + Date.now();
  } else {
    image.removeAttribute('src');
    image.hidden = true;
    $('camera-placeholder').hidden = false;
  }
}

function renderSession(session) {
  state.session = session;
  $('session-title').textContent = session.title;
  $('session-devices').textContent = session.devices.join(' · ');
  $('session-devices').hidden = false;
  $('welcome').hidden = session.runs.length > 0;
  $('welcome-message').textContent = '输入自然语言指令，在时间线上查看预检与实际执行。';
  const select = $('run-device');
  if (select.dataset.session !== session.id) {
    const placeholder = new Option('请选择', '');
    select.replaceChildren(placeholder, ...session.devices.map((id) => new Option(id, id)));
    if (session.devices.length > 1) select.append(new Option('全部关联设备（同指令）', '*'));
    if (session.devices.length === 1) select.value = session.devices[0];
    select.dataset.session = session.id;
  }
  const viewport = $('transcript');
  const follow = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 90;
  for (const run of session.runs) {
    let turn = state.turns.get(run.id);
    if (!turn) {
      const article = element('article', 'agent-turn');
      const reply = element('div', 'agent-reply');
      const header = element('div', 'agent-reply-header');
      const status = element('span', 'pill');
      header.append(element('strong', '', 'Agent'), element('span', 'muted', run.device), status);
      if (run.vision_mode) {
        header.append(element('span', 'muted', run.vision_mode === 'cloud_vision' ? '云端视觉' : '本地视觉'));
      }
      const resolved = element('p', 'agent-resolved muted');
      const error = element('p', 'agent-error');
      const details = element('details', 'agent-chain');
      const description = element('summary', '', '查看调用链');
      const events = element('div', 'agent-events');
      details.append(description, events);
      details.open = ['preflight', 'running'].includes(run.status);
      reply.append(header, resolved, error, details);
      article.append(element('p', 'agent-user-message', run.instruction), reply);
      $('messages').append(article);
      turn = { status, resolved, error, events, description, after: 0, pending: false, loadedStatus: null };
      state.turns.set(run.id, turn);
      details.addEventListener('toggle', () => {
        if (details.open && turn.loadedStatus !== run.status) loadEvents(run, turn);
      });
    }
    turn.status.textContent = phases[run.status] || run.status;
    turn.resolved.hidden = !run.resolved || run.resolved === run.instruction;
    turn.resolved.textContent = turn.resolved.hidden ? '' : '已解析为 ' + run.resolved;
    turn.error.hidden = !run.error;
    turn.error.textContent = run.error || '';
    if (state.activeRuns.some(active => active.id === run.id) || turn.loadedStatus !== run.status) loadEvents(run, turn);
  }
  if (follow) viewport.scrollTop = viewport.scrollHeight;
}

function appendEvent(run, turn, event) {
  const details = element('details', 'agent-event');
  const summary = element('summary');
  let name = eventNames[event.event] || event.event;
  if (event.event === 'map_area_planned' && event.data.survey_guide) {
    name = event.data.survey_guide;
  }
  if (event.event === 'initial_scan_battery_warning') {
    const margin = Math.round((event.data.battery_fraction - event.data.return_battery_threshold) * 100);
    name = `环视可能提前结束 · 距返航阈值仅剩 ${margin} 个百分点`;
  }
  if (event.event === 'initial_search_scan_completed' && Number.isFinite(event.data.remaining_actions)) {
    name += ` · 剩余探索动作 ${event.data.remaining_actions} 次`;
  }
  if (event.event === 'search_corridor_replan') {
    if (event.data.shortened) name = '尝试更短的探索航段';
    else if (event.data.retry) name = '重新验证原航点';
    if (Number.isFinite(event.data.distance_m)) name += ` · ${event.data.distance_m} 米`;
  }
  if (event.event === 'search_corridor_unconfirmed' && Number.isInteger(event.data.fresh_scans)) {
    name += ` · 收到 ${event.data.fresh_scans} 次新扫描`;
  }
  if (event.event === 'instruction_step' && event.data.reason === 'search_corridor_unconfirmed') {
    name += ' · 未确认可飞通道';
  }
  if (event.event === 'search_mode_selected') {
    if (event.data.mode === 'saved_map') name = '按已加载地图规划搜索';
    if (event.data.mode === 'live_mapping') name = '边建图边搜索';
  }
  if (event.event === 'search_map_saved' && event.data.path) {
    name += ' · ' + event.data.path.split(/[\\/]/).pop();
  }
  if (event.event === 'instruction_step' && event.data.reason === 'saved_map_no_reachable_view') {
    name += ' · 地图内暂无可达的新视点';
  }
  if (event.event === 'view_selected' && Array.isArray(event.data.saved_map_goal_m)) {
    name += ` · 地图目标点 (${event.data.saved_map_goal_m.slice(0, 2).join(', ')}) 米`;
  }
  if (event.event === 'view_selected' && event.data.rescan_targets?.length) name += ' · 换角度补扫';
  if (event.event === 'view_selected' && Number.isFinite(event.data.lidar_gain)) {
    name += ` · 雷达前沿相邻未知格 ${event.data.frontier_unknown_cells} · 预计收益 ${event.data.lidar_gain.toFixed(2)}`;
  }
  if (event.event === 'view_selected' && event.data.transit) name += ' · 中转';
  if (event.event === 'return_battery_reserve_reached' && Number.isFinite(event.data.backtrack_m)) {
    const { backtrack_m, return_battery_threshold } = event.data;
    name = `预留返航电量 · 回退路线 ${backtrack_m.toFixed(1)} 米 · 返航阈值 ${Math.round(100 * return_battery_threshold)}%`;
  }
  if (event.event === 'survey_settle_timeout' && event.data.retry) name += ' · 等待新扫描后重试';
  if (event.event === 'survey_settled' && Array.isArray(event.data.corrected_xy_mps)) {
    name += ' · 校正后水平速度 ' + Math.hypot(...event.data.corrected_xy_mps).toFixed(3) + ' m/s';
  }
  if (event.event === 'web_link_warning' || event.event === 'web_link_landing') {
    const reasons = {page_gap: '页面心跳间隔过长', sdk_heartbeat: '机上心跳未确认', status_timeout: '状态查询暂时失败',
      heartbeat_timeout: '机上心跳超时', sdk_unavailable: '无法确认 SDK 连接'};
    name += ' · ' + (reasons[event.data.reason] || event.data.reason);
  }
  if (event.data.skill) name += ' · ' + (skillNames[event.data.skill] || event.data.skill);
  if (event.event === 'approach_target_reacquire' && event.data.turn === false) name += ' · 保持朝向';
  if (event.event === 'candidate_verification_failed') {
    const detail = event.data.detail || '';
    if (detail.startsWith('required text unverified:')) name += ' · 文字不匹配';
    else if (event.data.reframe) name += ' · 需要调整构图';
  }
  if (event.event === 'fixed_camera_reframing') {
    const { height_m: height, selected_offset_m: goal } = event.data;
    if (!goal) name += ' · 暂无可用路径';
    else if (Math.abs(goal[2] - height) < 0.01) name += ' · 计划水平后退';
    else name += ' · 计划' + (goal[2] > height ? '升高' : '降低') + Math.abs(goal[2] - height).toFixed(2) + ' 米';
  }
  if (event.event === 'photo_distance_checked' || event.event === 'target_distance_checked') {
    const { estimate, accepted, depth_fallback: fallback } = event.data;
    const source = { stereo: '双目', aligned_depth: '对齐深度', visual_estimate: '多帧视觉', visual_features: '特征点跟踪' };
    if (fallback) name += ' · 双目不可用';
    if (Number.isFinite(estimate?.estimate_m)) {
      name += ` · ${source[estimate.source] || '测距'} ${estimate.estimate_m.toFixed(2)} 米`;
      if (Number.isFinite(estimate.lower_m) && Number.isFinite(estimate.upper_m) && estimate.upper_m > estimate.lower_m) {
        name += `（${estimate.lower_m.toFixed(2)}～${estimate.upper_m.toFixed(2)} 米）`;
      }
      name += accepted ? ' · 通过' : ' · 未通过';
    } else name += ' · 暂无有效距离';
  }
  if (event.event === 'frontier_exploration_finished') {
    const { reason, remaining_unknown_cells: unknown, remaining_frontier_unknown_cells: frontierUnknown,
      coverage_complete: complete } = event.data;
    name = frontierEndReasons[reason] || name;
    if (!complete) name += ' · 覆盖未完成';
    if (Number.isInteger(frontierUnknown)) {
      name += ` · 剩余前沿 ${event.data.remaining_frontier_groups} 组 · 前沿相邻未知格 ${frontierUnknown}`;
      const deferred = event.data.deferred_frontier_unknown_cells;
      if (deferred > 0) name += `（其中 ${deferred} 格已暂停补扫）`;
      const { connected_free_cells: free, disconnected_frontier_unknown_cells: outside,
        rescan_count: rescans } = event.data;
      if (free > 0) name += ` · 连通空闲格 ${free}`;
      if (rescans > 0) name += ` · 换角度补扫 ${rescans} 次`;
      if (outside > 0) name += ` · 不连通区域另有 ${outside} 个前沿相邻未知格`;
    } else if (Number.isInteger(unknown)) name += ` · 剩余未知格 ${unknown}`;
  }
  summary.append(
    element('span', 'agent-event-title', name),
    element('span', 'muted', event.device + ' · ' + new Date(event.timestamp * 1000).toLocaleTimeString()),
  );
  const payload = element('pre', '', JSON.stringify(event.data, null, 2));
  details.append(summary);
  const hashes = new Set([event.data.image, ...(Array.isArray(event.data.evidence)
    ? event.data.evidence.map((item) => item?.image) : [])]);
  for (const hash of hashes) {
    if (!/^[a-f0-9]{64}$/.test(hash || '')) continue;
    const image = element('img', 'agent-evidence');
    image.loading = 'lazy';
    image.alt = '任务取证画面';
    image.src = '/api/agent/runs/' + run.id + '/images/' + hash;
    details.append(image);
  }
  details.append(payload);
  turn.events.append(details);
  turn.after = event.seq;
}

async function loadEvents(run, turn) {
  if (turn.pending) return;
  turn.pending = true;
  try {
    const result = await api('/api/agent/runs/' + run.id + '/events?after=' + turn.after);
    if (state.turns.get(run.id) !== turn) return;
    for (const event of result.events) appendEvent(run, turn, event);
    turn.description.textContent = '查看调用链' + (turn.after ? ' · ' + turn.after + ' 条' : '');
    if (result.events.length < 100) turn.loadedStatus = run.status;
  } catch (error) {
    turn.description.textContent = '调用链暂不可用 · ' + error.message;
  } finally {
    turn.pending = false;
  }
}

async function refresh() {
  if (state.refreshing) return;
  state.refreshing = true;
  try {
    const [root, fleet] = await Promise.all([
      api('/api/agent'), api('/api/fleet').catch(() => null),
    ]);
    const changed = JSON.stringify(root.sessions) !== JSON.stringify(state.sessions);
    state.sessions = root.sessions;
    state.configured = root.devices;
    state.visionModes = root.vision_modes || {};
    state.activeRuns = root.active_runs || (root.active ? [root.active] : []);
    // A failed telemetry refresh must not suppress a connected page's heartbeats.
    state.devices = new Map((fleet?.devices || []).map((device) => [device.id, device]));
    state.connected = true;
    if (!fleet) notify('设备遥测暂不可用，请检查连接');
    if (!state.selected && state.sessions.length) selectSession(root.active?.session_id || state.sessions[0].id);
    else if (changed) renderSessions();
    if (state.selected) {
      const sessionId = state.selected;
      const session = await api('/api/agent/sessions/' + sessionId).catch(error => {
        notify(error.message);
        return null;
      });
      if (session && sessionId === state.selected) renderSession(session);
    } else if (!state.configured.length) {
      $('welcome-message').textContent = '启动集群控制台时使用 --agent-profile 配置 OWL 任务。';
    }
  } catch (error) {
    state.connected = false;
    notify(error.message);
  } finally {
    $('connection-dot').classList.toggle('online', state.connected);
    $('connection-state').textContent = state.connected ? '控制台在线' : '连接中断';
    renderDevices();
    renderOperator();
    updateComposer();
    state.refreshing = false;
  }
}

function selectSession(id) {
  if (state.selected === id) return;
  state.selected = id;
  state.session = null;
  state.turns = new Map();
  state.request = null;
  $('messages').replaceChildren();
  $('welcome').hidden = false;
  $('session-title').textContent = state.sessions.find((session) => session.id === id)?.title || '新会话';
  $('session-devices').hidden = true;
  $('instruction').value = '';
  notify();
  renderSessions();
  updateComposer();
  refresh();
}

$('sessions').addEventListener('click', (event) => {
  const button = event.target.closest('[data-session]');
  if (button) selectSession(button.dataset.session);
});
$('devices').addEventListener('click', (event) => {
  const button = event.target.closest('[data-camera]');
  if (button) {
    state.camera = button.dataset.camera;
    renderDevices();
  }
});
$('camera').addEventListener('load', () => {
  $('camera').hidden = false;
  $('camera-placeholder').hidden = true;
});
$('camera').addEventListener('error', () => {
  $('camera').hidden = true;
  $('camera-placeholder').hidden = false;
});
$('new-session').addEventListener('click', () => {
  const choices = state.configured.map((id) => {
    const label = element('label');
    const input = element('input');
    input.type = 'checkbox';
    input.value = id;
    input.checked = state.configured.length === 1;
    label.append(input, document.createTextNode(id));
    return label;
  });
  const legend = $('new-devices').querySelector('legend');
  $('new-devices').replaceChildren(legend, ...choices);
  notify('', 'new-error');
  $('new-dialog').showModal();
});
$('cancel-new').addEventListener('click', () => $('new-dialog').close());
$('new-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = $('create-session');
  button.disabled = true;
  try {
    const devices = Array.from($('new-devices').querySelectorAll('input:checked'), (input) => input.value);
    const session = await api('/api/agent/sessions', { devices });
    state.sessions.unshift(session);
    $('new-dialog').close();
    selectSession(session.id);
  } catch (error) {
    notify(error.message, 'new-error');
  } finally {
    button.disabled = false;
  }
});

$('instruction').addEventListener('input', updateComposer);
$('run-device').addEventListener('change', () => {
  if ($('run-device').value && $('run-device').value !== '*') state.camera = $('run-device').value;
  renderDevices();
  updateComposer();
});
$('instruction').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.isComposing && (event.ctrlKey || event.metaKey)
      && !$('submit-run').disabled) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
});
$('composer').addEventListener('submit', async (event) => {
  event.preventDefault();
  if ($('submit-run').disabled) return;
  const sessionId = state.selected;
  const instruction = $('instruction').value.trim();
  const device = $('run-device').value;
  const vision_mode = device === '*'
    ? Object.fromEntries(state.session.devices.map(id => [id, fleetVision(id)]))
    : fleetVision(device);
  if (state.request?.instruction !== instruction || state.request?.device !== device
      || JSON.stringify(state.request?.vision_mode) !== JSON.stringify(vision_mode)) {
    state.request = { instruction, device, vision_mode, request_id: crypto.randomUUID() };
  }
  state.pending = true;
  updateComposer();
  notify();
  try {
    const runs = device === '*'
      ? (await api('/api/agent/sessions/' + sessionId + '/batch', {
          request_id: state.request.request_id,
          vision_mode,
          instructions: Object.fromEntries(state.session.devices.map(id => [id, instruction])),
        })).runs
      : [await api('/api/agent/sessions/' + sessionId + '/runs', state.request)];
    const ids = new Set(runs.map(run => run.id));
    state.activeRuns = [...state.activeRuns.filter(run => !ids.has(run.id)), ...runs];
    state.active = runs[0];
    if (state.selected === sessionId) {
      $('instruction').value = '';
      state.request = null;
    }
  } catch (error) {
    notify(error.message);
  } finally {
    state.pending = false;
    updateComposer();
    renderOperator();
    refresh();
  }
});

async function operator(action) {
  if (!state.active || state.commandPending) return;
  state.commandPending = true;
  renderOperator();
  try {
    const active = state.active;
    state.active = { ...active, ...await api('/api/agent/runs/' + active.id + '/' + action, {}) };
    state.activeRuns = state.activeRuns.map(run => run.id === state.active.id ? state.active : run);
    notify();
  } catch (error) {
    notify(error.message);
  } finally {
    state.commandPending = false;
    renderOperator();
    refresh();
  }
}
$('operator-run').addEventListener('change', renderOperator);
$('stop-run').addEventListener('click', () => operator('stop'));
$('land-run').addEventListener('click', () => operator('land'));

const pendingPulses = new Set();
const delayedUntil = new Map();
let pageOpen = true;

async function pulse(run) {
  if (pendingPulses.has(run.id)) return;
  pendingPulses.add(run.id);
  try {
    // Only this page can issue the next beat. A frozen/closed page, changed
    // run, failed reply or legacy server cannot renew the watch in a loop.
    while (pageOpen && state.connected && state.activeRuns.some(item => item.id === run.id)) {
      const reply = await api('/api/agent/runs/' + run.id + '/presence',
        { paced: true, visibility: document.visibilityState }, 650);
      if (!reply?.ok || reply.delayed) delayedUntil.set(run.id, Date.now() + 3000);
      if (!reply?.ok || reply.paced !== true) break;
    }
  } catch {
    delayedUntil.set(run.id, Date.now() + 3000);
  } finally {
    pendingPulses.delete(run.id);
  }
}

function checkPresence() {
  if (!pageOpen) return;
  const warnings = [];
  for (const run of state.activeRuns) {
    if (state.connected) pulse(run);
    if (run.status === 'running' && (!state.connected || delayedUntil.get(run.id) > Date.now())) {
      warnings.push(run.device);
    }
  }
  for (const [id, until] of delayedUntil) if (until <= Date.now()) delayedUntil.delete(id);
  const message = warnings.length
    ? warnings.join('、') + ' 心跳延迟，请检查连接。机上连续 2 秒未收到有效心跳将自动降落。' : '';
  if ($('link-notice').textContent !== message) notify(message, 'link-notice');
}
function presence() {
  // Bootstrap new runs and recover from failed requests independently per device.
  setTimeout(presence, 250);
  checkPresence();
}
window.addEventListener('pagehide', () => { pageOpen = false; });
window.addEventListener('pageshow', () => { pageOpen = true; checkPresence(); });
document.addEventListener('visibilitychange', checkPresence);
presence();

async function poll() {
  await refresh();
  setTimeout(poll, 1100);
}
poll();
