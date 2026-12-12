'use strict';

const $ = (id) => document.getElementById(id);
const training = $('training-form');
const testing = $('test-form');
const adaptiveForm = $('adaptive-form');
const resumeForm = $('resume-form');
const resumeDialog = $('resume-dialog');
const chartForm = $('chart-window-form');
const field = (form, name) => form.elements.namedItem(name);
const trainingGpus = createGpuPicker(training, 'training');
const resumeGpus = createGpuPicker(resumeForm, 'resume');
const formatter = new Intl.NumberFormat('zh-TW');
const state = {session: null, selected: null, detail: null, starting: false, testing: false, view: 'training',
  follow: true, chart: 'history', chartKey: null, transfer: null, archivedShown: false};
const sourceMenus = new Map();
const chartOptions = {recentSteps: 2000, startStep: 1, endStep: null};
const study = {selected: '', window: 0, detail: null, pending: false, requestId: 0, signature: '', decisionsSignature: ''};
const legacyAdaptiveDecisions = new Map();
const legacyAdaptiveSummaries = new Map();
const liveRun = (session) => session.active_run || session.runs.find((run) => run.status === 'running')?.id || null;
const cards = {training: new Map(), adaptive: new Map()};
const legacyStudioBusy = () => !state.session?.capabilities?.includes('parallel_studio_jobs')
  && !!(state.session?.active_run || state.session?.active_adaptive);
const statuses = {running: '訓練中', pausing: '正在暫停', paused: '已暫停', cancelling: '正在取消',
  cancelled: '已取消', stopping: '正在停止', stopped: '已停止並保存', halted: '已停止（未保存）',
  save_stopped: '已停止並保存 Checkpoint', completed: '已完成', failed: '失敗',
  disconnected: '程序未連線', saved: '已儲存'};
const activeRunStatuses = new Set(['running', 'pausing', 'cancelling', 'stopping']);
const adaptiveSourceUpgrade = '從 Checkpoint 或匯出模型開始研究需要新版 Studio。請在目前工作完成或暫停保存後重新啟動。';
const adaptiveStatuses = {...statuses, running: '研究中', stopping: '本輪後停止', finalizing: '正在評測最終測試集'};
const liveStudyStatuses = ['running', 'pausing', 'stopping', 'finalizing'];
const adaptiveClockFormat = new Intl.DateTimeFormat('zh-TW', {timeZone: 'Asia/Taipei', hourCycle: 'h23',
  year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit'});
const adaptiveDatasetDefaults = {target_validation_dataset: '內建開發集', final_test_dataset: '內建保留集'};
const adaptiveNoteLabels = {target_validation_note: '目標驗證集附註', final_test_note: '最終測試集附註'};
const runPhaseLabels = {
  initialize: '初始化模型與資料', placement: '配置運算記憶體', memory_recovery: '轉移到 RAM 並接續訓練',
  validation: '例行驗證', validation_publish: '寫入驗證紀錄',
  checkpoint_write: '寫入 Checkpoint', checkpoint_verify: '驗證 Checkpoint',
  evaluate: '執行最終評測', latency: '量測推論延遲', prepare_export: '準備匯出模型', quantize: '量化模型權重',
  weights: '寫入模型權重', package: '封裝模型', publish: '寫入保存紀錄',
};
const tasks = {forward: '正向乘法', reverse: '反向分解', complete_a: '補全 A', complete_b: '補全 B', validate: '關係驗證'};
const splitNames = {train: '訓練集', validation: '驗證集', test: '測試集',
  test_a: '測試集 A', test_c: '測試集 C', test_d: '測試集 D'};
const operands = {forward: ['a', 'b'], reverse: ['c'], complete_a: ['b', 'c'], complete_b: ['a', 'c'], validate: ['a', 'b', 'c']};
const architectures = {looped: 'Looped Transformer', standard: 'Standard Transformer', mlp: 'MLP Mixer'};
const architectureNotes = {
  looped: '每輪重用同一組 Transformer 區塊。區塊數乘以循環輪數是每次前向的執行深度。',
  standard: '每個 Transformer 區塊有獨立權重，依序執行一次。',
  mlp: '每個 Mixer 區塊有獨立權重，使用 token 混合與通道混合。',
};
const modelFields = ['hidden', 'heads', 'blocks', 'loops'];
let refreshId = 0;
let testId = 0;
let checkpointRequestId = 0;
let comparisonRequestId = 0;
let comparison;
let chartLayout;
let chartReloadTimer;
let currentSnapshot;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

const cardLabels = {
  training: {title: '訓練', panels: [['monitor-title', '訓練監控'], ['shape-title', '模型形狀'], ['evaluation-title', '評測結果']]},
  adaptive: {title: '研究監控', panels: [['adaptive-monitor-title', '研究進度']]},
};

function makeJobCard(kind, id) {
  const element = node('details', null, 'panel job-card');
  element.dataset.jobId = id;
  element.open = true;
  const summary = node('summary');
  const title = node('strong');
  const name = node('span', null, 'job-name');
  const status = node('span', null, 'status');
  summary.append(title, name, status);
  const body = node('div', null, 'job-body');
  const preview = node('div', null, 'job-preview');
  const sections = cardLabels[kind].panels.map(([, label]) => {
    const panel = node('details', null, 'panel');
    panel.open = true;
    const heading = node('summary', label);
    const content = node('div');
    panel.append(heading, content);
    preview.append(panel);
    return {panel, heading, content};
  });
  const actions = node('div', null, 'job-actions');
  const buttons = new Map();
  const labels = kind === 'training'
    ? {view: '完整監控', pause: '暫停', continue: '繼續本輪', save: '保存模型', halt: '單純停止', save_stop: '停止＋存檔',
       stop: '停止＋評測＋存檔', resume: '續訓', cancel: '取消', test: '測試模型'}
    : {view: '完整監控', pause: '本輪後暫停', finish: '本輪後停止並匯出', resume: '續跑'};
  for (const [action, label] of Object.entries(labels)) {
    const button = node('button', label, 'subtle');
    button.type = 'button';
    button.dataset.jobAction = action;
    button.addEventListener('click', () => void runCardAction(kind, id, action));
    buttons.set(action, button);
    actions.append(button);
  }
  const error = node('p', null, 'notice error');
  error.setAttribute('role', 'alert');
  error.hidden = true;
  preview.append(actions, error);
  body.append(preview);
  element.append(summary, body);
  return {element, title, name, status, body, preview, sections, buttons, error, id};
}

function mountJobCards(kind, summaries, selected, detail) {
  const cardMap = cards[kind];
  const list = $(kind + '-jobs');
  const full = $(kind + '-detail');
  const home = $(kind + '-detail-home');
  const previous = full.closest('.job-card')?.dataset.jobId;
  const byId = new Map(summaries.map((row) => [row.id, row]));
  if (detail && !byId.has(detail.id)) byId.set(detail.id, detail);
  const active = kind === 'training'
    ? (state.session?.active_runs ?? [state.session?.active_run])
    : (state.session?.active_adaptives ?? [state.session?.active_adaptive]);
  const visible = new Set([...cardMap.keys(), ...active, selected]);
  for (const {id, status} of summaries) {
    if (kind === 'training' ? activeRunStatuses.has(status) : liveStudyStatuses.includes(status)) visible.add(id);
  }
  const serialOf = (id) => byId.get(id).serial ?? Number.MAX_SAFE_INTEGER;
  const ordered = [...visible].filter((id) => byId.has(id))
    .sort((a, b) => serialOf(a) - serialOf(b));
  ordered.forEach((id, index) => {
    if (!cardMap.has(id)) cardMap.set(id, makeJobCard(kind, id));
    const element = cardMap.get(id).element;
    if (list.children[index] !== element) list.insertBefore(element, list.children[index] || null);
  });
  if (previous !== selected) {
    const old = cardMap.get(previous);
    cardLabels[kind].panels.forEach(([titleId], index) => {
      const toggle = document.querySelector(`[data-panel-toggle="${titleId}"]`);
      if (old) old.sections[index].panel.open = toggle.getAttribute('aria-expanded') === 'true';
    });
  }
  const current = cardMap.get(selected);
  const target = current?.body || home;
  if (full.parentElement !== target) {
    target.append(full);
    cardLabels[kind].panels.forEach(([titleId], index) => {
      const toggle = document.querySelector(`[data-panel-toggle="${titleId}"]`);
      setPanelExpanded(toggle, current?.sections[index].panel.open ?? true);
    });
  }
  home.hidden = !!current;
  for (const [id, card] of cardMap) {
    if (byId.has(id)) continue;
    card.chartObserver?.disconnect();
    card.element.remove();
    cardMap.delete(id);
  }
  for (const id of ordered) {
    const card = cardMap.get(id);
    const summary = byId.get(id);
    card.summary = summary;
    if (detail?.id === id) card.detail = detail;
    const serial = summary.serial ?? card.detail?.serial;
    const suffix = serial ? `-${serial}` : '';
    card.title.textContent = cardLabels[kind].title + suffix;
    card.name.textContent = summary.name || id;
    if (kind === 'training') card.sections[0].heading.textContent = '訓練監控' + suffix;
    const selectedCard = id === selected;
    card.preview.hidden = selectedCard;
    if (selectedCard) {
      const titleId = cardLabels[kind].panels[0][0];
      $(titleId).textContent = (kind === 'training' ? '訓練監控' : '研究監控') + suffix;
      const toggle = document.querySelector(`[data-panel-toggle="${titleId}"]`);
      toggle.setAttribute('aria-label', toggle.textContent + $(titleId).textContent);
    }
    renderJobCard(kind, card);
  }
  if (!current) $(cardLabels[kind].panels[0][0]).textContent = kind === 'training' ? '訓練監控' : '研究監控';
}

function renderJobCard(kind, card) {
  const {summary, detail} = card;
  const status = detail?.status === 'finalizing' && ['running', 'stopping'].includes(summary.status)
    ? detail.status : summary.status;
  const adaptive = kind === 'adaptive';
  const current = {...detail, ...summary, status, activity: detail?.activity ?? summary.activity};
  badge(card.status, adaptive ? adaptiveStatuses[status] || status : runStatusLabel(current), status);
  if (card.preview.hidden) return;
  const running = status === 'running' && detail?.status !== 'finalizing';
  const controls = adaptive ? {
    pause: running,
    finish: running && state.session?.capabilities?.includes('adaptive_training_parameters') &&
      !['comparison', 'shape-comparison'].includes(current.settings?.mode),
    resume: ['paused', 'failed', 'disconnected'].includes(status) && !legacyStudioBusy() && !detail?.checkpoint_missing,
  } : state.session?.capabilities?.includes('training_control') ? trainingActions(current) : {};
  for (const [action, button] of card.buttons) {
    button.hidden = action !== 'view' && !controls[action];
    if (!adaptive && action !== 'view') {
      button.textContent = (current.launched_by === 'cli-course' && courseActionLabels[action]) || actionLabels[action];
    }
    button.disabled = action !== 'view' && (!!card.pending || (action === 'save' && !!current.save_pending));
  }
  const signature = JSON.stringify([status, detail]);
  if (signature === card.signature) return;
  card.signature = signature;
  if (!detail) {
    card.sections[0].content.replaceChildren(node('p', '載入中…'));
    return;
  }
  const monitor = card.sections[0].content;
  const progress = adaptive ? adaptiveSaveProgress(detail) : trainingSaveProgress(detail);
  if (adaptive) {
    const total = detail.settings?.rounds;
    const branches = detail.live_round?.branches || [];
    const rows = branches.map((branch) => {
      const phase = adaptiveBranchPhases[branch.status] || branch.status;
      const count = phasePercent(branch.completed, branch.total);
      return node('p', [branchNames[branch.branch] || branch.branch, `${branchStepCount(branch)} 步`,
        count == null ? phase : `${phase} ${count}%`, branch.device].filter(Boolean).join(' · '));
    });
    const validation = detail.best_dev?.length ? `驗證完全正確率 ${exactSummary(detail.best_dev)}` : '';
    monitor.replaceChildren(node('p', `已完成 ${number(detail.rounds)} / ${total == null ? '不限' : number(total)} 輪`),
      node('p', `累計更新 ${number(detail.optimizer_steps)} 步`), ...rows,
      ...(validation ? [node('p', validation)] : []));
  } else {
    const last = detail.latest_loss || detail.loss?.at(-1);
    const total = detail.training?.steps;
    monitor.replaceChildren(node('p', `步數 ${number(detail.step)}${total ? ` / ${number(total)}` : ''} · 分類 Loss ${decimal(last?.classification_loss)} · 數值 Loss ${decimal(chartLoss(last, 'numeric_loss'))}`));
    const points = detail.loss || [];
    if (points.length) {
      const canvas = card.chart ||= node('canvas', null, 'job-chart');
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', '近期分類與數值 Loss 曲線');
      monitor.append(canvas);
      const series = {points, start: points[0].step, end: points.at(-1).step};
      card.chartData = series;
      if (!card.chartObserver) {
        card.chartObserver = new ResizeObserver(() => drawLossPlot(canvas, card.chartData));
        card.chartObserver.observe(canvas);
      }
      drawLossPlot(canvas, series);
    }
    const shape = detail.shape;
    const config = modelSpec(detail.training);
    const shapeContent = card.sections[1].content;
    const shapeSignature = JSON.stringify([config, shape?.tag, shape?.device, shape?.precision, shape?.total_params]);
    if (shapeContent.dataset.signature !== shapeSignature) {
      shapeContent.dataset.signature = shapeSignature;
      shapeContent.replaceChildren(node('p', shape
        ? `${config || shape.tag} · ${number(shape.total_params)} 個參數` : config || '等待模型形狀'));
      if (shape?.segments?.length) {
        const diagram = node('div', null, 'shape-diagram job-shape');
        diagram.innerHTML = shapeDiagram(shape, `job-${card.id}`);
        shapeContent.append(diagram);
      }
    }
    renderCardEvaluation(card.sections[2].content, detail);
  }
  if (progress) {
    const {percent: value, title, message} = progress;
    const bar = node('progress');
    bar.max = 100;
    if (value != null) bar.value = value;
    bar.setAttribute('aria-label', title);
    monitor.append(node('p', `${title}${value == null ? '' : ` ${number(value)}%`} · ${message}`), bar);
  }
  if (detail.error) monitor.append(node('p', detail.error, 'notice error'));
}

function renderCardEvaluation(content, detail) {
  const results = detail.benchmark?.test || detail.validation_history?.at(-1);
  const trace = detail.final_evaluation;
  const rows = [];
  if (results) {
    rows.push(node('p', detail.benchmark?.test ? '測試集' : `驗證集 · 第 ${number(results.step)} 步`));
    for (const [task, score] of Object.entries(results.tasks || {})) {
      rows.push(node('p', `${tasks[task] || task} · 分類 ${percent(score.classification_accuracy)} · 完全正確 ${percent(score.exact_match)}`));
    }
  }
  if (trace) {
    const score = trace.splits[trace.split];
    if (score) rows.push(node('p', `最終評測 · ${splitNames[trace.split] || trace.split} ${number(score.completed)} / ${number(score.total)} · 完全正確 ${percent(score.numeric_examples ? score.exact_matches / score.numeric_examples : null)}`));
    const question = trace.current;
    if (question && detail.activity?.stage === 'evaluate') rows.push(node('p',
      `正在作答第 ${number(question.index)} 題 · ${tasks[question.task]} · ${evaluationValues(question.input, true)}`));
    const answer = trace.recent?.at(-1);
    if (answer) rows.push(node('p', `第 ${number(answer.index)} 題 · 模型答案 ${evaluationValues(answer.prediction)} · 正確答案 ${evaluationValues(answer.target)}`));
  }
  content.replaceChildren(...(rows.length ? rows : [node('p', '等待評測結果')]));
}

async function refreshJobCards(kind, selected, stillCurrent) {
  const adaptive = kind === 'adaptive';
  const prefix = adaptive ? '/adaptive/' : '/runs/';
  const query = adaptive ? '' : '?window=recent';
  await Promise.allSettled([...cards[kind].values()].map(async (card) => {
    const {id, summary, detail} = card;
    if (id === selected || card.pending) return;
    const active = adaptive ? liveStudyStatuses.includes(summary.status) : activeRunStatuses.has(summary.status);
    if (detail && detail.status === summary.status && !active) return;
    const updated = await request(prefix + encodeURIComponent(id) + query);
    if (!stillCurrent() || cards[kind].get(id) !== card || card.pending) return;
    card.detail = updated;
    renderJobCard(kind, card);
  }));
}

async function runCardAction(kind, id, action) {
  const card = cards[kind].get(id);
  if (action === 'view') {
    card.element.open = true;
    if (kind === 'training') {
      state.selected = id;
      state.follow = false;
      state.detail = card.detail || null;
      renderMonitor();
    } else {
      study.selected = id;
      study.window = 0;
      renderAdaptive(card.detail || null);
    }
    const heading = $(cardLabels[kind].panels[0][0]);
    heading.tabIndex = -1;
    heading.focus();
    if (kind === 'training') await refresh();
    else await refreshAdaptive();
    return;
  }
  if (kind === 'training' && action === 'resume' && state.session.capabilities.includes('checkpoint_resume')) {
    openResume(id);
    return;
  }
  if (kind === 'training' && action === 'test') {
    openRunTest(id);
    return;
  }
  if (card.pending) return;
  card.pending = true;
  card.error.hidden = true;
  renderJobCard(kind, card);
  try {
    const prefix = kind === 'training' ? '/runs/' : '/adaptive/';
    const response = await request(`${prefix}${encodeURIComponent(id)}/${action}`, {});
    if (kind === 'adaptive') card.detail = response;
    card.summary = {...card.summary, ...response};
  } catch (error) {
    card.error.textContent = error.message;
    card.error.hidden = false;
  } finally {
    card.pending = false;
    renderJobCard(kind, card);
    if (kind === 'training') await refresh();
    else await refreshAdaptive();
  }
}

function number(value) { return typeof value === 'number' ? formatter.format(value) : '—'; }

function runStatusLabel(run) {
  const status = run?.status;
  if (run?.launched_by === 'cli-course') {
    if (status === 'stopped' && !run.weights_persisted) return '已停止（未保存）';
    if (status === 'pausing') return '已要求暫停';
  }
  if (activeRunStatuses.has(status)) {
    const stage = run.activity?.stage ?? run.save_progress?.stage;
    if (runPhaseLabels[stage]) return `正在${runPhaseLabels[stage]}`;
    if (stage === 'complete') return '模型已保存';
    if (stage === 'waiting') return '等待程序回報階段';
    if (stage === 'training' && status !== 'running') return '等待目前步驟完成';
    if (status === 'stopping' && run.launched_by !== 'cli-course') return '收尾中 · 階段未回報';
    if (!stage && status === 'running' && run.step > 0 && run.step === run.training?.steps) return '步數已達標，等待匯出';
    if (!stage && status === 'running' && run.launched_by !== 'cli-course') return '執行中 · 階段未回報';
  }
  return statuses[status] || '待命';
}

function evaluationSamples(activity) {
  if (!activity?.split || activity.total == null) return '';
  const split = splitNames[activity.split] || activity.split;
  return `${split}已推論 ${number(activity.completed)} / ${number(activity.total)} 筆`;
}

function phasePercent(completed, total) {
  return Number.isFinite(completed) && total > 0 ? Math.floor(100 * Math.min(completed / total, 1)) : null;
}

function compactCount(value, separator = '') {
  if (typeof value !== 'number') return '';
  if (value < 1000) return number(value);
  if (value >= 1e12) return `${(value / 1e12).toFixed(2)}${separator}T`;
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)}${separator}B`;
  return value >= 1e6 ? `${(value / 1e6).toFixed(2)}${separator}M` : `${Math.round(value / 1e3)}${separator}K`;
}
function fmtBytes(bytes) {
  if (bytes < 1e6) return `${Math.round(bytes / 1e3)} KB`;
  if (bytes < 1e9) return `${Math.round(bytes / 1e6)} MB`;
  if (bytes < 1e12) return bytes >= 1e11 ? `${(bytes / 1e9).toFixed(0)} GB` : `${(bytes / 1e9).toFixed(2)} GB`;
  return `${(bytes / 1e12).toFixed(2)} TB`;
}
function fp32WeightSize(parameters) { return fmtBytes(parameters * 4); }
function trainingFootprint(parameters) { return fmtBytes(parameters * 16); }
function esc(text) {
  return String(text ?? '').replace(/[&<>"]/g, (char) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[char]));
}
function decimal(value) { return typeof value === 'number' ? value.toFixed(4) : '—'; }
function percent(value) { return typeof value === 'number' ? `${(100 * value).toFixed(1)}%` : '—'; }
function deviceLabel({id, label, task_manager_index}) {
  if (id === 'cpu') return label;
  const windows = Number.isInteger(task_manager_index) ? `工作管理員 GPU ${task_manager_index} · ` : '';
  return `${windows}${id.toUpperCase()} · ${label}`;
}

function deviceOption(card) { return new Option(deviceLabel(card), card.id); }

function cudaDevices(devices) { return devices.filter(({id}) => id.startsWith('cuda:')); }

function vramUsage({vram_used_mib, vram_total_mib} = {}) {
  return typeof vram_total_mib === 'number'
    ? `${number(vram_used_mib)} / ${number(vram_total_mib)} MiB` : '暫無遙測';
}

function deviceCheckbox(card, checked) {
  const {id} = card;
  const input = node('input');
  input.type = 'checkbox';
  input.value = id;
  input.checked = checked;
  const choice = node('label', null, 'checkbox');
  const description = node('span', id === 'cpu' ? 'CPU（系統 RAM）' : deviceLabel(card));
  if (id.startsWith('cuda:')) {
    const usage = node('span', `VRAM ${vramUsage(card)}`, 'device-vram');
    usage.dataset.cudaDevice = id;
    description.append(usage);
  }
  choice.append(input, description);
  return choice;
}

function updateVramUsage(devices) {
  const byId = new Map(devices.map((card) => [card.id, card]));
  for (const usage of document.querySelectorAll('[data-cuda-device]')) {
    const value = `VRAM ${vramUsage(byId.get(usage.dataset.cudaDevice))}`;
    if (usage.textContent !== value) usage.textContent = value;
  }
}

function createGpuPicker(form, prefix) {
  const group = $(`${prefix}-multi-gpu`);
  const options = $(`${prefix}-gpu-options`);
  const order = $(`${prefix}-gpu-order`);
  const single = field(form, 'device');
  const partition = field(form, 'blocks_per_device');
  const offload = field(form, 'offload_activations');
  const blocks = field(form, 'blocks');
  let devices = [];
  let savedBlocks = null;
  let partitionReset = false;
  let inventory = '';
  let savedOffload = null;

  function choices(available) {
    const cuda = cudaDevices(available);
    return cuda.length && state.session?.capabilities?.includes('hybrid_training') ? available : cuda;
  }

  function renderChoices(cards) {
    inventory = JSON.stringify(cards.map(deviceLabel));
    const focused = options.contains(document.activeElement) ? document.activeElement.value : null;
    group.hidden = !cards.length;
    $(`${prefix}-gpu-label`).textContent = cards.some(({id}) => id === 'cpu') ? 'CPU 與 CUDA 裝置'
      : cards.length === 1 ? 'CUDA 裝置' : '多卡裝置';
    options.replaceChildren(...cards.map((card) => deviceCheckbox(card, devices.includes(card.id))));
    if (focused) [...options.querySelectorAll('input')].find((input) => input.value === focused)?.focus();
  }

  function update() {
    const multi = devices.length > 1;
    const hybrid = multi && devices.includes('cpu');
    const precision = field(form, 'precision');
    single.disabled = devices.length > 0;
    partition.disabled = !multi;
    partition.closest('label').hidden = !multi;
    const sequence = devices.map((id) => id.toUpperCase()).join(' → ');
    const summary = devices.length ? (multi ? `區塊執行順序 · ${sequence}` : `目前使用 ${sequence}`)
      : options.querySelector('input[value="cpu"]') ? '可同時勾選 CPU 與 CUDA，把模型區塊分配到 RAM 和 VRAM。' : '勾選 CUDA 卡，區塊依勾選順序執行。';
    const orderText = summary + (partitionReset ? ' 已清除之前的自訂區塊數。' : '');
    if (order.textContent !== orderText) order.textContent = orderText;

    const total = blocks?.valueAsNumber ?? savedBlocks;
    const raw = partition.value.trim();
    const hasCuda = (devices.length ? devices : [single.value]).some((id) => id.startsWith('cuda:'));
    const bf16 = precision?.querySelector('[value="bf16"]');
    if (bf16) {
      bf16.disabled = !hasCuda;
      if (!hasCuda && precision.value === 'bf16') precision.value = 'fp32';
    }
    const needsCuda = form.dataset.precision === 'bf16';
    offload.disabled = !hasCuda || !state.session?.capabilities?.includes('hybrid_training');
    offload.closest('label').hidden = offload.disabled;
    $(`${prefix}-memory-help`).hidden = offload.disabled;
    offload.checked = savedOffload ?? (hybrid && !raw);
    partition.closest('label').querySelector('.field-sub').textContent = '依上方順序輸入，總和須等於獨立區塊數。' +
      (hybrid ? '留空時依可用 VRAM 分配，剩餘區塊放入 RAM。' : '留空時平均分配。');
    const counts = raw.split(',').map(Number);
    const totalKnown = Number.isInteger(total);
    let error = '';
    if (needsCuda && !hasCuda) error = 'BF16 訓練請選擇至少一個 CUDA 裝置。';
    else if (multi && (!hybrid || raw) && totalKnown && devices.length > total) error = `每個裝置至少需要 1 個區塊。請減少裝置數或將區塊數提高至 ${devices.length}。`;
    else if (multi && raw && (!/^\d+(?:\s*,\s*\d+)*$/.test(raw) || counts.length !== devices.length
      || counts.some((value) => value < 1) || (totalKnown && counts.reduce((sum, value) => sum + value, 0) !== total))) {
      error = `依序為 ${devices.length} 個裝置填入各自的區塊數（每個裝置至少 1 個）。`
        + (totalKnown ? `合計需等於 ${total}。` : '');
    }
    partition.setCustomValidity(multi ? error : '');
    single.setCustomValidity(!multi && !single.disabled ? error : '');
    for (const input of options.querySelectorAll('input')) {
      input.setCustomValidity(!multi && single.disabled && input.checked ? error : '');
    }
    showNotice(`${prefix}-gpu-error`, error);
    if (form === training) updateEstimates();
  }

  options.addEventListener('change', ({target}) => {
    devices = target.checked ? [...devices, target.value] : devices.filter((id) => id !== target.value);
    if (partition.value.trim()) {
      partition.value = '';
      partitionReset = true;
    }
    update();
  });
  partition.addEventListener('input', () => { partitionReset = false; update(); });
  offload.addEventListener('change', () => { savedOffload = offload.checked; });
  single.addEventListener('change', update);
  field(form, 'precision')?.addEventListener('change', update);
  blocks?.addEventListener('input', update);

  return {
    setDevices(available, saved = [], savedPartition = null, blockCount = null, offloadSetting = null) {
      const cards = choices(available);
      const canRestore = cards.length > 1 && saved.length > 1 && saved.every((id) => cards.some((card) => card.id === id));
      devices = canRestore ? [...saved] : [];
      savedBlocks = blockCount;
      savedOffload = offloadSetting;
      partitionReset = false;
      partition.value = canRestore ? savedPartition || '' : '';
      renderChoices(cards);
      update();
    },
    syncDevices(available) {
      const cards = choices(available);
      if (inventory === JSON.stringify(cards.map(deviceLabel))) return;
      const selected = devices.filter((id) => cards.some((card) => card.id === id));
      if (selected.length !== devices.length && partition.value.trim()) {
        partition.value = '';
        partitionReset = true;
      }
      devices = selected;
      const active = single.value;
      single.replaceChildren(...available.map(deviceOption));
      if (available.some(({id}) => id === active)) single.value = active;
      renderChoices(cards);
      update();
    },
    configuration() {
      return {device: devices.join(',') || single.value, blocks_per_device: devices.length > 1
        ? partition.value.trim() || null : null,
      ...(state.session?.capabilities?.includes('hybrid_training') && !offload.disabled
        ? {offload_activations: savedOffload} : {})};
    },
  };
}

function modelSpec(config) {
  if (!config?.hidden) return '';
  const kind = config.kind || 'looped';
  const parts = [architectures[kind], `寬度 ${config.hidden}`, `${config.blocks} 區塊`];
  if (kind !== 'mlp') parts.push(`${config.heads} 頭`);
  if (config.attention_hidden != null) parts.push(`注意力寬度 ${config.attention_hidden}`);
  if (config.ffn_hidden != null) parts.push(`FFN ${config.ffn_hidden}`);
  if (config.experts > 1) parts.push(`${config.experts} 個 FFN 專家`);
  if (kind === 'looped') parts.push(`${config.loops} 輪`);
  if (config.state_slots) parts.push(`${config.state_slots} 個狀態槽`);
  if (config.modulus_bits > 16) parts.unshift('RSA-' + config.modulus_bits);
  if (config.precision) parts.push(config.precision.toUpperCase());
  return parts.join(' · ');
}

function parameterCount({kind, hidden, blocks, modulus_bits, h0_alpha, ffn_hidden, attention_hidden,
  experts = 1, embedding_gain = false, loop_gate_indices = [], state_slots = 0}) {
  const width = modulus_bits || 16;
  const ffn = ffn_hidden ?? 4 * hidden;
  const attention = attention_hidden ?? hidden;
  const ffnParams = experts * (2 * hidden * ffn + ffn + hidden) + (experts > 1 ? (hidden + 1) * experts : 0);
  const blockParams = ffnParams + (kind === 'mlp'
    ? 2 * (2 * width + 1) * (2 * width + 2) + 2 * hidden : 4 * attention * hidden + 3 * hidden + 3 * attention);
  const projection = kind === 'looped' && h0_alpha == null ? hidden ** 2 : 0;
  const stateParams = state_slots ? state_slots * hidden + hidden ** 2 + 1 : 0;  // +1: 可學習純量 gate
  return (2 * width + 16) * hidden + 4 + blocks * blockParams + projection + (embedding_gain ? hidden : 0)
    + loop_gate_indices.length + stateParams;
}

function modelParameters(entry) {
  if (!entry) return null;
  return entry.parameters ?? entry.shape?.total_params ?? entry.shape_tag?.params
    ?? (entry.architecture?.hidden ? parameterCount(entry.architecture) : null);
}

function sizedModelLabel(label, counts) {
  const available = (Array.isArray(counts) ? counts : [counts]).filter((count) => Number.isFinite(count) && count > 0);
  if (!available.length) return label;
  const sizes = [Math.min(...available), Math.max(...available)].map((count) => compactCount(count));
  return `${label}（${[...new Set(sizes)].join('–')}）`;
}

function denseForwardMacs({kind, hidden, blocks, loops, modulus_bits, h0_alpha, ffn_hidden, attention_hidden, experts = 1, state_slots = 0}) {
  const ctx = 2 * (modulus_bits || 16) + 1 + state_slots;
  const ffn = 2 * ctx * hidden * (ffn_hidden ?? 4 * hidden);
  const attention = kind === 'mlp' ? 2 * ctx ** 2 * hidden
    : (2 * ctx ** 2 + 4 * ctx * hidden) * (attention_hidden ?? hidden);
  const projection = kind === 'looped' && h0_alpha == null ? ctx * hidden ** 2 : 0;
  const router = experts > 1 ? ctx * hidden * experts : 0;
  const stateHead = state_slots ? state_slots * hidden ** 2 * loops : 0;
  return blocks * loops * (ffn + attention + router) + projection + stateHead + 2 * hidden * (ctx + 1);
}

function modelVersion(model, value) {
  const {name, step, latest, run_id, file} = model;
  const label = [step != null ? `${number(step)} 步` : '', latest ? '最新' : file, run_id].filter(Boolean).join(' · ');
  return {name, label, value, parameters: modelParameters(model), category: run_id ? '訓練匯出' : '本機模型'};
}

function shortStudyId(id) {
  return /^anls-\d{8}-(\d{6}-[a-f0-9]+)$/.exec(id)?.[1] ?? id;
}

function checkpointVersion(entry, value, category) {
  const {id, name, status} = entry;
  return {name, label: `${statuses[status] || status} · ${shortStudyId(id)}`, value, category, parameters: modelParameters(entry)};
}

function selectModelInfo() {
  const model = state.session?.models?.find(({id}) => id === $('model-select').value);
  if (!model) {
    showNotice('saved-model-spec', state.session?.models.length ? '選擇匯出版本以查看規格。'
      : '將 .nrsa 檔放入 models 目錄，或從訓練實驗匯出模型。');
    return;
  }
  const arch = model.architecture;
  const parts = [modelSpec({...arch, precision: model.precision})];
  parts.push(`${number(parameterCount(arch))} 個參數`);
  if (arch.kind === 'looped') parts.push(`H0 ${arch.h0_alpha == null ? '可學習投影' : arch.h0_alpha}`);
  if (!model.run_id && model.step != null) parts.push(`${number(model.step)} 步`);
  showNotice('saved-model-spec', parts.join(' · '));
  field(testing, 'snapshot_loop').max = String(arch.loops);
}

async function request(path, payload) {
  const options = {cache: 'no-store'};
  if (payload !== undefined) {
    options.method = 'POST';
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(`/studio/api${path}`, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const details = data?.detail;
    const label = {a: 'A', b: 'B', c: 'C', hidden: '隱藏維度', heads: '注意力頭數', train_primes: '訓練用質數數量', validation_primes: '驗證用質數數量'};
    const message = Array.isArray(details) ? details.map(({loc, msg}) => {
      const name = loc.at(-1);
      return name === 'body' ? msg : `${label[name] || name} · ${msg}`;
    }).join('。') : details;
    throw new Error(message || `工作台回應錯誤（${response.status}）`);
  }
  return data;
}

function showNotice(id, message) {
  const element = $(id);
  element.hidden = !message;
  if (element.textContent !== (message || '')) element.textContent = message || '';
}

function renderRunLog(failureId, logId, detail) {
  const failed = detail?.status === 'failed';
  const reason = detail?.error?.replace(/^neurorsa: /, '') || '程序未留下失敗原因。';
  const capacity = reason.match(/^(.+?):(\d+): ABC row exceeds the selected (\d+)-bit profile$/);
  const message = capacity ? `${capacity[1]} 第 ${capacity[2]} 筆資料超過所選的 ${capacity[3]} 位元模數容量。` : reason;
  showNotice(failureId, failed ? `失敗原因 · ${message}` : '');
  const panel = $(logId);
  const tail = detail?.log_tail ?? (failed ? detail?.error : '') ?? '';
  const key = detail ? `${detail.id}:${failed}` : '';
  if (key !== panel.dataset.key) {
    panel.dataset.key = key;
    panel.open = failed;
  }
  panel.hidden = !tail;
  const log = panel.querySelector('pre');
  if (log.textContent !== tail) log.textContent = tail;
}

function pickSource(id) {
  return $(id).value.split(':', 2);
}

function renderSourceVersions(id, preferred) {
  const select = $(id);
  const previous = select.value;
  const entries = sourceMenus.get(id) || [];
  const names = $(`${id}-group`);
  const target = entries.find(({value}) => value === preferred);
  if (target) names.value = target.name;
  const changedGroup = select.dataset.group !== names.value;
  select.dataset.group = names.value;
  const versions = entries.filter(({name}) => name === names.value);
  const categories = new Map();
  select.replaceChildren();
  if (versions.length > 1) {
    const prompt = new Option('選擇版本', '');
    prompt.disabled = true;
    select.add(prompt);
  }
  for (const {label, value, category, parameters} of versions) {
    if (category && !categories.has(category)) {
      const group = node('optgroup');
      group.label = category;
      categories.set(category, group);
      select.append(group);
    }
    (categories.get(category) || select).append(new Option(sizedModelLabel(label, parameters), value));
  }
  select.disabled = !versions.length;
  select.closest('label').hidden = !versions.length;
  select.value = target?.value ?? (versions.some(({value}) => value === previous) ? previous
    : versions.length === 1 ? versions[0].value : '');
  if (changedGroup || select.value !== previous) select.dispatchEvent(new Event('change'));
}

function fillSourceMenu(id, entries, defaultVersion) {
  const names = $(`${id}-group`);
  const signature = JSON.stringify(entries);
  if (signature === names.dataset.signature) return;
  names.dataset.signature = signature;
  sourceMenus.set(id, entries);
  const previous = names.value;
  const groups = new Map();
  for (const {name, parameters} of entries) {
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(parameters);
  }
  const options = [...groups.keys()].sort((a, b) => a.localeCompare(b, 'zh-TW'));
  names.replaceChildren(names.options[0], ...options.map((name) => new Option(sizedModelLabel(name, groups.get(name)), name)));
  // 「建立新模型」是佔位選項（value=''）本身就是一個合法選擇：來源清單空時
  // 不得把整顆 select 停用，否則要從零建模型的使用者只會看到灰掉的選項。
  names.disabled = !options.length && !names.hasAttribute('data-new-choice');
  names.value = options.includes(previous) ? previous : '';
  renderSourceVersions(id, names.value ? undefined : defaultVersion);
}

function sourceVersionPending(id) {
  return Boolean($(`${id}-group`).value && !$(id).value);
}

function pickTrainingSource() {
  const [kind, id] = pickSource('training-source');
  const action = $('training-checkpoint-action');
  return [kind === 'run' && !action.disabled ? action.value : kind, id];
}

function trainingModelSource() {
  const [kind, id] = pickTrainingSource();
  return kind === 'model' ? state.session?.models.find((model) => model.id === id) : null;
}

function trainingSourceArchitecture() {
  return trainingModelSource()?.architecture || state.transfer?.architecture;
}

function updateTrainingButton() {
  const [source] = pickSource('training-source');
  const action = $('training-checkpoint-action');
  action.disabled = source !== 'run' || !state.session?.capabilities.includes('capacity_transfer');
  action.closest('label').hidden = action.disabled;
  const [kind] = pickTrainingSource();
  const button = $('train-button');
  const active = state.session?.runs.find((run) => run.id === state.session.active_run);
  const busy = legacyStudioBusy();
  const pending = sourceVersionPending('training-source');
  button.formNoValidate = kind === 'run';
  button.disabled = !state.session || busy || state.starting || pending || (kind === 'transfer' && !state.transfer?.architecture);
  button.textContent = busy ? (active ? runStatusLabel(active) : state.session.active_adaptive ? '研究進行中' : '實驗進行中')
    : state.starting ? '正在啟動…' : pending ? '請先選擇版本'
    : {'run': '設定續訓', 'transfer': '從 Checkpoint 開始新實驗', 'model': '從模型開始訓練'}[kind] || '▶ 開始訓練';
  const submit = $('train-submit');
  submit.disabled = button.disabled;
  submit.formNoValidate = button.formNoValidate;
  submit.textContent = button.textContent;
  $('training-plan').hidden = !state.session || workbenchResearch() || kind === 'run' || pending;
}

async function syncTrainingSource() {
  const [kind, id] = pickTrainingSource();
  field(training, 'manual_training_shape').checked = false;
  state.transfer = null;
  if (kind === 'transfer') {
    const current = state.transfer = {};
    showNotice('training-source-note', '正在讀取 Checkpoint…');
    updateTrainingButton();
    try {
      current.architecture = (await request(`/runs/${encodeURIComponent(id)}/checkpoint`)).architecture;
    } catch (error) {
      current.error = error.message;
    }
    if (current !== state.transfer) return;
  }

  const architecture = trainingSourceArchitecture();
  if (architecture) {
    field(training, 'state_slots').value = architecture.state_slots ?? 0;
    for (const [key, value] of Object.entries(architecture)) {
      const input = field(training, key);
      if (input) input.value = value ?? '';
    }
  }
  if (!kind || (architecture && field(training, 'dataset').value)) applyDatasetCapacity(field(training, 'dataset').value);
  showNotice('training-source-note', kind === 'run' ? '按「設定續訓」可沿用原實驗的訓練狀態及資料。'
    : state.transfer?.error || (architecture
      ? `${modelSpec(architecture)}。可用相容的模數容量和資料建立新實驗。${kind === 'transfer' ? '沿用 optimizer 狀態。' : '由匯出權重起跑，重新建立 optimizer。'}`
      : ''));
  updateTrainingButton();
  field(training, 'blocks').dispatchEvent(new Event('input', {bubbles: true}));
}

function badge(element, text, tone) {
  element.className = `status${tone ? ` ${tone}` : ''}`;
  if (element.textContent !== text) element.textContent = text;
}

function showView(view) {
  state.view = view;
  for (const button of document.querySelectorAll('[data-view]')) {
    if (button.dataset.view === view) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
  $('training-view').hidden = view !== 'training';
  $('testing-view').hidden = view !== 'testing';
  $('adaptive-view').hidden = view !== 'adaptive';
  $('maintenance-view').hidden = view !== 'maintenance';
  $('breadcrumb').textContent = `工作區 / ${{training: '訓練', testing: '模型測試', adaptive: '自適應學習', maintenance: '維護'}[view]}`;
  syncTrainingWorkflow();
  if (view === 'training') drawChart();
  if (view === 'adaptive') {
    renderAdaptiveClock(study.detail);
    if (state.session) void refreshAdaptive();
  }
  if (view === 'maintenance') void refreshMaintenance();
}

function workbenchResearch() {
  return state.view === 'training' && $('training-workflow').value === 'adaptive';
}

function syncTrainingWorkflow() {
  const shared = $('adaptive-settings');
  const inWorkbench = workbenchResearch();
  const grid = $(inWorkbench ? 'training-grid' : 'adaptive-grid');
  if (shared.parentElement !== grid) grid.append(shared);
  $('training-settings').hidden = inWorkbench || !!state.trainingSettingsCollapsed;
  $('training-grid').classList.toggle('settings-collapsed', !inWorkbench && !!state.trainingSettingsCollapsed);
  $('train-button').hidden = inWorkbench;
  updateTrainingButton();
  $('training-settings-toggle').hidden = inWorkbench || !state.trainingSettingsCollapsed;
  if (inWorkbench && state.session) void refreshAdaptive();
}

function revealMonitor() {
  const card = cards.training.get(state.selected);
  if (card) card.element.open = true;
  $('monitor-title').scrollIntoView({block: 'nearest'});
}

function setTrainingSettings(expanded) {
  state.trainingSettingsCollapsed = !expanded;
  syncTrainingWorkflow();
  const reopen = $('training-settings-toggle');
  reopen.setAttribute('aria-expanded', String(expanded));
}

function configureForm(session) {
  const capacity = field(training, 'modulus_bits');
  capacity.replaceChildren(...session.modulus_profiles.map((bits) =>
    new Option(bits === 16 ? '16 位元（含合成資料）' : `RSA-${bits}`, bits)));
  field(training, 'precision').replaceChildren(...session.precisions.map((value) =>
    new Option(value === 'bf16' ? 'BF16（CUDA）' : value.toUpperCase(), value)));
  for (const [name, value] of Object.entries(session.defaults)) {
    const input = field(training, name);
    if (input && name !== 'device') input.value = value ?? '';
  }
  const select = field(training, 'device');
  for (const device of session.devices) {
    select.add(deviceOption(device));
  }
  const initialDevice = session.inference_device === 'cuda' ? 'cuda:0' : session.inference_device;
  if (session.devices.some(({id}) => id === initialDevice)) select.value = initialDevice;
  trainingGpus.setDevices(session.devices);
  $('adaptive-memory-help').hidden = !session.capabilities?.includes('hybrid_training');
  for (const name of ['validation_every', 'accumulation_steps', 'precision', 'kind', 'modulus_bits', 'dataset']) {
    field(training, name).closest('label').hidden = !Object.hasOwn(session.defaults, name);
  }
  for (const name of ['snapshot_loop', 'snapshot_file']) {
    field(testing, name).closest('label').hidden = !session.capabilities?.includes('snapshot');
  }
  $('settings-fields').disabled = false;
  updateDatasets(session);
  updateEstimates();
  configureAdaptive(session);
}

function updateDatasets(session) {
  const files = session.dataset_files || [];
  const trainingDataset = field(training, 'dataset');
  const previous = trainingDataset.value;
  fillDatasetOptions(trainingDataset, '內建合成資料', files);
  if (previous !== trainingDataset.value) updateEstimates();
  const supportsAdaptive = session.capabilities?.includes('adaptive_evaluation_sources');
  for (const [name, fallback] of Object.entries(adaptiveDatasetDefaults)) {
    const input = field(adaptiveForm, name);
    input.disabled = !supportsAdaptive;
    fillAdaptiveDatasetOptions(input, fallback, supportsAdaptive ? files : [],
      session.adaptive_factor_datasets || [], name === 'target_validation_dataset' ? 'validation' : 'test');
  }
  updateAdaptiveEvaluationHelp();
  showNotice('adaptive-evaluation-compatibility', supportsAdaptive ? '' : '重新啟動新版 Studio 後可選擇自訂評測資料。');
  const canSaveNotes = session.capabilities?.includes('adaptive_evaluation_notes');
  for (const name of Object.keys(adaptiveNoteLabels)) field(adaptiveForm, name).disabled = !canSaveNotes;
  showNotice('adaptive-notes-compatibility', canSaveNotes ? '' : '重新啟動新版 Studio 後可儲存評測附註。');
}

function fillAdaptiveDatasetOptions(input, fallback, files, factorSets, split) {
  const signature = JSON.stringify([files, factorSets]);
  if (signature === input.dataset.signature) return;
  const selected = input.value;
  input.dataset.signature = signature;
  const groups = [new Option(fallback, '')];
  if (factorSets.length) {
    const factor = node('optgroup');
    factor.label = '分解題庫';
    factor.append(...factorSets.map((entry) => new Option(adaptiveFactorLabel(entry, split), entry.id)));
    groups.push(factor);
  }
  if (files.length) {
    const multiply = node('optgroup');
    multiply.label = '乘法自訂資料';
    multiply.append(...files.map((name) => new Option(name, name)));
    groups.push(multiply);
  }
  input.replaceChildren(...groups);
  if (files.includes(selected) || factorSets.some(({id}) => id === selected)) input.value = selected;
}

function adaptiveFactorLabel(entry, split) {
  return `RSA-${entry.bits} 分解 · ${split === 'validation' ? '驗證集' : '測試集'} ${number(entry[`${split}_count`])} 題`;
}

function adaptiveFactorDataset(id) {
  return state.session?.adaptive_factor_datasets?.find((entry) => entry.id === id);
}

function adaptiveEvaluationBits() {
  return adaptiveFactorDataset(field(adaptiveForm, 'target_validation_dataset').value)?.bits ?? 16;
}

function adaptiveEvaluationName(id, split) {
  const dataset = adaptiveFactorDataset(id);
  return dataset ? adaptiveFactorLabel(dataset, split) : id;
}

function updateAdaptiveEvaluationHelp() {
  const choice = adaptiveFactorDataset(field(adaptiveForm, 'target_validation_dataset').value);
  $('adaptive-target-help').textContent = choice
    ? `給模型 ${choice.bits} 位元的 C，兩個質因數都答對才算正確，順序不限。每輪以 ${number(choice.validation_count)} 題的完全正確率評選分支。`
    : '16 位元乘法。給模型 A、B，C 完全正確才算答對。自訂檔案涵蓋的每個難度至少需要 16 題。';
  $('adaptive-test-help').textContent = choice
    ? `已配對獨立的 RSA-${choice.bits} 分解測試集（${number(choice.test_count)} 題），選定權重後評分。`
    : '16 位元乘法。選定權重後評分。啟動時會保存自訂題集的副本。';
}

function fillDatasetOptions(input, fallback, files) {
  const signature = JSON.stringify(files);
  if (signature === input.dataset.signature) return;
  const selected = input.value;
  input.dataset.signature = signature;
  input.replaceChildren(new Option(fallback, ''), ...files.map((name) => new Option(name, name)));
  if (files.includes(selected)) input.value = selected;
}

function datasetCapacityHint(path) {
  const tag = /(?:^|[_.-])(?:rsa[-_]?|toy)?(16|128|256|512|1024|2048|3072|4096)(?=$|[_.-])/i;
  const match = path.split('/').reverse().map((part) => part.match(tag)).find(Boolean);
  return match ? Number(match[1]) : null;
}

function applyDatasetCapacity(path) {
  const hint = path ? datasetCapacityHint(path) : 16;
  const supported = state.session?.modulus_profiles.find((bits) => hint && bits >= hint);
  const architecture = trainingSourceArchitecture();
  const capacity = field(training, 'modulus_bits');
  if (supported && (!architecture || (state.session.capabilities.includes('capacity_transfer')
    && architecture.kind !== 'mlp' && supported > Number(capacity.value)))) capacity.value = String(supported);
}

function updateEstimates() {
  const capacity = Number(field(training, 'modulus_bits').value) || 16;
  const source = field(training, 'dataset');
  const external = !!source.value;
  source.setCustomValidity(!external && capacity !== 16 ? '這個 RSA 規格需要選擇外部資料集。' : '');
  const hint = datasetCapacityHint(source.value);
  const tooSmall = hint !== null && capacity < hint;
  $('dataset-capacity-note').classList.toggle('field-error', tooSmall);
  showNotice('dataset-capacity-note', hint === null ? '' : tooSmall
    ? `資料集標示 ${hint} 位元，超過目前的 ${capacity} 位元容量。`
    : `資料集標示 ${hint} 位元，目前使用 ${capacity} 位元容量。`);
  $('dataset-widths').textContent = `A、B 各 ${capacity / 2} 位元，C 為 ${capacity} 位元。`;
  $('synthetic-split').hidden = external;
  $('external-split').hidden = !external;
  for (const name of ['train_primes', 'validation_primes']) field(training, name).disabled = external;
  field(training, 'eval_relations').disabled = !external;
  const architecture = field(training, 'kind');
  architecture.querySelector('[value="mlp"]').disabled = capacity !== 16;
  if (capacity !== 16 && architecture.value === 'mlp') architecture.value = 'looped';
  const kind = architecture.value;
  const original = trainingSourceArchitecture();
  const manual = field(training, 'manual_training_shape');
  const canEdit = !!original && state.session?.capabilities.includes('training_manual_shape');
  $('training-manual-shape-option').hidden = !canEdit;
  manual.disabled = !canEdit;
  showNotice('training-manual-shape-help', canEdit && manual.checked ? '沿用重疊權重。形狀改變時會重新建立最佳化器。' : '');
  const fixedArchitecture = !!original && (!canEdit || !manual.checked);
  $('architecture-note').textContent = architectureNotes[kind];
  const [hidden, heads, blocks, configuredLoops] = modelFields.map((key) => Number(field(training, key).value));
  const loops = kind === 'looped' ? configuredLoops : 1;
  const h0 = field(training, 'h0_alpha');
  const stateSlots = field(training, 'state_slots');
  for (const [name, shown] of [['heads', kind !== 'mlp'], ['loops', kind === 'looped'],
                               ['h0_alpha', kind === 'looped' && Object.hasOwn(state.session?.defaults || {}, 'h0_alpha')],
                               ['state_slots', kind === 'looped' && Object.hasOwn(state.session?.defaults || {}, 'state_slots')]]) {
    const input = field(training, name);
    input.disabled = !shown || (name === 'h0_alpha' || name === 'state_slots' ? !!original : fixedArchitecture);
    input.closest('label').hidden = !shown;
  }
  field(training, 'kind').disabled = !!original;
  for (const name of ['hidden', 'blocks']) field(training, name).disabled = fixedArchitecture;
  field(training, 'modulus_bits').disabled = !!original &&
    (original.kind === 'mlp' || !state.session.capabilities.includes('capacity_transfer'));
  $('h0-help').hidden = h0.disabled;
  $('state-slots-help').hidden = stateSlots.disabled;
  const precision = field(training, 'precision').value;
  $('precision-note').textContent = precision.startsWith('q')
    ? `${precision.slice(1)} 位元權重量化感知訓練，適用 CPU／CUDA。${precision === 'q4'
      ? '模型匯出以 4 位元儲存主要權重，Checkpoint 保留 FP32 主權重。' : '匯出以 FP32 保存量化後的值。'}`
    : precision === 'bf16' ? 'CUDA 混合精度訓練，權重與最佳化器狀態使用 FP32。' : '使用 FP32 訓練。';
  const attentionInput = field(training, 'attention_hidden');
  const ffnInput = field(training, 'ffn_hidden');
  const expertInput = field(training, 'experts');
  const customWidths = Object.hasOwn(state.session?.defaults || {}, 'ffn_hidden');
  attentionInput.closest('label').hidden = !customWidths || kind === 'mlp';
  ffnInput.closest('label').hidden = !customWidths;
  expertInput.closest('label').hidden = !Object.hasOwn(state.session?.defaults || {}, 'experts') || kind === 'mlp';
  attentionInput.disabled = attentionInput.closest('label').hidden || fixedArchitecture;
  ffnInput.disabled = ffnInput.closest('label').hidden || fixedArchitecture;
  expertInput.disabled = expertInput.closest('label').hidden || fixedArchitecture;
  if (fixedArchitecture) {
    attentionInput.value = original.attention_hidden ?? '';
    ffnInput.value = original.ffn_hidden ?? '';
    expertInput.value = original.experts ?? 1;
  }
  const attentionHidden = fixedArchitecture ? original.attention_hidden ?? hidden
    : (!attentionInput.disabled && Number(attentionInput.value)) || hidden;
  const ffnHidden = fixedArchitecture ? original.ffn_hidden ?? 4 * hidden
    : (!ffnInput.disabled && Number(ffnInput.value)) || 4 * hidden;
  const headError = kind !== 'mlp' && attentionHidden && heads && attentionHidden % heads ? '注意力頭數必須整除注意力寬度。' : '';
  field(training, 'heads').setCustomValidity(headError);
  showNotice('model-error', headError);
  const config = {kind, hidden, blocks, modulus_bits: capacity, h0_alpha: h0.value === '' ? null : Number(h0.value),
  state_slots: kind === 'looped' ? (Number(stateSlots.value) || 0) : 0,
    attention_hidden: attentionHidden, ffn_hidden: ffnHidden,
    experts: kind === 'mlp' ? 1 : fixedArchitecture ? original.experts ?? 1 : Number(expertInput.value) || 1,
    embedding_gain: original?.embedding_gain, loop_gate_indices: original?.loop_gate_indices?.filter((index) => index < loops)};
  $('parameter-count').textContent = !headError && hidden && blocks
    ? number(parameterCount(config)) : '—';
  $('param-preview').textContent = !headError && hidden && blocks
    ? `參數量預覽：${compactCount(parameterCount(config))}` : '參數量預覽：—';
  $('weight-size').textContent = !headError && hidden && blocks
    ? `｜FP32 權重容量：${fp32WeightSize(parameterCount(config))}` : '｜FP32 權重容量：—';
  $('train-size').textContent = !headError && hidden && blocks
    ? `｜含梯度與優化器：${trainingFootprint(parameterCount(config))}` : '｜含梯度與優化器：—';
  $('layer-count').textContent = blocks && loops ? number(blocks * loops) : '—';
  $('head-dimension').textContent = kind !== 'mlp' && attentionHidden && heads && !headError ? number(attentionHidden / heads) : '—';
  $('ffn-size').textContent = ffnHidden ? number(ffnHidden) : '—';
  $('context-length').textContent = capacity ? number(2 * capacity + 1 + config.state_slots) : '—';
  const steps = field(training, 'steps');
  const devices = trainingGpus.configuration().device.toUpperCase().replaceAll(',', ' + ');
  const size = !headError && hidden && blocks ? compactCount(parameterCount(config)) : '規格待修正';
  $('plan-model').textContent = `${architectures[kind]} · ${size}`;
  $('plan-device').textContent = `${devices} · ${precision.toUpperCase()}`;
  $('plan-steps').textContent = !steps.validity.valid ? '請檢查步數' : steps.value ? number(steps.valueAsNumber) : '不限，需手動停止';
  $('plan-steps').classList.toggle('unlimited', !steps.value);

  const total = state.session?.prime_count ?? 54;
  const train = Number(field(training, 'train_primes').value);
  const validation = Number(field(training, 'validation_primes').value);
  const test = total - train - validation;
  const validSplit = train >= 2 && validation >= 2 && test >= 2;
  field(training, 'validation_primes').setCustomValidity(test < 2 ? '測試集至少須保留 2 個質數。' : '');
  $('test-primes').textContent = external ? '自動保留' : validSplit ? `${number(test)} 個質數` : '—';
  $('test-dataset-note').textContent = external
    ? '使用獨立的因數分組，供最終評測。'
    : '由剩餘質數生成，供最終評測。';
  for (const [id, count] of [['train-share', train], ['validation-share', validation], ['test-share', test]]) {
    $(id).style.width = validSplit ? `${100 * count / total}%` : '0';
  }
}

// 左側清單的列＝「選取區＋動作區」兩段：動作按鈕不能巢在選取按鈕裡（HTML 不合法），
// 所以每列是 div.run-row，裡面一個選取 button ＋ 一排動作 button。
function runActionButton(text, action, id, title) {
  const button = node('button', text, `subtle run-action${action === 'delete' ? ' danger' : ''}`);
  button.type = 'button';
  button.dataset[action] = id;
  button.title = title;
  button.setAttribute('aria-label', `${text} ${id}`);
  return button;
}

function runRow(row) {
  const wrap = node('div', null, 'run-row');
  const button = node('button');
  button.type = 'button';
  button.dataset.run = row.id;
  button.title = `${row.name} · ${row.label}${row.reason ? `（${row.reason}）` : ''}`;
  if (row.id === state.selected) { button.setAttribute('aria-current', 'true'); wrap.classList.add('selected'); }
  const info = node('span', null, 'run-info');
  info.append(node('span', row.name, 'run-name'));
  info.append(node('span', row.label, 'run-phase'));
  if (row.trial) info.append(node('span', '探測輪', 'run-tag'));
  if (row.tag) info.append(node('span', row.tag.tag, 'run-tag'));
  button.append(info, node('span', null, `run-dot ${row.status}`));
  wrap.append(button);
  const actions = node('div', null, 'run-actions');
  if (row.archivable) actions.append(runActionButton('封存', 'archive', row.id,
    `封存 ${row.name}：整包搬進 runs/.studio-archive，左側清單消失（可用「已封存」還原）`));
  if (row.deletable) actions.append(runActionButton('刪除', 'delete', row.id,
    row.reason || `刪除 ${row.name}：整包（含模型與 checkpoint）進維護回收區，可還原`));
  wrap.append(actions);
  return wrap;
}

function archivedRow(entry) {
  const wrap = node('div', null, 'run-row archived');
  const info = node('span', null, 'run-info');
  info.append(node('span', entry.name, 'run-name'));
  info.append(node('span', entry.original_exists ? '原位已佔用・無法還原' : '可還原', 'run-tag'));
  const actions = node('div', null, 'run-actions');
  const restore = node('button', '還原', 'subtle run-action');
  restore.type = 'button';
  restore.dataset.unarchive = entry.id;
  restore.disabled = entry.original_exists;
  restore.title = entry.original_exists ? `${entry.original} 已被占用，無法還原 ${entry.name}`
    : `把 ${entry.name} 搬回 ${entry.original}`;
  restore.setAttribute('aria-label', `還原 ${entry.name}`);
  actions.append(restore);
  wrap.append(info, actions);
  return wrap;
}

function focusRunRow(list, id) {
  if (!id) return;
  for (const button of list.querySelectorAll('[data-run]')) {
    if (button.dataset.run === id) { button.focus({preventScroll: true}); return; }
  }
}

// 點卡片就立刻變色，不必等下一次 refresh（/session 在 USB 碟上要 1.25–3.5 秒）。
function syncRunListSelection() {
  for (const button of $('run-list').querySelectorAll('[data-run]')) {
    const selected = button.dataset.run === state.selected;
    if (selected) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
    button.parentElement?.classList.toggle('selected', selected);
  }
}

function showRunListStatus(message, isError = false) {
  showNotice('run-list-status', message || '');
  $('run-list-status').classList.toggle('error', !!message && !!isError);
}

async function deleteRunRecord(id) {
  if (!state.session?.capabilities?.includes('maintenance_family')) {
    showRunListStatus('這個 Studio 版本不支援刪除實驗紀錄，請重新啟動 Studio。', true);
    return;
  }
  if (maintenance.busy || maintenance.confirmation) return;
  maintenance.busy = true;
  renderMaintenanceSelection();
  showRunListStatus('正在查詢關聯項目…');
  try {
    const seeds = {run_ids: [id]};
    const preview = await request('/maintenance/family/preview', seeds);
    showRunListStatus('');
    confirmRemoval({entries: [{id}], preview, seeds, sidebar: true}, 'run');
  } catch (error) {
    showRunListStatus(error.message, true);
  } finally {
    maintenance.busy = false;
    renderMaintenanceSelection();
  }
}

async function archiveRun(id) {
  try {
    const result = await request('/maintenance/archive', {run_ids: [id]});
    showRunListStatus(`已封存 ${id} → runs/.studio-archive（按「已封存」可還原）`);
    if (state.selected === id) { state.selected = null; state.detail = null; }
    await refresh();
    return result;
  } catch (error) {
    showRunListStatus(error.message, true);
    return null;
  }
}

async function unarchiveRun(entryId) {
  try {
    const result = await request('/maintenance/unarchive', {ids: [entryId]});
    showRunListStatus(`已還原 ${result?.restored?.[0] ?? entryId}`);
    await refresh();
    return result;
  } catch (error) {
    showRunListStatus(error.message, true);
    return null;
  }
}

function renderHistory(session) {
  const list = $('run-list');
  const query = $('run-search').value.trim().toLowerCase();
  const archived = session.archived || [];
  if (!archived.length) state.archivedShown = false;
  const archivedShown = state.archivedShown && archived.length > 0;
  const toggle = $('archive-toggle');
  toggle.hidden = !archived.length;
  toggle.textContent = archivedShown ? '返回實驗' : `已封存 ${archived.length}`;
  toggle.setAttribute('aria-pressed', String(archivedShown));
  const rows = archivedShown ? archived : session.runs.map((run) => ({
    id: run.id, name: run.name || run.id, status: run.status, tag: run.shape_tag,
    label: runStatusLabel(run), deletable: !!run.deletable, reason: run.deletable_reason || '',
    archivable: !!run.archivable, trial: !!run.trial,
  }));
  const matches = rows.filter((row) => [row.name, row.id, row.label, row.tag?.tag, row.trial && '探測輪']
    .some((value) => value && value.toLowerCase().includes(query)));
  $('run-count').textContent = query ? `${matches.length}/${rows.length}` : `${rows.length} 筆`;
  const signature = JSON.stringify([archivedShown, matches]);
  if (signature === list.dataset.signature) {
    syncRunListSelection();
    return;
  }
  list.dataset.signature = signature;
  const hadFocus = list.contains(document.activeElement);
  const focusedRun = hadFocus ? document.activeElement.dataset.run : null;
  list.replaceChildren(...matches.map(archivedShown ? archivedRow : runRow));
  if (!matches.length) list.append(node('p', query ? '沒有符合的實驗，請更換關鍵字。' : '還沒有實驗紀錄'));
  if (hadFocus) focusRunRow(list, focusedRun ?? state.selected);
}

function updateRunList(session) {
  updateDatasets(session);
  renderHistory(session);
  const running = session.runs.filter((run) => activeRunStatuses.has(run.status)).length;
  const resumableCount = session.runs.filter((run) => run.can_resume).length;
  $('training-overview').textContent = session.runs.length
    ? `${session.runs.length} 筆實驗　·　${running} 筆執行中　·　${resumableCount} 筆可續訓`
    : '設定模型和步數，開始第一個實驗。';

  const models = session.models;
  const latest = models.find((model) => model.run_id === state.selected && model.latest);
  fillSourceMenu('model-select', models.map((model) => modelVersion(model, model.id)), latest?.id ?? models[0]?.id);
  selectModelInfo();
  $('test-button').disabled = !$('model-select').value || state.testing;
  const resumable = session.runs.filter(({can_resume}) => can_resume);
  const trainingModels = session.capabilities.includes('capacity_transfer') ? models : [];
  fillSourceMenu('training-source', [
    ...resumable.map((run) => checkpointVersion(run, `run:${run.id}`, '訓練 Checkpoint')),
    ...trainingModels.map((model) => modelVersion(model, `model:${model.id}`)),
  ]);
  updateTrainingButton();
  const candidates = session.runs.filter((run) => run.id !== state.selected && ['completed', 'stopped'].includes(run.status));
  const comparisonSelect = $('compare-run');
  const options = candidates.map((run) => [run.id, sizedModelLabel(run.name, modelParameters(run))]);
  const comparisonOptions = JSON.stringify(options);
  if (comparisonOptions !== comparisonSelect.dataset.signature) {
    comparisonSelect.dataset.signature = comparisonOptions;
    const selected = comparisonSelect.value;
    comparisonSelect.replaceChildren(new Option('選擇對照實驗', ''), ...options.map(([id, label]) => new Option(label, id)));
    if (candidates.some(({id}) => id === selected)) comparisonSelect.value = selected;
    else {
      comparison = null;
      showNotice('compare-note', '');
    }
  }
}

function chartRequestKey() {
  const {recentSteps, startStep, endStep} = chartOptions;
  const bounds = state.chart === 'custom' ? [recentSteps] : state.chart === 'range' ? [startStep, endStep] : [];
  return JSON.stringify([state.selected, state.chart, ...bounds]);
}

async function requestChartDetail(runId) {
  const mode = state.chart;
  const {recentSteps, startStep, endStep} = chartOptions;
  const supportsRanges = state.session.capabilities.includes('chart_ranges');
  const custom = mode === 'custom' || mode === 'range';
  const query = new URLSearchParams({window: mode});
  if (mode === 'custom') query.set('recent_steps', recentSteps);
  if (mode === 'range') {
    query.set('start_step', startStep);
    query.set('end_step', endStep);
  }
  if (custom && !supportsRanges) query.set('window', mode === 'custom' && recentSteps <= 2000 ? 'recent' : 'history');
  const detail = await request(`/runs/${encodeURIComponent(runId)}?${query}`);
  if (!custom || supportsRanges) return detail;

  // Older Studio processes can serve the new frontend while a run is active.
  const latest = detail.loss.at(-1);
  const from = mode === 'range' ? startStep : latest ? Math.max(0, latest.step - recentSteps + 1) : null;
  const to = mode === 'range' ? endStep : latest?.step ?? null;
  const loss = from === null ? [] : detail.loss.filter(({step}) => from <= step && step <= to);
  const chart = {...detail.chart, window: mode, range_start: from, range_end: to, shown_points: loss.length,
    legacy_sampled: detail.chart?.shown_points > detail.loss.length};
  return {...detail, loss, chart, latest_loss: latest};
}

async function refresh() {
  const id = ++refreshId;
  let connected = false;
  try {
    const session = await request('/session');
    if (id !== refreshId) return;
    connected = true;
    const first = !state.session;
    const shapeSearchChanged = ['adaptive_shape_search', 'adaptive_advanced_shapes', 'adaptive_sparse_experts',
      'adaptive_lossless_expansion', 'adaptive_ligo'].some((feature) =>
      state.session?.capabilities?.includes(feature) !== session.capabilities?.includes(feature));
    state.session = session;
    if (first) configureForm(session);
    else {
      trainingGpus.syncDevices(session.devices);
      const devicesChanged = syncAdaptiveDevices(session.devices);
      if (devicesChanged || shapeSearchChanged) updateAdaptiveSettings();
    }
    updateVramUsage(session.devices);
    // 進頁時 /session 還沒回來（能力清單為空）會把實驗紀錄清單留空 → 能力到位後補渲染。
    if (state.view === 'maintenance' && !maintenance.loading && !maintenance.entries.length) listMaintenanceEntries();
    if (state.view === 'adaptive' || workbenchResearch()) void refreshAdaptive();
    if (state.view === 'adaptive') renderAutoloop(session.autoloop, session);
    if (!session.runs.some((run) => run.id === state.selected)) {
      state.selected = liveRun(session) || session.active_run || session.runs[0]?.id || null;
      state.detail = null;
    } else if (state.follow) {
      // Auto-follow: move the monitor onto a training run as soon as the current selection goes idle.
      const live = liveRun(session);
      const current = session.runs.find((run) => run.id === state.selected);
      const idle = !activeRunStatuses.has(current?.status);
      if (live && live !== state.selected && idle) {
        state.selected = live;
        state.detail = null;
      }
    }
    updateRunList(session);
    $('connection').textContent = '本機服務已連線';
    document.querySelector('.signal').classList.add('online');
    $('system-tag').textContent = session.inference_device === 'cpu' ? '本機 · CPU' : `本機 · ${session.inference_device.toUpperCase()}`;
    $('session-error').hidden = true;
    const selected = state.selected;
    const summary = session.runs.find((run) => run.id === selected);
    const chartKey = chartRequestKey();
    mountJobCards('training', session.runs, selected, state.detail);
    const previews = state.view === 'training'
      ? refreshJobCards('training', selected, () => id === refreshId && selected === state.selected)
      : null;
    if (selected && (state.detail?.id !== selected || state.detail.status !== summary?.status || state.chartKey !== chartKey ||
        ['running', 'pausing', 'cancelling', 'stopping', 'disconnected'].includes(summary?.status))) {
      const detail = await requestChartDetail(selected);
      if (id !== refreshId || chartKey !== chartRequestKey()) return;
      state.detail = detail;
      state.chartKey = chartKey;
    }
    renderMonitor();
    updateFollowButton();
    await previews;
  } catch (error) {
    if (id !== refreshId) return;
    if (!connected) {
      $('connection').textContent = '無法取得工作階段';
      document.querySelector('.signal').classList.remove('online');
      $('system-tag').textContent = '等待重新連線';
    }
    $('session-error-text').textContent = connected ? `無法更新實驗資料，請重試。 ${error.message}`
      : `無法取得工作階段，將自動重試。 ${error.message}`;
    $('session-error').hidden = false;
  }
}

function updateFollowButton() {
  const button = $('follow-toggle');
  if (!button) return;
  button.textContent = `自動追蹤：${state.follow ? '開' : '關'}`;
  button.setAttribute('aria-pressed', String(state.follow));
}

$('follow-toggle')?.addEventListener('click', () => {
  state.follow = !state.follow;
  updateFollowButton();
  if (state.follow && state.session) {
    const live = liveRun(state.session);
    if (live && live !== state.selected) {
      state.selected = live;
      state.detail = null;
    }
    refresh();
  }
});

function reloadChart(delay = 0) {
  clearTimeout(chartReloadTimer);
  $('chart-tooltip').hidden = true;
  renderChart();
  if (delay) chartReloadTimer = setTimeout(refresh, delay);
  else refresh();
}

$('chart-range').addEventListener('click', (event) => {
  const mode = event.target.closest('[data-window]')?.dataset.window;
  if (!mode || mode === state.chart) return;
  if (mode === 'range' && chartOptions.endStep === null) {
    chartOptions.endStep = Math.max(1, state.detail?.step || 0);
  }
  field(chartForm, 'recent_steps').value = chartOptions.recentSteps;
  field(chartForm, 'start_step').value = chartOptions.startStep;
  field(chartForm, 'end_step').value = chartOptions.endStep ?? '';
  state.chart = mode;
  chartForm.hidden = !['custom', 'range'].includes(mode);
  for (const group of ['custom', 'range']) {
    const fields = $(`chart-${group}-fields`);
    fields.hidden = fields.disabled = mode !== group;
  }
  showNotice('chart-window-error', '');
  reloadChart();
});

function applyChartInputs(delay) {
  showNotice('chart-window-error', '');
  if (state.chart === 'custom') {
    const input = field(chartForm, 'recent_steps');
    if (!input.validity.valid) return;
    chartOptions.recentSteps = input.valueAsNumber;
  } else if (state.chart === 'range') {
    const start = field(chartForm, 'start_step');
    const end = field(chartForm, 'end_step');
    if (!start.validity.valid || !end.validity.valid) return;
    if (start.valueAsNumber > end.valueAsNumber) {
      showNotice('chart-window-error', '結束步數須大於或等於起始步數。');
      return;
    }
    Object.assign(chartOptions, {startStep: start.valueAsNumber, endStep: end.valueAsNumber});
  }
  reloadChart(delay);
}

chartForm.addEventListener('input', () => applyChartInputs(200));
chartForm.addEventListener('submit', (event) => {
  event.preventDefault();
  applyChartInputs(0);
});

function trainingSaveProgress(detail) {
  if (detail?.launched_by === 'cli-course') return null;
  const stopped = detail?.status === 'stopped';
  const saveStopped = detail?.status === 'save_stopped';
  const pausing = ['pausing', 'paused'].includes(detail?.status);
  const stopping = stopped || saveStopped || detail?.status === 'stopping';
  const pending = detail?.save_pending || stopping || detail?.status === 'pausing';
  const progress = detail?.save_progress || (pending ? {stage: 'waiting'} : null);
  if (!progress) return null;
  const steps = progress.step ?? detail?.saved_step;
  const percent = progress?.percent ?? (stopped ? 100 : null);
  const descriptions = {waiting: '等待目前訓練步驟完成',
    weights: '正在寫入模型權重並計算校驗碼', package: '正在壓縮並封裝 .nrsa 模型',
    complete: pausing ? '已暫停，Checkpoint 已保存' : saveStopped ? '已停止，Checkpoint 已保存' : '模型已保存'};
  const phase = runPhaseLabels[progress?.stage];
  let status = stopped ? descriptions.complete : descriptions[progress?.stage] ||
    (phase ? `正在${phase}` : '這次實驗的程序未回報評測與匯出階段');
  const samples = evaluationSamples(progress);
  if (samples) {
    const samplePercent = phasePercent(progress.completed, progress.total);
    status += ` · ${samplePercent == null ? '' : `${samplePercent}% · `}${samples}`;
  } else if (percent === 100 && steps != null) {
    status += ` · 第 ${number(steps)} 步`;
  }
  return {title: pausing ? '暫停進度' : stopping ? '停止進度' : '模型保存進度', percent, message: status};
}

function renderSaveProgress(detail) {
  const progress = trainingSaveProgress(detail);
  renderOperationProgress('model-save-progress', 'save', progress?.title, progress?.percent, progress?.message);
}

function renderOperationProgress(panel, prefix, title, value, message) {
  const box = $(panel);
  box.hidden = !message;
  if (box.hidden) return;
  box.toggleAttribute('data-active', value !== 100);
  $(`${prefix}-title`).textContent = title;
  const bar = $(`${prefix}-bar`);
  if (value == null) bar.removeAttribute('value');
  else bar.value = value;
  showNotice(`${prefix}-percent`, value == null ? '' : `${number(value)}%`);
  showNotice(`${prefix}-stage`, message);
}

function evaluationValues(values, blanks = false) {
  return Object.entries(values)
    .map(([key, value]) => `${key.toUpperCase()} = ${value ?? (blanks ? '？' : '—')}`)
    .join('　');
}

function renderFinalEvaluation(detail) {
  const panel = $('final-evaluation');
  const trace = detail?.final_evaluation;
  panel.hidden = !trace;
  if (!trace) {
    delete panel.dataset.signature;
    return;
  }
  const live = activeRunStatuses.has(detail.status) && detail.activity?.operation === 'final' &&
    detail.activity.stage === 'evaluate';
  const question = live ? trace.current : null;
  const split = splitNames[trace.split] || trace.split;
  const signature = JSON.stringify([detail.id, detail.status, live, trace]);
  if (signature === panel.dataset.signature) return;
  panel.dataset.signature = signature;
  const latest = trace.splits[trace.split];
  let status = `第 ${number(trace.step)} 步 · ${split}`;
  if (question) {
    const range = trace.batch_end > question.index ? `–${number(trace.batch_end)}` : '';
    status += ` · 正在作答第 ${number(question.index)}${range} 題`;
  } else if (live && latest.completed === latest.total) {
    status += ' · 作答完成，正在彙整評測';
  } else if (Object.values(trace.splits).every((score) => score.completed === score.total)) {
    status += ' · 作答完成';
  }
  $('final-evaluation-status').textContent = status;
  $('final-evaluation-question').hidden = !question;
  if (question) {
    $('final-question-task').textContent = (trace.batch_end > question.index ? '批次首題 · ' : '') + tasks[question.task];
    $('final-question-input').textContent = evaluationValues(question.input, true);
  }
  const fraction = (correct, total) => total ? `${percent(correct / total)}（${number(correct)}/${number(total)}）` : '—';
  const splits = Object.keys(splitNames).filter((name) => Object.hasOwn(trace.splits, name));
  $('final-evaluation-scores').replaceChildren(...splits.map((name) => {
    const score = trace.splits[name];
    const row = node('tr');
    row.append(node('th', splitNames[name] || name), node('td', `${number(score.completed)} / ${number(score.total)}`),
      node('td', fraction(score.classification_correct, score.completed)),
      node('td', fraction(score.exact_matches, score.numeric_examples)));
    return row;
  }));
  $('final-answers').hidden = !trace.recent.length;
  $('final-answer-rows').replaceChildren(...trace.recent.slice().reverse().map((answer) => {
    const row = node('tr');
    const questionCell = node('td');
    const predictionCell = node('td');
    const targetCell = node('td');
    const gradeCell = node('td');
    questionCell.append(node('strong', `${splitNames[answer.split] || answer.split} #${number(answer.index)}`),
      node('span', tasks[answer.task]), node('code', evaluationValues(answer.input, true)));
    predictionCell.append(node('span', answer.predicted_rsa ? 'RSA' : '非 RSA'),
      node('code', evaluationValues(answer.prediction)));
    targetCell.append(node('span', answer.target_rsa ? 'RSA' : '非 RSA'),
      node('code', evaluationValues(answer.target)));
    gradeCell.append(node('span', answer.class_correct ? '分類正確' : '分類錯誤'));
    if (answer.numeric_correct != null) {
      gradeCell.append(node('span', answer.numeric_correct ? '數值完全正確' : '數值錯誤'));
    }
    row.append(questionCell, predictionCell, targetCell, gradeCell);
    return row;
  }));
}

function renderGpuMonitor(panelId = 'gpu-panel', rowsId = 'gpu-rows', research = null) {
  const cards = cudaDevices(state.session?.devices || []);
  const uuid = (id) => id?.toLowerCase().replace(/^gpu-/, '');
  const readings = new Map((state.session?.gpus || []).filter(({gpu_id}) => gpu_id)
    .map((reading) => [uuid(reading.gpu_id), reading]));
  $(panelId).hidden = !cards.length;
  $(rowsId).replaceChildren(...cards.map((card) => {
    const reading = readings.get(uuid(card.gpu_id));
    const {temperature_c, utilization_percent} = reading || {};
    const row = node('tr');
    const label = node('th', deviceLabel(card));
    label.scope = 'row';
    row.append(label, node('td', vramUsage(card)),
               node('td', typeof temperature_c === 'number' ? temperature_c + ' °C' : '—'),
               node('td', typeof utilization_percent === 'number' ? utilization_percent + '%' : '—'));
    if (research) {
      const active = research.active.get(card.id);
      const assigned = research.devices.includes(card.id);
      row.append(node('td', active || (assigned ? '本研究裝置' : '—')));
    }
    return row;
  }));
}

function trainingActions(detail) {
  const course = detail?.launched_by === 'cli-course';
  const trial = !!detail?.external;
  const control = state.session?.capabilities;
  // 探測輪的七級控制檔（course.control）在新版 Studio 可從 UI 操作；舊版 Studio 維持唯讀。
  const trialControl = !trial || control?.includes('trial_training_control');
  const running = detail?.status === 'running';
  const coursePaused = course && detail.status === 'pausing' && trialControl;
  const loop = state.session?.autoresearch;
  return {
    pause: running && trialControl,
    continue: coursePaused && control?.includes('course_continue'),
    save: running && state.session?.capabilities?.includes('manual_save_stop') && !course,
    halt: running && !course,
    save_stop: running && state.session?.capabilities?.includes('manual_save_stop') && !course,
    stop: (running || coursePaused) && control?.includes('manual_save_stop') && trialControl,
    resume: !!detail?.can_resume && !legacyStudioBusy() && !course,
    cancel: ['running', 'pausing', 'paused'].includes(detail?.status) && (!course || trialControl),
    loop: trial && control?.includes('autoresearch_control') && (loop?.running || loop?.control === 'stop'),
    test: !!state.session?.models?.some((model) => model.run_id === detail?.id && model.latest),
  };
}

const actionLabels = {
  save: '保存 Checkpoint 與模型', halt: '停止（不保存）', save_stop: '停止並保存 Checkpoint',
  stop: '停止＋跑測驗集＋保存', pause: '暫停', resume: '從 Checkpoint 續訓',
  cancel: '取消', test: '測試此實驗的最新模型', loop: '停止研究迴路',
};
const courseActionLabels = {
  stop: '停止這輪（提交前不保存）', pause: '暫停（保留在記憶體）', continue: '繼續本輪', cancel: '放棄這輪',
};

function renderMonitor() {
  const detail = state.detail;
  mountJobCards('training', state.session?.runs || [], state.selected, detail);
  const last = detail?.latest_loss ?? detail?.loss.at(-1);
  const total = detail?.training?.steps;
  const course = detail?.launched_by === 'cli-course';
  $('run-label').textContent = detail
    ? sizedModelLabel(`${course ? '七級課程 · ' : ''}${detail.name}${detail.stage ? ` · ${detail.stage}-bit` : ''}`, modelParameters(detail))
    : (state.selected ? '讀取實驗中' : '尚未選擇實驗');
  const gate = detail?.course?.gate_tail?.at(-1);
  showNotice('run-spec', course
    ? [modelSpec(detail?.training),
       `七級進度 ${detail?.course?.stages_completed?.length || 0}/${detail?.course?.stages?.length || 7}`,
       gate ? `目前關卡 ${gate.stage}-bit 命中 ${gate.correct}/${gate.required}` +
              (detail?.course?.gate_attempts ? ` · 已嘗試 ${number(detail.course.gate_attempts)} 次` : '') : null,
       detail?.weights_persisted ? null : '提交前不落盤權重'].filter(Boolean).join(' · ')
    : [modelSpec(detail?.training), detail?.initialization?.source_modulus_bits != null
        ? `來源 ${detail.initialization.source_modulus_bits} 位元` : null].filter(Boolean).join(' · '));
  badge($('run-status'), runStatusLabel(detail), detail?.status);
  renderRunLog('training-failure', 'training-log', detail);
  $('step-value').textContent = total ? `${number(detail.step)} / ${number(total)}` : detail ? number(detail.step) : '—';
  $('step-progress').hidden = !total;
  $('step-progress').max = total || 1;
  $('step-progress').value = detail?.step || 0;
  $('classification-loss').textContent = decimal(last?.classification_loss);
  $('numeric-loss').textContent = decimal(chartLoss(last, 'numeric_loss'));
  const controls = trainingActions(detail);
  const actionsVisible = Object.values(controls).some(Boolean);
  $('run-controls').hidden = !state.session?.capabilities?.includes('training_control') || !actionsVisible;
  for (const button of $('run-controls').querySelectorAll('[data-action]')) {
    const action = button.dataset.action;
    button.hidden = !controls[action];
    button.textContent = (course ? courseActionLabels[action] : null) ?? actionLabels[action] ?? button.textContent;
    if (action === 'loop') button.textContent = state.session?.autoresearch?.control === 'stop'
      ? '研究迴路：已排入停止' : '停止研究迴路（跑完這輪）';
    if (action === 'save') button.disabled = !!detail?.save_pending;
  }
  showNotice('run-controls-note', detail && !actionsVisible && !activeRunStatuses.has(detail.status)
    ? (detail.external
        ? '探測輪由 autoresearch 迴路推進：七級課程在提交前不落盤，所以沒有 Checkpoint 可續訓、也沒有模型可測。'
          + '要中斷請用「停止這輪」；要停整個迴路用「停止研究迴路」。'
        : '這個實驗目前沒有可用的控制動作：沒有 Checkpoint 就無法續訓，沒有匯出模型就無法測試。')
    : '');
  if (course) $('model-save-progress').hidden = true;
  else renderSaveProgress(detail);
  renderFinalEvaluation(detail);
  showNotice('saved-progress', detail?.saved_step != null && $('model-save-progress').hidden
    ? `最近匯出模型 · 第 ${number(detail.saved_step)} 步` : '');
  const losses = Object.entries(last?.tasks || {});
  $('task-loss').hidden = !losses.length;
  $('task-loss-rows').replaceChildren(...losses.map(([task, loss]) => {
    const row = node('tr');
    row.append(node('th', tasks[task]), node('td', decimal(loss.classification_loss)),
               node('td', decimal(loss.numeric_loss)));
    return row;
  }));
  renderGpuMonitor();
  const cluster = state.session?.cluster;
  const workers = cluster?.workers || [];
  $('worker-panel').hidden = !workers.length;
  $('worker-rows').replaceChildren(...workers.map((worker) => {
    const row = node('tr');
    row.append(node('th', worker.worker_id), node('td', worker.node_id), node('td', worker.status),
               node('td', number(worker.step)), node('td', decimal(worker.samples_per_second)));
    return row;
  }));
  showNotice('cluster-status', cluster?.offline ? '無法連線至 Orchestrator。' : '');
  const manifest = detail?.dataset?.splits;
  const sizes = manifest && Object.entries(manifest).map(([key, value]) =>
    `${splitNames[key] || key} ${number(value.unique_count)} ${value.relations == null ? '題' : '組關係'}`);
  showNotice('dataset-manifest', sizes ? sizes.join(' ／ ') : '');
  const activity = detail?.activity;
  const messages = [];
  const placement = detail?.memory_placement;
  if (placement?.memory_recovery) {
    const checkpoint = placement.recovery_step ? `從第 ${number(placement.recovery_step)} 步的 Checkpoint 接續` : '從起點重算';
    messages.push(`VRAM 不足，已啟動 RAM 接手 · ${checkpoint}`);
  }
  if (placement?.blocks_per_device) {
    messages.push(Object.entries(placement.blocks_per_device).map(([device, count]) =>
      `${device === 'cpu' ? 'CPU／RAM' : device.toUpperCase()} ${number(count)} 區塊`).join(' ／ '));
    if (placement.activation_offload_active) messages.push('反向傳播暫存使用 RAM');
    if (placement.effective_precision && placement.effective_precision !== detail?.training?.precision) {
      messages.push(`運算精度 ${placement.effective_precision.toUpperCase()}`);
    }
  }
  if (activity?.operation === 'training' && activity.step != null) {
    messages.push(`第 ${number(activity.step)} 步`, evaluationSamples(activity));
  }
  const instruction = {stopping: course ? '已要求停止本輪，提交前不保存權重。' : '已收到停止指令',
    pausing: course ? '暫停期間權重只保留在記憶體，請保持課程程序開啟。' : '已收到暫停指令',
    cancelling: '已收到取消指令'};
  if (instruction[detail?.status]) messages.push(instruction[detail.status]);
  if (detail?.status === 'running' && !total && (!activity || activity.stage === 'training') && $('model-save-progress').hidden) {
    messages.push('不限步數');
  }
  if (detail?.status === 'disconnected') messages.push('目前的 Studio 沒有連到這個訓練程序。已寫入的進度仍可查看。');
  showNotice('training-message', messages.filter(Boolean).join(' · '));
  renderChart();
  renderBenchmark();
  renderShape();
}

function currentChart() {
  const detail = state.detail;
  const chart = detail?.chart;
  const records = detail?.loss || [];
  const pending = !!detail && state.chartKey !== chartRequestKey();
  let start = chart?.first_step ?? records[0]?.step;
  let end = chart?.last_step ?? records.at(-1)?.step;
  if (state.chart === 'range') {
    start = chartOptions.startStep;
    end = chartOptions.endStep;
  } else if (state.chart === 'custom') {
    end = detail?.latest_loss?.step ?? records.at(-1)?.step;
    start = end == null ? null : Math.max(0, end - chartOptions.recentSteps + 1);
  }
  return {chart, start, end, pending, points: records.filter(({step}) => start <= step && step <= end)};
}

function renderChart() {
  const view = currentChart();
  const {chart, start, end, pending, points} = view;
  for (const button of $('chart-range').querySelectorAll('[data-window]')) {
    button.setAttribute('aria-pressed', String(button.dataset.window === state.chart));
    button.disabled = !state.detail;
  }
  const plotted = points.length;
  const scope = state.chart === 'custom' ? `最近 ${number(chartOptions.recentSteps)} 步` : state.chart === 'range' ? '指定區間' : '';
  showNotice('chart-note', start == null || end == null ? '' : [
    scope, `第 ${number(start)}–${number(end)} 步`,
    pending ? '正在載入紀錄' : chart?.legacy_sampled ? `從服務取樣中顯示 ${number(plotted)} 筆`
      : plotted < chart?.shown_points ? `繪製 ${number(plotted)}／${number(chart.shown_points)} 筆紀錄` : `${number(plotted)} 筆紀錄`,
  ].filter(Boolean).join(' · '));
  drawChart(view);
}

function renderShape() {
  const shape = state.detail?.shape;
  const panel = $('shape-panel');
  panel.hidden = !shape;
  if (!shape) { delete panel.dataset.signature; return; }
  $('shape-tag').textContent = [shape.tag, shape.device ? String(shape.device).toUpperCase() : null,
    shape.precision ? shape.precision.toUpperCase() : null].filter(Boolean).join(' · ');
  const params = shape.total_params;
  const compactParams = params >= 1e3 ? `（${compactCount(params, ' ')}）` : '';
  $('shape-params').textContent = `${number(params)} 個參數${compactParams}`;
  const signature = `${shape.tag}|${shape.device}|${shape.precision}|${shape.total_params}`;
  if (panel.dataset.signature === signature) return;
  panel.dataset.signature = signature;
  $('shape-rows').replaceChildren(...shape.rows.map((row) => {
    const tr = node('tr');
    if (row.seg) tr.dataset.seg = row.seg;
    if (row.knob) tr.dataset.knob = row.knob;
    const th = node('th');
    th.scope = 'row';
    th.append(...[node('span', row.name), row.zh && node('span', row.zh, 'zh')].filter(Boolean));
    const td = node('td');
    td.append(...[node('span', row.value), row.note && node('span', row.note, 'note')].filter(Boolean));
    tr.append(th, td);
    return tr;
  }));
  $('shape-diagram').innerHTML = shapeDiagram(shape);
  bindShapeHighlight();
}

function shapeDiagram(shape, prefix = 'shape') {
  const width = 340, pad = 8, gap = 22;
  const showsLoop = shape.segments.some((segment) => segment.loop > 1);
  const flow = width / 2;
  const rail = width + 10;
  const svgWidth = showsLoop ? rail + 21 : width;
  const arrow = (id, className) => `<marker id="${id}" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path class="${className}" d="M0,0 L8,4 L0,8 Z"/></marker>`;
  const nextId = esc(prefix + '-arrow');
  const repeatId = esc(prefix + '-loop-arrow');
  const parts = [`<defs>${arrow(nextId, 'seg-arrow-head')}${showsLoop ? arrow(repeatId, 'seg-loop-head') : ''}</defs>`];
  let y = pad;
  shape.segments.forEach((seg, index) => {
    const repeat = seg.loop > 1;
    const paramsOffset = seg.count > 1 ? 14 : 0;
    const box = 34 + paramsOffset + 15 * (seg.children?.length || 0) + (seg.sub ? 14 : 0)
      + (repeat ? 15 : 0) + (seg.knob_text ? 14 : 0);
    parts.push(`<g class="seg" data-seg="${esc(seg.key)}" data-knobs="${esc((seg.knobs || []).join(' '))}" transform="translate(0 ${y})">`);
    parts.push(`<rect class="seg-box${repeat ? ' looped' : ''}" x="10" y="0" width="${width - 20}" height="${box}" rx="8"/>`);
    parts.push(`<text class="seg-label" x="20" y="16">${esc(seg.label)}</text>`);
    if (seg.params != null) {
      const prefix = seg.count > 1 ? `每塊 ${number(seg.per_block)} ×${seg.count}＝` : '';
      parts.push(`<text class="seg-params" x="${width - 20}" y="${16 + paramsOffset}" text-anchor="end">${prefix}${number(seg.params)}</text>`);
    }
    let cursor = 30 + paramsOffset;
    for (const [label, params] of seg.children || []) {
      parts.push(`<text class="seg-child" x="24" y="${cursor + 4}">· ${esc(label)} — ${number(params)}</text>`);
      cursor += 15;
    }
    if (seg.sub) { parts.push(`<text class="seg-sub" x="20" y="${cursor + 4}">${esc(seg.sub)}</text>`); cursor += 14; }
    if (repeat) {
      parts.push(`<text class="seg-loop" x="20" y="${cursor + 4}">共 ${number(seg.loop)} 輪，共用同一組區塊權重</text>`);
      cursor += 15;
      const exit = box + 8;
      const entry = -10;
      const corner = 7;
      const path = `M ${flow} ${exit} H ${rail - corner} Q ${rail} ${exit} ${rail} ${exit - corner} V ${entry + corner} Q ${rail} ${entry} ${rail - corner} ${entry} H ${flow}`;
      parts.push(`<path class="seg-loopback" d="${path}" marker-end="url(#${repeatId})"><title>尚有循環輪數時，將輸出狀態送回同一組區塊</title></path>`);
      parts.push(`<circle class="seg-loop-head" cx="${flow}" cy="${exit}" r="2.6"/>`);
      parts.push(`<text class="seg-loop" text-anchor="middle" transform="translate(${rail - 5} ${box / 2}) rotate(-90)">下一輪</text>`);
    }
    if (seg.knob_text) { parts.push(`<text class="seg-knob" x="20" y="${cursor + 4}">旋鈕 ${esc(seg.knob_text)}</text>`); cursor += 14; }
    parts.push('</g>');
    y += box;
    if (index < shape.segments.length - 1) {
      parts.push(`<line class="seg-arrow" x1="${flow}" y1="${y + 2}" x2="${flow}" y2="${y + gap - 5}" marker-end="url(#${nextId})"/>`);
      y += gap;
    }
  });
  const label = showsLoop ? '模型結構圖解。Transformer 區塊的輸出沿右側箭頭回到同一組區塊，完成所有輪次後進入最終 RMSNorm。' : '模型結構圖解';
  return `<svg viewBox="0 0 ${svgWidth} ${y + pad}" role="img" aria-label="${label}">${parts.join('')}</svg>`;
}

function bindShapeHighlight() {
  const panel = $('shape-panel');
  const clear = () => panel.querySelectorAll('.seg-hl').forEach((element) => element.classList.remove('seg-hl'));
  const segments = () => [...panel.querySelectorAll('.seg')];
  const rows = () => [...panel.querySelectorAll('#shape-rows tr')];
  for (const tr of rows()) {
    tr.addEventListener('mouseenter', () => {
      clear();
      tr.classList.add('seg-hl');
      const knob = tr.dataset.knob;
      for (const seg of segments()) {
        if (seg.dataset.seg === tr.dataset.seg || (knob && seg.dataset.knobs.split(' ').includes(knob))) seg.classList.add('seg-hl');
      }
    });
    tr.addEventListener('mouseleave', clear);
  }
  for (const seg of segments()) {
    seg.addEventListener('mouseenter', () => {
      clear();
      seg.classList.add('seg-hl');
      const knobs = seg.dataset.knobs.split(' ');
      for (const tr of rows()) {
        if (tr.dataset.seg === seg.dataset.seg || (tr.dataset.knob && knobs.includes(tr.dataset.knob))) tr.classList.add('seg-hl');
      }
    });
    seg.addEventListener('mouseleave', clear);
  }
}

function renderBenchmark() {
  const select = $('benchmark-split');
  const latest = state.detail?.validation_history?.at(-1);
  const adaptive = state.detail?.adaptive_sampling;
  const samplingStatus = $('adaptive-sampling-status');
  samplingStatus.hidden = !adaptive;
  samplingStatus.textContent = adaptive ? `步數 ${number(adaptive.step)} 驗證後的抽樣比例 · ` +
    Object.entries(adaptive.next_mix).map(([name, weight]) => `${tasks[name] || name} ${percent(weight)}`).join(' · ') : '';
  const results = state.detail?.benchmark?.[select.value] || (!state.detail?.benchmark ? latest : null);
  select.disabled = !state.detail?.benchmark;
  $('benchmark-empty').hidden = !!results;
  $('benchmark-table').hidden = !results;
  const rows = $('benchmark-rows');
  rows.replaceChildren();
  renderComparison(select.value);
  if (!results) return;
  for (const [task, title] of Object.entries(tasks)) {
    const score = results.tasks[task];
    if (!score) continue;
    const row = node('tr');
    const exact = score.exact_match === null ? '—' : `${Math.round(score.exact_match * score.numeric_examples)} / ${score.numeric_examples}`;
    const heading = node('th', title);
    heading.scope = 'row';
    row.append(heading, node('td', percent(score.classification_accuracy)), node('td', percent(score.bit_accuracy)),
               node('td', typeof score.exact_match === 'number' ? `${percent(score.exact_match)} (${exact})` : '—'));
    rows.append(row);
  }
  const splitLabel = state.detail?.benchmark ? select.selectedOptions[0].textContent : '驗證集 · 步數 ' + results.step;
  const scope = results.evaluation_scope;
  $('benchmark-note').textContent = scope
    ? `${splitLabel}評測 ${number(scope.relations)}／${number(scope.available_relations)} 筆 ABC 關係。`
    : `${splitLabel}使用 ${results.primes.length} 個質數。完整驗證任務沒有需補全的欄位。`;
}

function renderComparison(split) {
  const selected = $('compare-run');
  const baseline = state.detail;
  const base = baseline?.benchmark?.[split];
  $('compare-panel').hidden = !base || selected.options.length < 2;
  const baselineStep = baseline?.benchmark_step ?? baseline?.step;
  $('compare-baseline').textContent = [modelSpec(baseline?.training), baselineStep ? `${number(baselineStep)} 步` : '']
    .filter(Boolean).join(' · ');
  const alternative = comparison?.id === selected.value ? comparison : null;
  const other = alternative?.benchmark?.[split];
  $('compare-table').hidden = !base || !other;
  if (!base || !other) return;
  const hash = baseline.dataset_sha256;
  const check = hash && alternative.dataset_sha256 ? (hash === alternative.dataset_sha256 ? '資料封存相同' : '資料封存不同') : '資料版本無法確認';
  const formatted = (score) => typeof score?.exact_match === 'number'
    ? `${percent(score.exact_match)} (${number(score.exact_matches ?? Math.round(score.exact_match * score.numeric_examples))}/${number(score.numeric_examples)})` : '—';
  showNotice('compare-note', [modelSpec(alternative.training), `${number(alternative.benchmark_step ?? alternative.step)} 步`, check]
    .filter(Boolean).join(' · '));
  $('compare-rows').replaceChildren(...Object.entries(tasks).filter(([task]) => base.tasks[task] || other.tasks[task]).map(([task, title]) => {
    const row = node('tr');
    const heading = node('th', title);
    heading.scope = 'row';
    row.append(heading, node('td', percent(base.tasks[task]?.classification_accuracy)),
      node('td', percent(other.tasks[task]?.classification_accuracy)), node('td', formatted(base.tasks[task])),
      node('td', formatted(other.tasks[task])));
    return row;
  }));
}

async function loadCheckpoint() {
  const id = ++checkpointRequestId;
  const run = field(resumeForm, 'run').value;
  $('resume-fields').disabled = true;
  $('resume-submit').disabled = true;
  showNotice('resume-error', '');
  showNotice('resume-device-note', '');
  if (!run) {
    showNotice('checkpoint-summary', '');
    return;
  }
  showNotice('checkpoint-summary', '正在讀取 Checkpoint…');
  try {
    const info = await request(`/runs/${encodeURIComponent(run)}/checkpoint`);
    if (id !== checkpointRequestId || !resumeDialog.open) return;
    showNotice('checkpoint-summary', `${number(info.step)} 步已儲存 · ${modelSpec(info.architecture)} · ${info.training.precision.toUpperCase()}`);
    const steps = field(resumeForm, 'steps');
    steps.min = String(info.step + 1);
    steps.value = info.previous_target > info.step ? info.previous_target : '';
    const select = field(resumeForm, 'device');
    const cuda = cudaDevices(state.session.devices);
    const bf16 = info.training.precision === 'bf16';
    const available = !bf16 || (cuda.length && state.session.capabilities?.includes('hybrid_training'))
      ? state.session.devices : cuda;
    resumeForm.dataset.precision = info.training.precision;
    select.replaceChildren(...available.map(deviceOption));
    const deviceIds = info.device.split(',').map((name) => name.trim());
    if (bf16 && cuda.length) select.value = cuda[0].id;
    if ((!bf16 || deviceIds[0] !== 'cpu') && available.some(({id}) => id === deviceIds[0])) select.value = deviceIds[0];
    resumeGpus.setDevices(available, deviceIds, info.blocks_per_device, info.architecture.blocks, info.offload_activations);
    if (available.length && deviceIds.some((id) => !available.some((entry) => entry.id === id))) {
      showNotice('resume-device-note', 'Checkpoint 的部分裝置目前無法使用。請確認本次的運算裝置。');
    }
    if (available.length) {
      $('resume-fields').disabled = false;
      $('resume-submit').disabled = false;
    } else showNotice('resume-error', '找不到可續訓此 Checkpoint 的 CUDA 裝置。');
  } catch (error) {
    if (id !== checkpointRequestId) return;
    showNotice('checkpoint-summary', '');
    showNotice('resume-error', error.message);
  }
}

function openResume(runId = state.selected) {
  const sources = state.session.runs.filter(({can_resume}) => can_resume);
  fillSourceMenu('resume-source', sources.map((run) => checkpointVersion(run, run.id)));
  renderSourceVersions('resume-source', runId);
  resumeDialog.showModal();
  $('resume-source-group').focus();
  loadCheckpoint();
}

function chartLoss(point, key) {
  const value = point?.[key];
  if (!Number.isFinite(value) || value < 0) return null;
  if (key === 'numeric_loss') {
    const tasks = Object.values(point.tasks || {});
    if (tasks.length && tasks.every(({numeric_examples}) => numeric_examples === 0)) return null;
  }
  return value;
}

function drawChart(view = currentChart()) {
  const layout = drawLossPlot($('loss-chart'), view);
  if (!layout) return;
  const empty = $('chart-empty');
  empty.hidden = layout.hasValues;
  if (!empty.hidden) {
    empty.textContent = view.pending ? '正在載入這個步數範圍。'
      : state.detail?.step ? '這個範圍沒有 Loss 紀錄。' : '訓練開始後會顯示 Loss 曲線。';
    $('chart-tooltip').hidden = true;
  }
  chartLayout = layout.points.length ? layout : null;
}

function drawLossPlot(canvas, {points, start, end}) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const series = [['classification_loss', '--blue-curve'], ['numeric_loss', '--green-curve']]
    .map(([key, color]) => ({color, values: points.map((point) => chartLoss(point, key))}));
  const values = series.flatMap(({values}) => values.filter((value) => value !== null));
  const max = Math.max(0.1, ...values);
  const magnitude = 10 ** Math.floor(Math.log10(max / 4));
  const interval = magnitude * [1, 2, 2.5, 5, 10].find((multiplier) => multiplier * magnitude >= max / 4);
  const tickCount = Math.ceil(max / interval);
  const ceiling = tickCount * interval;
  const yLabel = (value) => String(+value.toPrecision(4));
  ctx.font = '11px Consolas, monospace';
  const margins = {left: Math.max(38, Math.ceil(ctx.measureText(yLabel(ceiling)).width) + 12),
    right: 17, top: 15, bottom: 32};
  const plotWidth = Math.max(1, width - margins.left - margins.right);
  const plotHeight = Math.max(1, height - margins.top - margins.bottom);
  const span = end - start;
  const x = (step) => margins.left + (span ? (step - start) / span : 0.5) * plotWidth;
  const y = (value) => margins.top + (1 - value / ceiling) * plotHeight;
  const colors = getComputedStyle(canvas);
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.lineWidth = 1;
  for (let i = 0; i <= tickCount; i += 1) {
    const value = interval * i;
    const position = y(value);
    ctx.strokeStyle = i ? '#e4ebe3' : '#c8d4c9';
    ctx.beginPath(); ctx.moveTo(margins.left, position); ctx.lineTo(width - margins.right, position); ctx.stroke();
    if (values.length) {
      ctx.fillStyle = '#5d6b62';
      ctx.fillText(yLabel(value), margins.left - 8, position);
    }
  }
  const layout = {points, x, width, hasValues: values.length > 0};
  if (start == null || end == null) return layout;
  const steps = Math.max(1, Math.min(4, Math.floor(plotWidth / Math.max(60, ctx.measureText(number(end)).width + 10))));
  const ticks = [...new Set(Array.from({length: steps + 1}, (_, index) => Math.round(start + span * index / steps)))];
  ctx.fillStyle = '#5d6b62';
  for (const [index, step] of ticks.entries()) {
    ctx.textAlign = ticks.length === 1 ? 'center' : index === 0 ? 'left' : index === ticks.length - 1 ? 'right' : 'center';
    ctx.fillText(number(step), x(step), height - 15);
  }
  ctx.strokeStyle = '#c8d4c9';
  for (const step of ticks) {
    const position = x(step);
    ctx.beginPath(); ctx.moveTo(position, margins.top + plotHeight); ctx.lineTo(position, margins.top + plotHeight + 4); ctx.stroke();
  }
  for (const {values: line, color} of series) {
    const lineColor = colors.getPropertyValue(color).trim();
    ctx.fillStyle = lineColor;
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    line.forEach((value, index) => {
      if (value === null) return;
      const px = x(points[index].step);
      if (!index || line[index - 1] === null) ctx.moveTo(px, y(value));
      else ctx.lineTo(px, y(value));
    });
    ctx.stroke();
    line.forEach((value, index) => {
      const isolated = (line[index - 1] ?? null) === null && (line[index + 1] ?? null) === null;
      if (value === null || (!isolated && points.length > 80)) return;
      ctx.beginPath();
      ctx.arc(x(points[index].step), y(value), 2.2, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
  return layout;
}

function updateOperands() {
  const known = operands[$('test-task').value];
  for (const key of ['a', 'b', 'c']) {
    const input = field(testing, key);
    input.disabled = !known.includes(key);
    input.required = !input.disabled;
    input.toggleAttribute('pattern', !input.disabled);
    if (!input.disabled) input.pattern = '-?[0-9]+';
  }
}

function renderResult(result, name) {
  $('result-model').textContent = name;
  $('result-empty').hidden = true;
  $('result-content').hidden = false;
  $('result-equation').textContent = `${result.a ?? '?'} × ${result.b ?? '?'} = ${result.c ?? '?'}`;
  const tone = result.status === 'RSA' ? 'good' : result.status === 'not RSA' ? 'bad' : 'pending';
  const statusLabels = {not_solved: '未解出', unsupported: '超出容量', 'not RSA': '不符合 RSA'};
  badge($('result-status'), statusLabels[result.status] ?? result.status, tone);
  const messages = {
    invalid_factor: '已驗證，輸入的因數不是質數。', equal_factors: '已驗證，兩個因數相同。',
    product_mismatch: '已驗證，A × B 不等於 C。', invalid_product: '已驗證，C 不符合兩個不同質數相乘的條件。',
    invalid_product_for_factor: '已驗證，已知因數與 C 無法組成合法關係。',
    candidate_failed_verification: '模型沒有提出可通過整數驗證的答案。',
    capacity_exceeded: '輸入數字超出此模型的位元容量。',
  };
  $('result-message').textContent = messages[result.reason] || (result.verification_level === 'probable_prime'
    ? '乘積核對通過，因數通過可能質數檢驗。' : result.verified ? '已通過整數驗證。' : '尚未通過整數驗證。');
  $('raw-prediction').textContent = result.model_prediction ?? '未執行';
  const evidence = {unknown: '尚未驗證', exact: '精確驗證', probable_prime: '可能質數檢驗',
    verifier: '整數驗證器', neural_model: '模型輸出'};
  $('verification-evidence').textContent = [result.verification_level, result.answer_source]
    .filter(Boolean).map((key) => evidence[key] ?? key).join(' · ');
  $('execution-time').textContent = decimal(result.model_ms) + ' / ' + decimal(result.verification_ms) + ' ms';
}

function renderInspection(details) {
  $('inspection').hidden = !details;
  currentSnapshot = details?.snapshot;
  $('download-snapshot').hidden = !currentSnapshot;
  const table = $('inspection-rows');
  table.replaceChildren();
  for (const loop of details?.states || []) {
    const row = node('tr');
    row.append(node('td', number(loop.loop)), node('td', decimal(loop.rms)), node('td', decimal(loop.delta_rms)),
               node('td', loop.model_prediction ?? '—'),
               node('td', loop.candidate ? Object.values(loop.candidate).join('、') : '—'));
    table.append(row);
  }
}

function resetResult() {
  ++testId;
  state.testing = false;
  $('test-button').disabled = !$('model-select').value;
  $('result-model').textContent = '等待測試';
  $('result-empty').hidden = false;
  $('result-content').hidden = true;
  showNotice('test-error', '');
  badge($('result-status'), '待命');
}

const branchNames = {control: '延續對照', 'lower-lr': '降低學習率', 'higher-lr': '提高學習率',
  'more-replay': '增加複習', 'less-replay': '減少複習', 'more-numeric-loss': '提高數值 Loss 權重',
  'less-numeric-loss': '降低數值 Loss 權重', 'grow-width': '增加寬度', 'grow-depth': '增加區塊',
  'grow-loops': '增加循環', 'grow-ffn': '增加 FFN 通道', 'grow-stack': '複製末端區塊', 'grow-heads': '增加注意力頭',
  'grow-learned-ffn': '學習式 FFN 擴張',
  'grow-ligo': 'LiGO 深度與寬度擴張',
  'grow-experts': '新增 FFN 專家', 'prune-experts': '剪除 FFN 專家',
  'grow-lossless': '無損非整倍數擴張', 'grow-random': '新增隨機區塊', 'prune-loops': '減少循環',
  'prune-depth': '剪除區塊', 'prune-width': '裁減寬度', 'prune-ffn': '剪除 FFN 通道', 'prune-heads': '剪除注意力頭'};
const shapeStrategyExamples = {
  'grow-random': [{blocks: 4}, '在堆疊末端加入隨機初始化的區塊，沿用前面區塊的權重，再一起訓練。'],
  'grow-width': [{hidden: 64, heads: 8, attention_hidden: 64, ffn_hidden: 256}, '沿殘差寬度複製表示，並延伸嵌入、各區塊和輸出層。'],
  'grow-depth': [{blocks: 4}, '在最後一個區塊後插入新區塊，將新區塊的殘差輸出初始化為零。'],
  'grow-loops': [{loops: 3}, '把同一組區塊再執行一次。新循環的閘門從零開始，訓練時逐步調整。'],
  'grow-ffn': [{ffn_hidden: 256}, '在每個區塊的 FFN 內複製通道，並縮放輸出投影以繼承原本的輸出。'],
  'grow-stack': [{blocks: 4}, '複製末端區塊的權重，將副本接到區塊堆疊的末端。'],
  'grow-heads': [{heads: 8, attention_hidden: 64}, '在每個注意力層複製完整的頭，擴大 Q、K、V 和輸出投影。'],
  'grow-learned-ffn': [{ffn_hidden: 256}, '在各區塊加入 FFN 通道，並用校準訓練題學習新增通道的初始權重。'],
  'grow-ligo': [{blocks: 4, hidden: 64, heads: 8, attention_hidden: 64, ffn_hidden: 256}, '用校準訓練題學習來源權重到新寬度及深度的低秩映射。'],
  'grow-experts': [{experts: 2}, '在各區塊加入 FFN 專家。路由器替每個 token 選擇一個專家執行。'],
  'grow-lossless': [{blocks: 4, hidden: 48, heads: 5, attention_hidden: 40, ffn_hidden: 192}, '擴展部分通道、注意力頭或末端區塊，再以輸出差異檢查權重移植。'],
  'prune-depth': [{blocks: 2}, '校準時逐一停用區塊再比較，移除選定區塊。一般剪枝移除末端區塊。'],
  'prune-width': [{hidden: 16, heads: 2, attention_hidden: 16, ffn_hidden: 64}, '縮小各區塊共同的殘差寬度。校準時依殘差活化值和輸出權重挑選保留通道。'],
  'prune-ffn': [{ffn_hidden: 64}, '在每個區塊裡依活化值與輸出權重評估貢獻，縮減 FFN 通道。'],
  'prune-heads': [{heads: 2, attention_hidden: 16}, '以完整的注意力頭為單位選擇保留項目，並收縮 Q、K、V 和輸出投影。'],
  'prune-experts': [{experts: 1}, '逐一停用各區塊的專家做校準，再剪除每區塊選定的專家。'],
  'prune-loops': [{loops: 1}, '移除最後一次循環，減少同一組區塊的執行次數。'],
};

function shapeChangeDiagram(before, after, strategy, selected = {}, preview = false) {
  const figure = node('figure', null, 'shape-change-diagram');
  const explanation = shapeStrategyExamples[strategy]?.[1];
  if (explanation) figure.append(node('figcaption', preview ? `示意 · ${explanation}` : explanation));
  if (!before || !after) {
    figure.append(node('p', '這筆分支沒有完整的調整前後形狀。'));
    return figure;
  }
  const axes = [
    ['獨立區塊', before.blocks, after.blocks, 'blocks'],
    ['循環次數', before.loops, after.loops, 'loops'],
    ['模型寬度', before.hidden, after.hidden],
    ['注意力頭數', before.kind === 'mlp' ? null : before.heads, after.kind === 'mlp' ? null : after.heads],
    ['注意力寬度', before.kind === 'mlp' ? null : before.attention_hidden ?? before.hidden,
      after.kind === 'mlp' ? null : after.attention_hidden ?? after.hidden],
    ['FFN 通道', before.ffn_hidden ?? 4 * before.hidden, after.ffn_hidden ?? 4 * after.hidden],
    ['每區塊 FFN 專家', before.experts ?? 1, after.experts ?? 1],
  ].filter(([, origin, target]) => origin != null && target != null && origin !== target);
  if (!axes.length) {
    figure.append(node('p', '維持原模型形狀。'));
    return figure;
  }
  const labels = node('div', null, 'shape-diagram-pair');
  labels.append(node('span', '調整前'), node('span', '調整後'));
  figure.append(labels);
  for (const [label, oldSize, newSize, axis] of axes) {
    const compare = node('div', null, 'shape-diagram-pair');
    const maximum = Math.max(oldSize, newSize);
    const shared = Math.min(oldSize, newSize);
    const changed = Math.abs(oldSize - newSize);
    const change = newSize > oldSize ? 'added' : 'removed';
    const removedBlock = selected.removed_block ?? oldSize - 1;
    for (const [size, previous] of [[oldSize, true], [newSize, false]]) {
      const side = node('div', null, 'shape-diagram-value');
      const highlight = size === maximum;
      side.append(node('strong', `${number(size)}${highlight ? ` · ${change === 'added' ? '新增' : '移除'} ${number(changed)}` : ''}`));
      if (axis === 'blocks') {
        const slots = node('div', null, 'shape-diagram-slots');
        const trim = change === 'removed';
        const ids = Array.from({length: previous || trim ? oldSize : newSize}, (_, index) => index)
          .filter((index) => previous || !trim || index !== removedBlock);
        const focus = trim ? removedBlock : oldSize;
        for (const [position, index] of ids.entries()) {
          if (ids.length > 5 && position !== 0 && position !== ids.length - 1 && Math.abs(index - focus) > 1) {
            if (slots.lastElementChild?.textContent !== '…') slots.append(node('span', '…'));
            continue;
          }
          const added = index >= oldSize;
          const text = added && strategy === 'grow-stack' ? `複製區塊 ${oldSize}` : `區塊 ${index + 1}`;
          const slot = node('span', text);
          if (added || (trim && previous && index === removedBlock)) slot.dataset.change = change;
          slots.append(slot);
        }
        side.append(slots);
      } else {
        const bar = node('div', null, 'shape-diagram-bar');
        bar.setAttribute('aria-hidden', 'true');
        const retained = node('span');
        retained.style.width = `${100 * shared / maximum}%`;
        bar.append(retained);
        if (highlight) {
          const delta = node('span');
          delta.dataset.change = change;
          delta.style.width = `${100 * changed / maximum}%`;
          bar.append(delta);
        }
        side.append(bar);
        if (axis === 'loops') side.append(node('span', `↶ 重用同一組區塊 ${size} 次`));
      }
      compare.append(side);
    }
    figure.append(node('div', label, 'shape-diagram-axis'), compare);
  }
  if (selected.removed_block != null) figure.append(node('span', `剪除位置 · 原區塊 ${selected.removed_block + 1}`));
  if (selected.removed_experts?.length) {
    const removed = selected.removed_experts.map((index, block) => `區塊 ${block + 1}／專家 ${index + 1}`);
    figure.append(node('span', `剪除位置 · ${removed.join('、')}`));
  }
  return figure;
}

function renderAdaptiveStrategyExample() {
  const strategy = $('adaptive-strategy-preview').value;
  const example = shapeStrategyExamples[strategy];
  if (!example) return;
  const before = {kind: 'looped', blocks: 3, hidden: 32, heads: 4, loops: 2, experts: 1};
  if (strategy === 'prune-experts') before.experts = 2;
  $('adaptive-strategy-diagram').replaceChildren(shapeChangeDiagram(before, {...before, ...example[0]}, strategy,
    strategy === 'prune-depth' ? {removed_block: 1} : {}, true));
}

function updateAdaptiveShapeStrategies(branches, growth, pruning, calibrated, kind) {
  const catalog = state.session?.adaptive_shape_strategies || [];
  const panel = $('adaptive-strategies');
  const preview = $('adaptive-strategy-preview');
  const options = $('adaptive-strategy-options');
  const filter = field(adaptiveForm, 'filter_shape_strategies');
  panel.hidden = !catalog.length;
  filter.disabled = !catalog.length || !branches || (growth.disabled && pruning.disabled) || (!growth.checked && !pruning.checked);
  $('adaptive-strategy-filter-option').hidden = filter.disabled;
  const picking = !filter.disabled && filter.checked;
  options.hidden = !picking;
  const signature = JSON.stringify(catalog);
  if (options.dataset.catalog !== signature) {
    options.dataset.catalog = signature;
    options.replaceChildren();
    preview.replaceChildren();
    for (const [direction, label] of [['grow', '擴大'], ['prune', '剪枝']]) {
      const entries = catalog.filter(({id}) => id.startsWith(direction + '-'));
      const previewGroup = node('optgroup');
      previewGroup.label = label;
      const box = node('div');
      const list = node('div', null, 'shape-method-groups');
      for (const group of new Set(entries.map(({group, id}) => group || id))) {
        const variants = entries.filter((entry) => (entry.group || entry.id) === group);
        const section = variants.length > 1 ? node('details') : list;
        if (section !== list) {
          section.append(node('summary', group));
          list.append(section);
        }
        for (const {id} of variants) {
          const variant = branchNames[id] || id;
          const title = direction === 'grow' && group !== id ? `${group} · ${variant}` : variant;
          previewGroup.append(new Option(title, id));
          const choice = node('label');
          const input = node('input');
          input.type = 'checkbox';
          input.name = 'shape_strategy';
          input.value = id;
          choice.append(input, node('span', section === list ? title : variant));
          section.append(choice);
        }
      }
      preview.append(previewGroup);
      box.append(node('strong', label), list);
      options.append(box);
    }
    renderAdaptiveStrategyExample();
  }
  study.shapeStrategies = [];
  for (const {id, method} of catalog) {
    const input = options.querySelector(`[value="${id}"]`);
    const direction = id.startsWith('grow-') ? growth : pruning;
    const operator = ['ffn', 'ligo'].includes(method);
    const unsupported = kind === 'mlp' && ['grow-heads', 'grow-experts', 'prune-heads', 'prune-experts',
      'grow-lossless', 'grow-ligo'].includes(id);
    const blocked = unsupported || ((id === 'grow-loops' || id === 'prune-loops') && kind !== 'looped') || direction.disabled || !direction.checked
      || (method !== 'basic' && !calibrated)
      || (operator && (field(adaptiveForm, 'operator_mode').value !== method || !Number(field(adaptiveForm, 'operator_steps').value)))
      || (method === 'experts' && Number(field(adaptiveForm, 'max_experts').value) < 2)
      || (method === 'lossless' && !field(adaptiveForm, 'lossless_expansion').checked);
    input.disabled = !picking || blocked;
    if (!input.disabled && input.checked) study.shapeStrategies.push(id);
  }
  const error = picking && !study.shapeStrategies.length ? '請至少勾選一項目前可用的策略。' : '';
  filter.setCustomValidity(error);
  showNotice('adaptive-strategy-filter-help', !picking ? '' :
    [error, '研究會優先試勾選且符合目前形狀的策略，再依目標驗證集決定是否採用。部分策略需開啟校準或相應的成長設定。'].filter(Boolean).join(' '));
}

const branchStatuses = {selected: '採用', outscored: '通過，未採用', rejected: '拒絕', failed: '執行失敗'};
const adaptiveShapeSignals = {before_growth_patience: '擴大須達設定的停滯輪數', unstable_gradients: '優先調整不穩定的梯度',
  validation_target_met: '驗證集已達目標', waiting_for_calibration: '等候校準紀錄', missing_numeric_calibration: '校準題缺少數值答案',
  training_validation_gap: '訓練集表現高於驗證集，暫緩擴大', low_calibration_loss: '校準 Loss 低，暫緩擴大',
  capacity_candidate: '訓練與驗證仍有誤差，可比較擴大分支'};
const adaptiveAdvancedFields = ['calibration_samples', 'max_ffn_hidden', 'distill_weight',
  'distill_temperature', 'resource_penalty', 'operator_steps', 'max_experts'];
const adaptiveShapeFields = ['hidden', 'heads', 'attention_hidden', 'blocks', 'ffn_hidden', 'loops', 'experts'];
const adaptiveBranchPhases = {queued: '排隊中', waiting_ram: '等待 CPU／RAM', initializing: '準備模型', profiling: '校準與權重移植', training: '更新權重',
  evaluating: '驗證與診斷', saving: '保存分支', evaluated: '已驗證'};
const activeAdaptivePhases = new Set(['waiting_ram', 'initializing', 'profiling', 'training', 'evaluating', 'saving']);
const studyArms = {A: '固定隨機', B: '固定課程', C: '自適應課程', D: '自適應課程與模型調整'};
const stagedArms = {A: '固定 FFN', B: '逐步擴大', C: '大型起步後剪枝', D: '逐步擴大後剪枝'};
const lessonActions = {HOLD: '維持難度', PROMOTE: '進階', REPLAY: '複習', REMEDIATE: '退回補強',
  SCHEDULE: '照表調整'};

function syncAdaptiveDevices(devices) {
  const group = $('adaptive-devices');
  const inventory = JSON.stringify(devices.map(deviceLabel));
  if (group.dataset.inventory === inventory) return false;
  const previous = [...group.querySelectorAll('input')];
  const selected = new Set(previous.filter((input) => input.checked).map((input) => input.value));
  const useCpu = !previous.length || (selected.size > 0 && !devices.some(({id}) => selected.has(id)));
  const focused = group.contains(document.activeElement) ? document.activeElement.value : null;
  group.replaceChildren(...devices.map((card) => {
    const choice = deviceCheckbox(card, useCpu ? card.id === 'cpu' : selected.has(card.id));
    choice.firstElementChild.name = 'device';
    return choice;
  }));
  group.dataset.inventory = inventory;
  if (focused) [...group.querySelectorAll('input')].find((input) => input.value === focused)?.focus();
  return true;
}

function configureAdaptive(session) {
  syncAdaptiveDevices(session.devices);
  if (session.capabilities?.includes('adaptive_training_parameters')) {
    const precision = field(adaptiveForm, 'precision');
    const selected = precision.value;
    precision.replaceChildren(...session.precisions.map((value) =>
      new Option(value === 'bf16' ? 'BF16（CUDA）' : value.toUpperCase(), value)));
    precision.value = selected;
  }
  $('adaptive-fields').disabled = !session.capabilities?.includes('adaptive_v1');
  $('training-workflow-option').hidden = !session.capabilities?.includes('adaptive_v1');
  updateAdaptiveSettings();
}

function renderAdaptiveShapeEditor(base, source, available, staged) {
  const toggle = field(adaptiveForm, 'manual_model_shape');
  const preserve = field(adaptiveForm, 'preserve_source_weights').checked;
  toggle.disabled = !available || preserve;
  $('adaptive-manual-shape-option').hidden = !available;
  const editing = !toggle.disabled && toggle.checked;
  $('adaptive-manual-shape-fields').hidden = !editing;
  showNotice('adaptive-manual-shape-help', !available ? '' : preserve ? '啟用保留來源權重時，起始形狀固定。'
    : editing ? '以這個形狀開始研究。CTX 由評測資料集的容量決定。' : '');

  const shape = base?.architecture;
  const values = {};
  let invalid = false;
  const sizes = shape ? {attention_hidden: shape.attention_hidden ?? shape.hidden,
    ffn_hidden: shape.ffn_hidden ?? 4 * shape.hidden, experts: shape.experts ?? 1} : {};
  const sourceKey = JSON.stringify(shape);
  for (const name of adaptiveShapeFields) {
    const input = field(adaptiveForm, `shape_${name}`);
    const applicable = name === 'loops' ? shape?.kind === 'looped'
      : !['heads', 'attention_hidden', 'experts'].includes(name) || shape?.kind !== 'mlp';
    input.closest('label').hidden = !applicable;
    input.disabled = !editing || !applicable;
    input.setCustomValidity('');
    if (study.shapeEditorBase !== sourceKey) input.value = sizes[name] ?? shape?.[name] ?? '';
    if (!input.disabled) {
      values[name] = input.valueAsNumber;
      invalid ||= !input.validity.valid;
    }
  }
  study.shapeEditorBase = sourceKey;

  const invalidHeads = editing && !invalid && shape.kind !== 'mlp' && values.attention_hidden % values.heads !== 0;
  const error = invalidHeads ? '注意力寬度必須能被注意力頭數整除。' : '';
  field(adaptiveForm, 'shape_attention_hidden').setCustomValidity(error);
  showNotice('adaptive-manual-shape-error', error);
  study.manualShape = editing && !invalid && !invalidHeads ? values : null;

  const targetBits = adaptiveEvaluationBits();
  const incompatible = shape?.kind === 'mlp' && targetBits !== 16;
  let note = source && !shape ? study.sourceShapeNote : '';
  let model = base;
  if (editing) {
    note = source ? '沿用形狀重疊的權重，新增部分會先初始化。' : '';
    const architecture = {...shape, ...values, modulus_bits: targetBits,
      loop_gate_indices: (shape.loop_gate_indices || []).filter((index) => index < (values.loops ?? shape.loops))};
    model = study.manualShape ? {architecture} : null;
  } else if (source && source !== 'resume' && shape && shape.modulus_bits !== targetBits && !staged) {
    note = `新研究會沿用這個版本的權重，並將模數容量從 RSA-${shape.modulus_bits} 調整至 RSA-${targetBits}。`;
  }
  if (incompatible && source !== 'resume') note = `RSA-${targetBits} 評測需要 Transformer，請改選 Transformer 版本。`;

  $('adaptive-source-shape').hidden = !source && !editing;
  const signature = JSON.stringify([model, note, editing]);
  if (study.sourceShapeSignature !== signature) {
    study.sourceShapeSignature = signature;
    renderAdaptiveShape('adaptive-source-shape', model, note, editing);
  }
}

function updateAdaptiveSettings() {
  const mode = field(adaptiveForm, 'mode').value;
  const branches = ['evolving', 'comparison'].includes(mode);
  const staged = mode === 'shape-comparison';
  const comparison = staged || mode === 'comparison';
  const speed = field(adaptiveForm, 'tune_throughput');
  const supportsSpeed = state.session?.capabilities.includes('adaptive_throughput_tuning');
  $('adaptive-throughput-option').hidden = !supportsSpeed;
  speed.disabled = !supportsSpeed || comparison;
  const tuned = !speed.disabled && speed.checked;
  $('adaptive-throughput-limit').hidden = field(adaptiveForm, 'throughput_parameter_limit').disabled = !tuned;
  showNotice('adaptive-throughput-help', !supportsSpeed ? '' : comparison ? 'A／B／C／D 比較使用固定的更新預算。'
    : tuned ? '依實測調整批次，縮減同輪候選數。每分支最多增加至原步數的 3 倍，模型形狀變動後重新測速。' : '');
  const [source] = pickSource('adaptive-source');
  const base = source ? study.sourceModel : {architecture: state.session?.adaptive_default_architecture};
  const canEdit = !!base?.architecture && source !== 'resume' && !staged && !sourceVersionPending('adaptive-source')
    && state.session?.capabilities.includes('adaptive_manual_shape');
  const preserve = field(adaptiveForm, 'preserve_source_weights');
  const showPreserve = !!source && source !== 'resume' && !staged
    && state.session?.capabilities.includes('adaptive_preserve_source_weights');
  const sourceBits = study.sourceModel?.architecture?.modulus_bits;
  const manual = canEdit && field(adaptiveForm, 'manual_model_shape').checked;
  $('adaptive-preserve-source-option').hidden = !showPreserve;
  preserve.disabled = !showPreserve || manual || study.sourceModel?.architecture?.kind === 'mlp'
    || !(sourceBits < adaptiveEvaluationBits());
  if (preserve.disabled) preserve.checked = false;
  showNotice('adaptive-preserve-source-help', !showPreserve ? '' : !sourceBits ? '等候載入來源模型的容量。'
    : manual ? '取消手動修改模型形狀後，可設定保留來源權重。'
    : preserve.disabled ? '選擇比來源模型更大的評測容量，即可保留來源權重並訓練新增列。'
    : '凍結沿用的權重，只訓練新增的位置與位寬嵌入列。勾選後固定模型形狀。');
  renderAdaptiveShapeEditor(base, source, canEdit, staged);
  const supportsShapeSearch = state.session?.capabilities?.includes('adaptive_shape_search');
  const growth = field(adaptiveForm, 'allow_growth');
  const pruning = field(adaptiveForm, 'allow_pruning');
  growth.disabled = pruning.disabled = preserve.checked || !branches || !supportsShapeSearch;
  const supportsAdvanced = state.session?.capabilities?.includes('adaptive_advanced_shapes');
  const stagedOption = field(adaptiveForm, 'mode').querySelector('[value="shape-comparison"]');
  stagedOption.hidden = stagedOption.disabled = !supportsAdvanced;
  const advanced = field(adaptiveForm, 'advanced_shape_search');
  $('adaptive-advanced-option').hidden = !supportsAdvanced;
  advanced.disabled = preserve.checked || !supportsAdvanced || !branches || (!growth.checked && !pruning.checked);
  const showAdvanced = staged || (!advanced.disabled && advanced.checked);
  $('adaptive-advanced-fields').hidden = !showAdvanced;
  for (const name of adaptiveAdvancedFields) field(adaptiveForm, name).disabled = !showAdvanced;
  $('adaptive-staged-ffn').hidden = field(adaptiveForm, 'staged_ffn_hidden').disabled = !staged;
  $('adaptive-resource-penalty').hidden = field(adaptiveForm, 'resource_penalty').disabled = staged || !showAdvanced;
  $('adaptive-operator-steps').hidden = field(adaptiveForm, 'operator_steps').disabled = staged || !showAdvanced || !growth.checked;
  const supportsLigo = state.session?.capabilities?.includes('adaptive_ligo');
  $('adaptive-operator-mode').hidden = field(adaptiveForm, 'operator_mode').disabled = !supportsLigo ||
    field(adaptiveForm, 'operator_steps').disabled || Number(field(adaptiveForm, 'operator_steps').value) <= 0;
  const expertSettings = state.session?.capabilities?.includes('adaptive_sparse_experts');
  $('adaptive-max-experts').hidden = field(adaptiveForm, 'max_experts').disabled =
    !expertSettings || staged || !showAdvanced || !growth.checked;
  const lossless = state.session?.capabilities?.includes('adaptive_lossless_expansion');
  $('adaptive-lossless-expansion').hidden = field(adaptiveForm, 'lossless_expansion').disabled =
    !lossless || staged || !showAdvanced || !growth.checked;
  updateAdaptiveShapeStrategies(branches, growth, pruning, showAdvanced, base?.architecture?.kind);
  const cudaCount = cudaDevices(state.session?.devices || []).length;
  const adaptivePrecision = field(adaptiveForm, 'precision');
  const bf16 = adaptivePrecision.querySelector('[value="bf16"]');
  if (bf16) {
    bf16.disabled = !adaptiveForm.querySelector('[name="device"][value^="cuda:"]:checked');
    if (bf16.disabled && adaptivePrecision.value === 'bf16') adaptivePrecision.value = 'fp32';
  }
  $('adaptive-device-label').textContent = !cudaCount ? '運算裝置 · 目前只偵測到 CPU。'
    : staged ? '四組依序使用第一個選定裝置，以便比較耗時。'
      : '運算裝置 · 可同時選多張 CUDA 卡分跑候選。';
  field(adaptiveForm, 'population').disabled = !branches;
  const hasTrainingParameters = state.session?.capabilities.includes('adaptive_training_parameters');
  const rounds = field(adaptiveForm, 'rounds');
  rounds.min = staged ? '5' : '1';
  rounds.required = comparison || !hasTrainingParameters;
  $('adaptive-round-limit-help').textContent = rounds.required ? '這個模式需要指定輪數。' : '留空為不限輪數。';
  const stepLimit = field(adaptiveForm, 'max_steps');
  stepLimit.disabled = comparison || !hasTrainingParameters;
  stepLimit.closest('label').hidden = stepLimit.disabled;
  for (const name of ['learning_rate', 'validation_every', 'accumulation_steps', 'batch_size']) {
    const input = field(adaptiveForm, name);
    input.disabled = !hasTrainingParameters;
    input.closest('label').hidden = !hasTrainingParameters;
  }
  field(adaptiveForm, 'growth_patience').disabled = !!study.shapeStrategies?.length || preserve.checked || !branches || (supportsShapeSearch && !growth.checked &&
    (showAdvanced || !pruning.checked));
  showNotice('adaptive-shape-search-note', staged ? '四組以新模型開始，至少五輪，同步數、同資料、同最終 FFN 尺寸。'
    : preserve.checked ? '保留來源權重時固定模型形狀。'
    : !branches ? '訓練期間維持設定的起始形狀。'
    : !supportsShapeSearch ? '擴大與剪枝選項需重新啟動 Studio 才能編輯。'
      : showAdvanced ? '用訓練題校準剪枝及蒸餾。分支須通過目標驗證集門檻，再比較完全正確率與資源成本。'
        : pruning.checked ? '剪枝會試驗較少的區塊或較小的寬度，並以目標驗證集決定是否採用。' : '');
  const perRound = Number(field(adaptiveForm, 'steps_per_round').value)
    * (branches ? Number(field(adaptiveForm, 'population').value) : 1);
  const upper = stepLimit.disabled || stepLimit.value === '' ? Infinity : Number(stepLimit.value);
  const total = Math.min(upper, rounds.value === '' ? Infinity : Number(rounds.value) * perRound);
  const totalText = Number.isFinite(total) ? number(total) : '不限';
  $('adaptive-budget-label').textContent = tuned ? '基準更新步數' : comparison ? '每組規劃更新步數' : '規劃更新步數';
  $('adaptive-budget').textContent = tuned ? `${totalText} · 依測速調整` : totalText;
  updateAdaptiveControls();
}

function updateAdaptiveControls() {
  const session = state.session;
  const running = legacyStudioBusy() || (!session?.capabilities?.includes('parallel_studio_jobs')
    && liveStudyStatuses.includes(study.detail?.status));
  const pending = sourceVersionPending('adaptive-source');
  $('adaptive-start').disabled = !session?.capabilities?.includes('adaptive_v1') || !!running || study.pending || pending;
  const [source] = pickSource('adaptive-source');
  $('adaptive-start').textContent = study.pending ? '處理中…' : running ? '有研究或訓練執行中'
    : pending ? '請先選擇版本' : source === 'resume' ? '續跑選定研究' : source ? '從選定權重啟動研究' : '啟動研究';
  $('adaptive-pause').hidden = study.detail?.status !== 'running';
  $('adaptive-pause').disabled = study.pending;
  $('adaptive-finish').hidden = study.detail?.status !== 'running' ||
    !session?.capabilities?.includes('adaptive_training_parameters') ||
    ['comparison', 'shape-comparison'].includes(study.detail?.settings.mode);
  $('adaptive-finish').disabled = study.pending;
  $('adaptive-resume').hidden = !['paused', 'failed', 'disconnected'].includes(study.detail?.status);
  $('adaptive-resume').disabled = !!running || study.pending || !!study.detail?.checkpoint_missing;
}

function syncAdaptiveSource() {
  const [kind, id] = pickSource('adaptive-source');
  study.sourceModel = null;
  study.sourceShapeNote = id ? '正在讀取所選版本的模型形狀…' : '';
  study.shapeEditorBase = null;
  field(adaptiveForm, 'manual_model_shape').checked = false;
  const resume = kind === 'resume';
  $('adaptive-new-settings').hidden = resume;
  $('adaptive-start').formNoValidate = resume;
  showNotice('adaptive-source-note', resume ? '沿用選定研究的設定、權重與訓練狀態。'
    : kind ? '以選定權重建立新研究，更新步數從 0 開始。' : '');
  updateAdaptiveSettings();
  void loadAdaptiveSourceShape(kind, id);
}

let adaptiveSourceShapeRequest = 0;

async function loadAdaptiveSourceShape(kind, id) {
  const requestId = ++adaptiveSourceShapeRequest;
  if (!id) return;
  try {
    let model;
    if (kind === 'model') {
      model = state.session?.models.find((entry) => entry.id === id);
    } else if (kind === 'run') {
      model = await request(`/runs/${encodeURIComponent(id)}/checkpoint`);
    } else {
      const path = `/adaptive/${encodeURIComponent(id)}`;
      const detail = await request(path);
      if (requestId !== adaptiveSourceShapeRequest) return;
      if (Object.hasOwn(detail, 'current_model')) model = detail.current_model;
      else {
        const origin = await fetchLegacyAdaptiveCheckpoint(detail, path);
        model = legacyAdaptiveModel(detail) || legacyAdaptiveModel({...origin, checkpoint: detail.checkpoint});
      }
    }
    if (requestId === adaptiveSourceShapeRequest) {
      study.sourceModel = model;
      study.sourceShapeNote = model?.architecture ? '' : '這個版本目前沒有可讀取的模型形狀。';
      updateAdaptiveSettings();
    }
  } catch (error) {
    if (requestId === adaptiveSourceShapeRequest) {
      study.sourceModel = null;
      study.sourceShapeNote = error.message;
      updateAdaptiveSettings();
    }
  }
}

function updateAdaptiveSources(studies) {
  study.sources = studies;
  const {models, runs, capabilities} = state.session;
  const supportsWeights = capabilities.includes('adaptive_weight_sources');
  const canTransfer = capabilities.includes('adaptive_capacity_transfer');
  const bits = adaptiveEvaluationBits();
  const sources = [];
  if (supportsWeights) {
    const capacities = new Map(models.filter(({latest}) => latest).map((model) => [model.run_id, model.architecture.modulus_bits]));
    sources.push(
      ...studies.filter(({has_checkpoint, settings}) => has_checkpoint && (canTransfer || (settings.modulus_bits ?? 16) === bits))
        .map((entry) => {
          const category = entry.status === 'completed' ? '已完成研究的權重' : '研究 Checkpoint';
          const arm = ['comparison', 'shape-comparison'].includes(entry.settings.mode) ? ' · D 組' : '';
          const source = checkpointVersion(entry, `research:${entry.id}`, `${category}${arm}`);
          const from = entry.settings.modulus_bits ?? 16;
          if (from !== bits) source.label += ` · RSA-${from} → RSA-${bits}`;
          return source;
        }),
      ...runs.filter((run) => run.can_resume && (canTransfer || (run.modulus_bits ?? capacities.get(run.id)) === bits))
        .map((run) => checkpointVersion(run, `run:${run.id}`, '訓練 Checkpoint')),
      ...models.filter(({architecture}) => architecture.modulus_bits === bits || (canTransfer && architecture.kind !== 'mlp'))
        .map((model) => modelVersion(model, `model:${model.id}`)),
    );
  }
  sources.push(...studies.filter(({status}) => ['paused', 'failed', 'disconnected'].includes(status))
    .map((entry) => checkpointVersion(entry, `resume:${entry.id}`, '續跑既有研究')));
  fillSourceMenu('adaptive-source', sources);
  showNotice('adaptive-source-compatibility', supportsWeights ? '' : adaptiveSourceUpgrade);
}

function exactSummary(rows) {
  if (!rows?.length) return '—';
  const hits = rows.reduce((sum, bucket) => sum + bucket.exact_matches, 0);
  const examples = rows.reduce((sum, bucket) => sum + bucket.numeric_examples, 0);
  return examples ? `${percent(hits / examples)} · ${hits}/${examples}` : '—';
}

function adaptiveScoreTrack(value, series) {
  const track = node('span', null, 'adaptive-score-track');
  track.setAttribute('aria-hidden', 'true');
  if (series) track.dataset.series = series;
  if (Number.isFinite(value)) {
    const fill = node('span');
    fill.style.width = `${100 * Math.max(0, Math.min(1, value))}%`;
    track.append(fill);
  }
  return track;
}

function adaptiveScoreCell(value, text = percent(value), series) {
  const cell = node('td');
  const content = node('div', null, 'adaptive-score-cell');
  content.append(adaptiveScoreTrack(value, series), node('span', text, 'adaptive-score-value'));
  cell.append(content);
  return cell;
}

const difficultyLabels = {low: '低難度', mid: '中難度', high: '高難度'};

function renderAdaptiveValidation(rows) {
  $('adaptive-validation-chart').hidden = !rows.length;
  $('adaptive-validation-bars').replaceChildren(...rows.map((bucket) => {
    const row = node('li');
    row.append(node('span', difficultyLabels[bucket.bucket] || bucket.bucket),
      adaptiveScoreTrack(bucket.exact_match), node('span', exactSummary([bucket]), 'adaptive-score-value'));
    return row;
  }));
}

function progressBar(id, value, total) {
  const element = $(id);
  element.max = Math.max(1, total);
  element.value = value;
}

function branchStepCount({steps, planned_steps}) {
  return `${number(steps)} / ${number(planned_steps)}`;
}

function adaptiveRoundStop(detail) {
  const live = detail.live_round;
  if (!live?.branches.length) {
    const message = detail.throughput?.status === 'benchmarking' ? '正在測量訓練速度' : '等待研究程序到達本輪保存點';
    return {percent: 0, message};
  }
  if (live.phase === 'saving') return {percent: 98, message: '正在寫入本輪 Checkpoint 與研究紀錄'};
  if (live.phase === 'selecting') return {percent: 95, message: '正在評選本輪分支'};
  const {branches} = live;
  const planned = branches.reduce((sum, branch) => sum + branch.planned_steps, 0);
  const steps = branches.reduce((sum, branch) => sum + branch.steps, 0);
  const stepPercent = phasePercent(steps, planned) ?? 0;
  const done = branches.filter(({status}) => !activeAdaptivePhases.has(status) && status !== 'queued').length;
  const evaluating = branches.filter(({status}) => status === 'evaluating');
  const checking = evaluating.filter(({total, completed}) => total > 0 && Number.isFinite(completed));
  const saved = branches.filter(({status}) => status === 'saving').length;
  const checkPercent = phasePercent(checking.reduce((sum, branch) => sum + branch.completed, 0),
    checking.reduce((sum, branch) => sum + branch.total, 0));
  const actions = [`本輪權重更新 ${stepPercent}%`,
    evaluating.length && `驗證中 ${evaluating.length} 組${checkPercent == null ? '' : `（題目 ${checkPercent}%）`}`,
    saved && `寫入存檔中 ${saved} 組`].filter(Boolean);
  return {percent: Math.min(94, Math.floor(0.7 * stepPercent + 25 * done / branches.length)),
    message: actions.join(' · ')};
}

function adaptiveSaveProgress(detail) {
  const {status, export_progress: activity, report} = detail || {};
  const pause = status === 'pausing' || status === 'paused';
  let progress;
  if (status === 'pausing' || status === 'stopping') {
    const round = adaptiveRoundStop(detail);
    progress = {...round, percent: pause ? round.percent : Math.floor(round.percent / 2)};
  } else if (status === 'paused' && detail.has_checkpoint) {
    progress = {percent: 100, message: '已暫停，Checkpoint 已保存'};
  } else if (status === 'completed' && report?.stop_reason === 'requested') {
    progress = {percent: 100, message: '最終評測完成，模型已匯出'};
  } else if (status === 'finalizing') {
    const stage = activity?.stage;
    if (stage === 'evaluate') {
      const measured = phasePercent(activity.completed, activity.total);
      progress = {percent: 50 + Math.floor((measured ?? 0) / 4),
        message: measured === 100 ? '正在彙整最終評測結果' : `最終測試驗證中${measured == null ? '' : ` · 題目 ${measured}%`}`};
    } else if (stage === 'complete') {
      progress = {percent: 99, message: '正在寫入研究報告'};
    } else if (Number.isFinite(activity?.percent)) {
      progress = {percent: 75 + Math.floor(activity.percent * 0.24),
        message: `正在${runPhaseLabels[stage] || '匯出模型'} · 匯出 ${activity.percent}%`};
    } else {
      progress = {percent: 50, message: '正在載入 Checkpoint，準備最終評測'};
    }
  }
  return progress && {...progress, title: pause ? '暫停進度' : '停止進度'};
}

function renderAdaptiveStopProgress(detail) {
  const progress = adaptiveSaveProgress(detail);
  renderOperationProgress('adaptive-stop-progress', 'adaptive-stop', progress?.title, progress?.percent, progress?.message);
}

function renderAdaptiveBranchProgress(detail) {
  const live = detail?.live_round;
  const record = live || (study.window ? detail?.round : detail?.failed_attempt || detail?.round);
  const branches = record?.branches || [];
  const active = new Map();
  $('adaptive-branch-progress').hidden = !detail;
  $('adaptive-branch-totals').hidden = !branches.length;
  $('adaptive-live-branches').hidden = !live;
  const progressLabel = live ? `目前第 ${number(live.round)} 輪` : record ? `第 ${number(record.round)} 輪紀錄` : '等候分支進度';
  const legacy = detail && ['running', 'pausing'].includes(detail.status) && !Object.hasOwn(detail, 'live_round');
  showNotice('adaptive-branch-progress-note', legacy ? `${progressLabel} · 即時進度需新版 Studio 與研究程序` : progressLabel);
  if (branches.length) {
    const done = branches.filter(({status}) => !activeAdaptivePhases.has(status) && status !== 'queued').length;
    const steps = branches.reduce((total, branch) => total + (branch.steps ?? 0), 0);
    const planned = branches.reduce((total, branch) => total + (branch.planned_steps ?? 0), 0);
    $('adaptive-branches-done').textContent = `${number(done)} / ${number(branches.length)}`;
    $('adaptive-branch-steps').textContent = `${number(steps)} / ${number(planned)}`;
    progressBar('adaptive-branches-bar', done, branches.length);
    progressBar('adaptive-branch-steps-bar', steps, planned);
  }
  $('adaptive-live-branches').replaceChildren(...(live?.branches || []).map((branch) => {
    const row = node('li');
    const name = branchNames[branch.branch] || branch.branch;
    const action = adaptiveBranchPhases[branch.status] || branchStatuses[branch.status] || branch.status;
    const measured = phasePercent(branch.completed, branch.total);
    const phase = measured == null ? action : `${action} · 題目 ${measured}%`;
    if (activeAdaptivePhases.has(branch.status)) active.set(branch.device, `${name} · ${phase}`);
    const label = node('span', name);
    const recovery = branch.memory_recovery === 'cpu' ? ' · RAM 接手' : branch.memory_recovery === 'activation' ? ' · 暫存轉移到 RAM' : '';
    label.append(node('small', `${branch.device.toUpperCase()} · ${phase}${recovery}`));
    const value = node('div', null, 'adaptive-score-cell');
    value.append(adaptiveScoreTrack(branch.planned_steps ? branch.steps / branch.planned_steps : null),
      node('span', branchStepCount(branch), 'adaptive-score-value'));
    row.append(label, value);
    return row;
  }));
  return active;
}

function legacyAdaptiveModel(detail) {
  const {checkpoint, report, round, failed_attempt: failed} = detail;
  if (!checkpoint) return null;
  if (report?.selected === checkpoint) return report;
  if (checkpoint === 'seed.pt') {
    const branch = [...(round?.branches || []), ...(failed?.branches || [])]
      .find((item) => item.parent === checkpoint && !item.growth && item.architecture);
    return branch || null;
  }
  return round?.adopted === checkpoint ? round.branches.find((branch) => branch.status === 'selected') : null;
}

async function fetchLegacyAdaptiveCheckpoint(detail, path) {
  if (!detail.checkpoint || !detail.rounds || (detail.checkpoint === 'seed.pt' && legacyAdaptiveModel(detail))) return detail;
  const origin = detail.checkpoint === 'seed.pt' ? 1
    : detail.checkpoint_state?.round ?? Number(/^round-(\d+)-/.exec(detail.checkpoint)?.[1]);
  if (!origin || origin === detail.round?.round) return detail;
  const key = JSON.stringify([detail.id, detail.arm, detail.checkpoint]);
  if (study.legacyCheckpoint?.key === key) return study.legacyCheckpoint.record;
  try {
    const original = await request(`${path}?window=${origin}`);
    if (original.arm === detail.arm && original.round?.round === origin) {
      study.legacyCheckpoint = {key, record: original};
      return original;
    }
  } catch {
    // The selected study view still renders when the extra history request fails.
  }
  return detail;
}

function legacyAdaptiveDecision(round, arm) {
  if (round?.action !== 'select') return null;
  const winner = round.branches.find(({status}) => status === 'selected');
  if (!winner) return null;
  const {branch, knobs, growth, prune, architecture, learning} = winner;
  return {branch, knobs, growth, prune, architecture, round: round.round, checkpoint: round.adopted, arm,
    learning_action: learning?.action};
}

async function fetchLegacyAdaptiveDecisions(detail, path) {
  const key = JSON.stringify([detail.id, detail.arm]);
  let cache = legacyAdaptiveDecisions.get(key);
  if (!cache || detail.rounds < cache.roundCount) {
    cache = {rounds: new Map()};
    legacyAdaptiveDecisions.set(key, cache);
  }
  cache.roundCount = detail.rounds;
  if (detail.round) cache.rounds.set(detail.round.round, legacyAdaptiveDecision(detail.round, detail.arm));
  const missing = [];
  for (let round = 1; round <= detail.rounds && missing.length < 8; round++) {
    if (!cache.rounds.has(round)) missing.push(round);
  }
  const records = await Promise.allSettled(missing.map((round) => request(`${path}?window=${round}`)));
  for (const [index, record] of records.entries()) {
    const round = missing[index];
    if (record.status === 'fulfilled' && record.value.arm === detail.arm && record.value.round?.round === round) {
      cache.rounds.set(round, legacyAdaptiveDecision(record.value.round, detail.arm));
    }
  }
  const items = [...cache.rounds.values()].filter(Boolean);
  return {items, scanned: cache.rounds.size, roundCount: detail.rounds};
}

function renderAdaptiveDecisions(detail) {
  const history = detail?.accepted_decisions;
  const rows = history?.items ?? [];
  const signature = JSON.stringify([detail?.id, detail?.arm, detail?.checkpoint, history]);
  if (signature === study.decisionsSignature) return;
  study.decisionsSignature = signature;
  $('adaptive-accepted-panel').hidden = !detail;
  $('adaptive-accepted-results').hidden = !rows.length;
  const label = detail?.arm && history?.scanned !== undefined ? `${detail.arm} 組` : '研究';
  showNotice('adaptive-accepted-note', !detail ? '' : !history ? '讀取採用紀錄中'
    : history.scanned < history.roundCount ? `已讀取 ${number(history.scanned)} / ${number(history.roundCount)} 輪 · 已採用 ${number(rows.length)} 筆`
    : rows.length ? `自${label}開始累計 ${number(rows.length)} 筆` : '尚無已採用的分支決策');
  const ordered = [...rows].sort((a, b) => (a.arm || '').localeCompare(b.arm || '') || a.round - b.round);
  $('adaptive-accepted-rows').replaceChildren(...ordered.map((decision) => {
    const row = node('tr');
    const current = decision.checkpoint === detail.checkpoint && (!decision.arm || decision.arm === detail.arm);
    row.toggleAttribute('data-current', current);
    const explanation = node('td', branchNames[decision.branch] || decision.branch);
    if (decision.learning_action) {
      explanation.append(node('small', lessonActions[decision.learning_action] || decision.learning_action));
    }
    const knobs = decision.knobs;
    const settings = node('td', knobs ? `LR ${knobs.learning_rate.toPrecision(4)} · 複習 ${percent(knobs.replay_ratio)} · 數值 Loss × ${knobs.numeric_weight}` : '—');
    if ((decision.growth || decision.prune) && decision.architecture) settings.append(node('small', modelSpec(decision.architecture)));
    const roundLabel = `${decision.arm ? `${decision.arm} 組 · ` : ''}第 ${number(decision.round)} 輪`;
    row.append(node('td', `${roundLabel}${current ? ' · 目前' : ''}`), explanation, settings);
    return row;
  }));
}

function renderAdaptiveNotes(settings) {
  const notes = $('adaptive-evaluation-notes');
  const entries = Object.entries(adaptiveNoteLabels).filter(([name]) => settings?.[name]?.trim());
  notes.hidden = !entries.length;
  notes.replaceChildren(...entries.map(([name, label]) => {
    const entry = node('div');
    entry.append(node('dt', label), node('dd', settings[name]));
    return entry;
  }));
}

function adaptiveLegacyStart(id) {
  const parts = /^anls-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-[a-f0-9]+$/.exec(id);
  if (!parts) return null;
  const [, year, month, day, hours, minutes, seconds] = parts;
  return Date.parse(`${year}-${month}-${day}T${hours}:${minutes}:${seconds}Z`);
}

function renderAdaptiveStudyOptions(studies) {
  const list = $('adaptive-study');
  const signature = JSON.stringify(studies.map(({id}) => id));
  if (signature !== list.dataset.signature) {
    list.dataset.signature = signature;
    list.replaceChildren(...studies.map(({id}) => new Option('', id)));
    if (!studies.length) list.add(new Option('尚無研究紀錄', ''));
    list.disabled = !studies.length;
  }
  studies.forEach((entry, index) => {
    const fallback = legacyAdaptiveSummaries.get(entry.id);
    const started = entry.started_at_ms ?? fallback?.startedAt ?? adaptiveLegacyStart(entry.id);
    const count = entry.accepted_decision_count ?? fallback?.count;
    const date = Number.isFinite(started) ? adaptiveClockFormat.format(started) : '開始時間不詳';
    const decisions = Number.isInteger(count) ? `採納 ${number(count)} 筆` : '採納筆數載入中';
    const name = sizedModelLabel(entry.name, modelParameters(entry));
    const label = `${name} · ${shortStudyId(entry.id)} · ${date} · ${decisions} · ${adaptiveStatuses[entry.status] || entry.status}`;
    if (list.options[index].text !== label) list.options[index].text = label;
  });
  list.value = study.selected;
  list.title = list.selectedOptions[0]?.text || '';
}

function needsLegacyAdaptiveSummary(entry) {
  if (Number.isInteger(entry.accepted_decision_count)) return false;
  const cached = legacyAdaptiveSummaries.get(entry.id);
  return !Number.isInteger(cached?.count) || cached.status !== entry.status
    || liveStudyStatuses.includes(entry.status);
}

async function loadLegacyAdaptiveSummary(entry, selectedDetail) {
  const path = `/adaptive/${encodeURIComponent(entry.id)}`;
  const detail = selectedDetail ?? await request(`${path}?all_decisions=true`);
  const reportCount = (report) => Number.isInteger(report?.rounds) && Number.isInteger(report?.rollbacks)
    ? report.rounds - report.rollbacks : null;
  const arms = detail.arms || {};
  const completedAdoptions = Object.values(arms).reduce((count, report) => count + (reportCount(report) ?? 0), 0);
  const finalCount = reportCount(detail.report);
  let count = detail.accepted_decision_count;
  if (!Number.isInteger(count)) {
    if (Object.hasOwn(arms, detail.arm)) count = completedAdoptions;
    else if (!detail.arm && finalCount !== null) count = finalCount;
    else {
      const history = detail.accepted_decisions ?? await fetchLegacyAdaptiveDecisions(detail, path);
      const currentCount = history.total ?? (history.scanned === history.roundCount ? history.items.length : null);
      if (currentCount !== null) count = completedAdoptions + currentCount;
    }
  }
  legacyAdaptiveSummaries.set(entry.id, {status: entry.status, startedAt: detail.started_at_ms, count});
}

function renderAdaptiveClock(detail, now = Date.now()) {
  const started = detail?.started_at_ms ?? adaptiveLegacyStart(detail?.id);
  for (const [id, value] of [['adaptive-now', now], ['adaptive-start-time', started]]) {
    const element = $(id);
    if (Number.isFinite(value)) {
      element.textContent = adaptiveClockFormat.format(value);
      element.dateTime = new Date(value).toISOString();
    } else {
      element.textContent = '—';
      element.removeAttribute('datetime');
    }
  }
  const end = liveStudyStatuses.includes(detail?.status) ? now : detail?.ended_at_ms;
  const elapsed = $('adaptive-elapsed');
  if (!Number.isFinite(started) || !Number.isFinite(end)) {
    elapsed.textContent = '—';
    elapsed.removeAttribute('datetime');
    elapsed.title = detail && Number.isFinite(started) ? '研究紀錄缺少結束時間' : '尚無研究計時紀錄';
    return;
  }
  const total = Math.max(0, Math.floor((end - started) / 1000));
  const days = Math.floor(total / 86400);
  const digits = [Math.floor(total / 3600) % 24, Math.floor(total / 60) % 60, total % 60]
    .map((value) => String(value).padStart(2, '0')).join(':');
  elapsed.textContent = days ? `${number(days)} 天 ${digits}` : digits;
  elapsed.dateTime = `PT${total}S`;
  elapsed.title = '從首次啟動算起，包含先前的暫停時間';
}

function renderAdaptiveModel(detail) {
  const model = detail && (Object.hasOwn(detail, 'current_model') ? detail.current_model : legacyAdaptiveModel(detail));
  $('adaptive-model-shape').hidden = !detail;
  const note = detail?.checkpoint_missing ? '找不到目前登錄的 Checkpoint'
    : detail?.checkpoint ? '等候模型形狀紀錄' : '等候第一份 Checkpoint';
  renderAdaptiveShape('adaptive-shape', model, detail && !model?.architecture ? note : '');
}

function renderAdaptiveRoundDiagram() {
  const attempt = study.shapeRound;
  const branch = attempt?.branches.find((entry) => entry.branch === $('adaptive-shape-branch').value);
  if (!branch) return;
  $('adaptive-round-diagram').replaceChildren(shapeChangeDiagram(attempt.parent_architecture, branch.architecture,
    branch.branch, branch.prune_profile?.selected));
}

function updateAdaptiveRoundDiagram(attempt, studyId, arm) {
  const branches = attempt?.branches.filter((branch) => branch.growth || branch.prune) || [];
  $('adaptive-round-shape').hidden = !branches.length;
  study.shapeRound = branches.length ? attempt : null;
  if (!branches.length) return;
  const select = $('adaptive-shape-branch');
  const roundKey = JSON.stringify([studyId, arm, attempt.round]);
  const previous = select.dataset.round === roundKey ? select.value : '';
  const signature = JSON.stringify(branches.map(({branch, status}) => [branch, status]));
  if (select.dataset.round !== roundKey || select.dataset.signature !== signature) {
    select.dataset.round = roundKey;
    select.dataset.signature = signature;
    select.replaceChildren(...branches.map(({branch, status}) => new Option(
      `${branchNames[branch] || branch} · ${branchStatuses[status] || status}`, branch)));
    select.value = branches.find(({branch}) => branch === previous)?.branch
      || branches.find(({status}) => status === 'selected')?.branch || branches[0].branch;
  }
  renderAdaptiveRoundDiagram();
}

function renderAdaptiveShape(prefix, model, note, editing = false) {
  const shape = model?.architecture;
  $(`${prefix}-summary`).hidden = !shape;
  $(`${prefix}-fields`).hidden = !shape;
  showNotice(`${prefix}-note`, note);
  if (!shape) return;
  const {kind, hidden, heads, blocks, loops, modulus_bits: bits} = shape;
  const params = model.parameters ?? parameterCount(shape);
  $(`${prefix}-kind`).textContent = `${architectures[kind] || kind} · ${bits} 位元`;
  $(`${prefix}-parameters`).textContent = `${number(params)} 個參數${params >= 1000 ? `（${compactCount(params, ' ')}）` : ''}`;
  const fields = [
    ['模型寬度', hidden], ['注意力頭數', kind === 'mlp' ? null : heads],
    ['注意力寬度', kind === 'mlp' ? null : shape.attention_hidden ?? hidden], ['獨立區塊', blocks],
    ['FFN 通道', shape.ffn_hidden ?? 4 * hidden], ['循環次數', loops], ['執行深度', blocks * loops],
    ['CTX', 2 * bits + 1 + (shape.state_slots || 0)], ['每題估計 MAC', denseForwardMacs(shape)],
  ];
  if (shape.experts > 1) fields.splice(5, 0, ['每區塊 FFN 專家', shape.experts]);
  $(`${prefix}-fields`).replaceChildren(...(editing ? fields.slice(-3) : fields).map(([label, value]) => {
    const field = node('div');
    field.append(node('dt', label), node('dd', number(value)));
    return field;
  }));
}

async function refreshAdaptive() {
  if (!state.session?.capabilities?.includes('adaptive_v1') || study.pending) return;
  const requestId = ++study.requestId;
  try {
    const {studies} = await request('/adaptive');
    if (study.requestId !== requestId) return;
    updateAdaptiveSources(studies);
    if (!studies.some(({id}) => id === study.selected)) {
      study.selected = state.session.active_adaptive || studies[0]?.id || '';
      study.window = 0;
    }
    renderAdaptiveStudyOptions(studies);
    mountJobCards('adaptive', studies, study.selected, study.detail);
    const previews = refreshJobCards('adaptive', study.selected, () => study.requestId === requestId);
    const path = study.selected ? `/adaptive/${encodeURIComponent(study.selected)}` : null;
    const detail = path ? await request(`${path}?window=${study.window}&all_decisions=true`) : null;
    if (study.requestId !== requestId) return;
    if (detail && !Object.hasOwn(detail, 'current_model')) {
      const origin = await fetchLegacyAdaptiveCheckpoint(detail, path);
      if (study.requestId !== requestId) return;
      const model = legacyAdaptiveModel(detail) || legacyAdaptiveModel({...origin, checkpoint: detail.checkpoint});
      detail.current_model = model && {architecture: model.architecture, parameters: model.parameters};
    }
    if (detail && (!detail.accepted_decisions || detail.accepted_decisions.pages > 1)) {
      detail.accepted_decisions = await fetchLegacyAdaptiveDecisions(detail, path);
      if (study.requestId !== requestId) return;
    }
    renderAdaptive(detail);
    const pending = studies.filter(needsLegacyAdaptiveSummary);
    const selected = pending.find(({id}) => id === detail?.id);
    const others = pending.filter(({id}) => id !== detail?.id).slice(0, 4);
    if (selected || others.length) {
      await Promise.allSettled([
        ...(selected ? [loadLegacyAdaptiveSummary(selected, detail)] : []),
        ...others.map((entry) => loadLegacyAdaptiveSummary(entry)),
      ]);
      if (study.requestId === requestId) renderAdaptiveStudyOptions(studies);
    }
    await previews;
  } catch (error) {
    if (study.requestId === requestId) showNotice('adaptive-error', error.message);
  }
}

function renderAdaptive(detail) {
  study.detail = detail;
  mountJobCards('adaptive', study.sources || [], study.selected, detail);
  updateAdaptiveExport();
  renderAdaptiveClock(detail);
  updateAdaptiveControls();
  renderRunLog('adaptive-failure', 'adaptive-log', detail);
  const active = renderAdaptiveBranchProgress(detail);
  renderGpuMonitor('adaptive-gpu-panel', 'adaptive-gpu-rows', {active, devices: detail?.settings.devices || []});
  const signature = JSON.stringify([study.window, detail]);
  if (signature === study.signature) return;
  study.signature = signature;
  const status = detail?.status;
  const saving = detail?.export_progress;
  const speed = detail?.throughput;
  const testingSpeed = status === 'running' && speed?.status === 'benchmarking';
  renderAdaptiveStopProgress(detail);
  badge($('adaptive-status'), saving?.stage === 'complete' ? '正在寫入研究報告'
    : Number.isFinite(saving?.percent) ? `正在匯出模型 ${saving.percent}%`
    : testingSpeed ? '正在測量訓練速度' : adaptiveStatuses[status] || '待命', status);
  const pace = detail?.live_round?.throughput ?? detail?.round?.throughput;
  const currentPace = pace ? `${pace.population} 個分支 · 每分支 ${number(pace.steps_per_branch)} 步 · 批次 ${number(pace.batch_size)}` : '';
  const measured = testingSpeed ? '正在用訓練集測量每秒更新步數與樣本數'
    : speed?.status === 'active' ? `加速批次 ${number(speed.batch_size)} · 實測 ${speed.steps_per_second.toFixed(1)} 步／秒、${speed.samples_per_second.toFixed(1)} 樣本／秒`
    : speed?.status === 'above_limit' ? '模型超過小模型參數上限，使用原設定'
    : speed?.status === 'unavailable' ? '測速未取得可用結果，使用原設定' : '';
  showNotice('adaptive-throughput-summary', [measured, currentPace,
    pace?.shape_trials && '形狀調整輪使用原批次'].filter(Boolean).join(' · '));
  $('adaptive-empty').hidden = !!detail;
  $('adaptive-progress').hidden = !detail;
  $('adaptive-round-panel').hidden = !detail?.round && !detail?.failed_attempt;
  $('adaptive-evaluation').hidden = !detail?.report?.held_out;
  const download = $('adaptive-package-download');
  download.hidden = !detail?.package_ready;
  if (detail?.package_ready) download.href = `/studio/api/adaptive/${encodeURIComponent(detail.id)}/package`;
  $('adaptive-comparison').hidden = !detail?.arm;
  renderAdaptiveValidation(detail?.best_dev || []);
  renderAdaptiveModel(detail);
  renderAdaptiveDecisions(detail);
  $('adaptive-checkpoint').textContent = [detail?.id,
    detail?.initialization && `起始權重 ${detail.initialization.file}`,
    detail?.initialization?.preserved_source_weights && '來源權重已凍結'].filter(Boolean).join(' · ');
  showNotice('adaptive-resume-point', detail ? adaptiveResumePoint(detail) : '');
  showNotice('adaptive-evaluation-sources', detail ? [
    `目標驗證集 ${adaptiveEvaluationName(detail.settings.target_validation_dataset, 'validation') || adaptiveDatasetDefaults.target_validation_dataset}`,
    `最終測試集 ${adaptiveEvaluationName(detail.settings.final_test_dataset, 'test') || adaptiveDatasetDefaults.final_test_dataset}`,
  ].join(' · ') : '');
  renderAdaptiveNotes(detail?.settings);
  const activeSteps = detail?.live_round?.branches.reduce((total, branch) => total + branch.steps, 0) || 0;
  showNotice('adaptive-optimizer-progress', detail?.optimizer_steps == null ? '' :
    `累計更新 ${number(detail.optimizer_steps + activeSteps)}${detail.settings.max_steps == null ? '' :
      ` / ${number(detail.settings.max_steps)}`} 步`);
  if (!detail) return;
  const {settings, round, chosen, report, arm, arms, failed_attempt: failed} = detail;
  const limit = arm && arm !== 'D' && settings.mode === 'comparison' ? settings.rounds * settings.population : settings.rounds;
  $('adaptive-round-count').textContent = `${arm ? `${arm} 組 · ` : ''}${number(detail.rounds)} / ${limit == null ? '不限' : number(limit)}`;
  $('adaptive-round-progress-bar').hidden = limit == null;
  if (limit != null) progressBar('adaptive-round-progress-bar', detail.rounds, limit);
  const selectedRound = study.window <= detail.rounds ? study.window : 0;
  const failedAttempt = selectedRound ? null : failed;
  $('adaptive-decision-label').textContent = selectedRound ? `第 ${selectedRound} 輪決策` : '最近一輪決策';
  $('adaptive-decision').textContent = failedAttempt ? '分支執行失敗' : round?.action === 'rollback' ? '回滾到父權重'
    : chosen ? `採用${branchNames[chosen.branch] || chosen.branch}` : '等待第一輪';
  $('adaptive-held-out').textContent = exactSummary(report?.held_out);
  const roundSelect = $('adaptive-round');
  if (Number(roundSelect.dataset.count) !== detail.rounds) {
    roundSelect.dataset.count = detail.rounds;
    roundSelect.replaceChildren(new Option('最新一輪', '0'), ...Array.from({length: detail.rounds},
      (_, index) => new Option(`第 ${index + 1} 輪`, index + 1)));
  }
  roundSelect.value = String(selectedRound);
  const parent = failedAttempt ? failedAttempt.branches[0]?.parent : round?.parent;
  $('adaptive-parent').textContent = [parent ? `父權重 ${parent}` : '',
    adaptiveShapeSignals[round?.shape_signal]].filter(Boolean).join(' · ');
  const branches = failedAttempt?.branches || round?.branches || [];
  $('adaptive-branches').replaceChildren(...branches.map(renderStudyBranch));
  updateAdaptiveRoundDiagram(failedAttempt || round, detail.id, arm);
  if (report?.held_out) {
    $('adaptive-evaluation-note').textContent = [`採用權重累計 ${number(report.selected_optimizer_steps)} 步`,
      `回滾 ${number(report.rollbacks)} 次`, report.estimated_training_macs != null
        ? `研究分支訓練約 ${number(report.estimated_training_macs)} MAC` : ''].filter(Boolean).join(' · ');
    const tests = new Map(report.held_out.map((bucket) => [bucket.bucket, bucket]));
    $('adaptive-evaluation-rows').replaceChildren(...report.dev.map((bucket) => {
      const test = tests.get(bucket.bucket);
      const row = node('tr');
      row.append(node('td', difficultyLabels[bucket.bucket] || bucket.bucket),
        adaptiveScoreCell(bucket.exact_match, exactSummary([bucket])),
        adaptiveScoreCell(test?.exact_match, test ? exactSummary([test]) : '—', 'test'));
      return row;
    }));
  }
  if (arm) {
    const staged = settings.mode === 'shape-comparison';
    $('adaptive-comparison-detail').textContent = '估計訓練 FLOPs';
    $('adaptive-comparison-note').textContent = staged ? '四組使用相同訓練步數及最終模型形狀。'
      : '每組對齊規劃的更新步數，診斷探測另外計算。';
    $('adaptive-comparison-rows').replaceChildren(...Object.entries(staged ? stagedArms : studyArms).map(([letter, name]) => {
      const result = arms[letter];
      const row = node('tr');
      const compute = result?.estimated_training_flops ?? (result?.estimated_training_macs != null
        ? 2 * result.estimated_training_macs : null);
      const inference = result?.forward_macs == null ? '—' : `${number(result.forward_macs)} MAC／題`;
      const evaluation = result?.held_out_evaluation_seconds == null ? ''
        : ` · 全集評測 ${decimal(result.held_out_evaluation_seconds)} 秒`;
      row.append(node('td', `${letter} · ${name}`), node('td', number(result?.total_optimizer_steps)),
        node('td', number(compute)), node('td', number(result?.total_training_rows)),
        node('td', result?.gpu_hours == null ? '—' : result.gpu_hours.toPrecision(3)), node('td', inference + evaluation),
        node('td', exactSummary(result?.held_out)));
      return row;
    }));
  }
}

function adaptiveResumePoint(detail) {
  const {status, checkpoint, checkpoint_state: saved, checkpoint_missing: missing, settings, rounds, arm} = detail;
  const resumable = ['paused', 'failed', 'disconnected'].includes(status);
  if (missing) return '登錄的 Checkpoint 檔案找不到';
  if (!checkpoint) return resumable ? 'Checkpoint 尚未建立 · 續跑時會初始化本組' : '';
  const sourceRound = saved?.round ?? (checkpoint === 'seed.pt' ? 0 : Number(/^round-(\d+)-/.exec(checkpoint)?.[1]));
  const origin = sourceRound === 0 ? '初始權重' : Number.isInteger(sourceRound) ? `第 ${sourceRound} 輪採用` : '';
  const limit = arm && arm !== 'D' && settings.mode === 'comparison' ? settings.rounds * settings.population : settings.rounds;
  const budgetRemains = (limit == null || rounds < limit) &&
    (settings.max_steps == null || detail.optimizer_steps < settings.max_steps);
  const next = resumable ? (budgetRemains ? `續跑從第 ${rounds + 1} 輪開始` : '續跑會進入最終評測') : '';
  return [`Checkpoint ${saved?.path || checkpoint}`, origin, next].filter(Boolean).join(' · ');
}

function renderStudyBranch(branch) {
  const row = node('tr');
  const decision = node('td');
  const description = [branchStatuses[branch.status] || branch.status,
    branch.status === 'selected' ? lessonActions[branch.learning?.action] : null,
    branch.memory_recovery === 'cpu' ? 'VRAM 不足，已改由 CPU／RAM 重跑' :
      branch.memory_recovery === 'activation' ? 'VRAM 不足，已把反向暫存轉到 RAM' : null,
    branch.reason, ...(branch.gate_failures || [])].filter(Boolean).join(' · ');
  decision.append(node('span', description));
  if (branch.dev || branch.transfer_gate || branch.prune_profile) {
    const details = node('details');
    const line = (text) => node('p', text);
    details.append(node('summary', '分支詳情'));
    if (branch.steps_per_second != null) details.append(line(`批次 ${number(branch.batch_size)} · ${branch.steps_per_second.toFixed(1)} 步／秒 · ${branch.samples_per_second.toFixed(1)} 樣本／秒`));
    if (branch.transfer_gate) {
      const label = branch.transfer_gate.required === false ? (branchNames[branch.branch] || branch.branch)
        : `權重繼承 ${branch.transfer_gate.passed ? '通過' : '失敗'}`;
      details.append(line(`${label} · 最大輸出差 ${branch.transfer_gate.max_logit_error?.toExponential(2) ?? '—'}`));
    }
    if ((branch.prune || branch.growth) && branch.architecture) {
      details.append(line(`${modelSpec(branch.architecture)} · ${number(branch.parameters)} 個參數`));
    }
    if (branch.prune_profile) {
      const {selected, examples, before, after, candidates} = branch.prune_profile;
      const groups = {heads: '注意力頭', experts: 'FFN 專家', ffn: 'FFN 通道'};
      const removed = selected.removed_block != null ? `移除第 ${selected.removed_block + 1} 區塊`
        : selected.removed_loop != null ? `移除第 ${selected.removed_loop + 1} 次循環`
        : selected.kept_per_block != null ? `每區塊 ${groups[selected.axis]} ${selected.previous_per_block} → ${selected.kept_per_block}`
        : selected.kept_channels != null ? `殘差寬度 ${selected.previous_channels} → ${selected.kept_channels}` : '裁減寬度';
      details.append(line(`${removed} · ${number(examples)} 道校準訓練題 · 答對 ${before.exact} → ${after.exact}／${before.numeric_examples}`));
      if (candidates.length) details.append(line(candidates.map(({removed_block, block, expert, exact, loss}) =>
        `停用第 ${(removed_block ?? block) + 1} 區塊${expert == null ? '' : `的專家 ${expert + 1}`}，答對 ${exact} 題／Loss ${loss.toFixed(3)}`).join(' · ')));
    }
    if (branch.distillation) details.append(line(`教師 ${branch.distillation.teacher} · 蒸餾 Loss ${branch.loss?.distillation_loss?.toFixed(4) ?? '—'}`));
    if (branch.loss?.routing_balance_loss != null) details.append(line(`路由平衡 Loss ${branch.loss.routing_balance_loss.toFixed(4)}`));
    if (branch.layer_profile?.length) {
      const profiles = node('details');
      profiles.append(node('summary', '區塊剖析'));
      for (const row of branch.layer_profile) {
        const routed = row.expert_tokens ? ` · 各專家 token 數 ${row.expert_tokens.map(number).join('／')}` : '';
        profiles.append(line(`區塊 ${row.block + 1} · 權重 ${row.weight_l2.toPrecision(4)} · Activation RMS ${row.activation_rms.toPrecision(4)} · 梯度 ${row.gradient_l2.toPrecision(4)}${routed}`));
      }
      details.append(profiles);
    }
    if (branch.growth_operator) {
      const {steps, rank, method, first_loss, last_loss} = branch.growth_operator;
      const label = method === 'ligo' ? 'LiGO 深度與寬度算子' : 'FFN 成長算子';
      details.append(line(`${label} rank ${rank} · ${steps} 步 · 校準 Loss ${first_loss.toFixed(4)} → ${last_loss.toFixed(4)}`));
    }
    if (branch.forward_macs != null) details.append(line(`每題估計 ${number(branch.forward_macs)} MAC${branch.selection_objective == null ? ''
      : ` · 成本調整分數 ${branch.selection_objective.toFixed(4)}`}`));
    details.append(line(`LR ${branch.knobs.learning_rate.toPrecision(3)} · 複習比例 ${percent(branch.knobs.replay_ratio)} · 數值 Loss 權重 ${branch.knobs.numeric_weight}`));
    if (branch.learning?.reason) details.append(line(branch.learning.reason));
    if (branch.dev) details.append(line(branch.dev.map((bucket) => `${bucket.bucket} ${exactSummary([bucket])}`).join(' · ')));
    if (branch.diagnostics?.rules_fired?.length) details.append(line(`診斷 · ${branch.diagnostics.rules_fired.join('、')}`));
    decision.append(details);
  }
  const exact = branch.dev?.map(({exact_match}) => exact_match).filter(Number.isFinite) || [];
  const macro = exact.length ? exact.reduce((total, value) => total + value, 0) / exact.length : null;
  row.append(node('td', branchNames[branch.branch] || branch.branch), node('td', branch.device),
    adaptiveScoreCell(branch.planned_steps ? branch.steps / branch.planned_steps : null, branchStepCount(branch)),
    adaptiveScoreCell(macro), decision);
  return row;
}

async function adaptiveMutation(path, payload, errorId) {
  study.pending = true;
  ++study.requestId;
  showNotice(errorId, '');
  updateAdaptiveControls();
  try {
    const detail = await request(path, payload);
    study.selected = detail.id;
    study.window = 0;
    if (study.detail?.id === detail.id && study.detail.accepted_decisions) {
      detail.accepted_decisions = study.detail.accepted_decisions;
    }
    renderAdaptive(detail);
    const card = cards.adaptive.get(detail.id);
    if (card) card.element.open = true;
    if (workbenchResearch()) showView('adaptive');
  } catch (error) {
    showNotice(errorId, error.message);
  } finally {
    study.pending = false;
    updateAdaptiveControls();
  }
  await refresh();
}

function updateAdaptiveExport() {
  const detail = study.detail;
  const available = !!detail && state.session?.capabilities.includes('adaptive_export');
  const exporting = available && (detail.manual_export_percent != null || study.exporting === detail.id);
  $('adaptive-export-controls').hidden = !available;
  const button = $('adaptive-export');
  button.disabled = !available || !detail.can_export || !!study.exporting || exporting;
  button.textContent = exporting ? `正在匯出模型 ${number(detail.manual_export_percent ?? 0)}%` : '匯出模型';
  $('adaptive-export-status').textContent = !available ? '' : exporting ? '正在封裝選定 Checkpoint。'
    : study.exportFeedback?.id === detail.id ? study.exportFeedback.message
    : detail.can_export ? `將 ${detail.checkpoint} 匯出到模型測試。` : '等候第一份 Checkpoint。';
}

$('adaptive-export').addEventListener('click', async () => {
  const id = study.detail?.id;
  if (!id || study.exporting) return;
  study.exporting = id;
  updateAdaptiveExport();
  try {
    const model = await request(`/adaptive/${encodeURIComponent(id)}/export`, {});
    study.exportFeedback = {id, message: `已匯出 ${sizedModelLabel(model.name, modelParameters(model))} · ${number(model.step)} 步`};
    await refresh();
    if (state.view === 'adaptive' && study.selected === id) {
      showView('testing');
      renderSourceVersions('model-select', model.id);
    }
  } catch (error) {
    study.exportFeedback = {id, message: error.message};
  } finally {
    study.exporting = null;
    updateAdaptiveExport();
  }
});

const maintenance = {inventory: null, entries: [], requestId: 0, loading: false, busy: false, confirmation: null};

function maintenancePayload(entry) {
  const kind = $('maintenance-kind').value;
  return {kind, id: entry.id, ...(entry.checkpoint ? {checkpoint: entry.checkpoint} : {})};
}

function maintenanceLabel(entry) {
  const name = sizedModelLabel(entry.name, modelParameters(entry));
  if (entry.kind === 'run') {
    return [name, shortStudyId(entry.id), statuses[entry.status] || entry.status, entry.trial ? '探測輪' : '',
      entry.model_count ? `${number(entry.model_count)} 個模型` : '', entry.has_checkpoint || entry.checkpoint ? '含 Checkpoint' : '',
      entry.started_at_ms && adaptiveClockFormat.format(entry.started_at_ms)].filter(Boolean).join(' · ');
  }
  if (entry.checkpoint) return [name, entry.checkpoint, entry.id, entry.selected && '目前權重'].filter(Boolean).join(' · ');
  if (entry.file) return [name, entry.file, entry.step == null ? '' : `${number(entry.step)} 步`,
    (entry.run_id || entry.id).slice(-13)].filter(Boolean).join(' · ');
  return [name, entry.id, adaptiveStatuses[entry.status], entry.started_at_ms && adaptiveClockFormat.format(entry.started_at_ms)]
    .filter(Boolean).join(' · ');
}

function selectedMaintenanceEntries() {
  return [...$('maintenance-items').querySelectorAll('input:checked')].map((input) => maintenance.entries[Number(input.value)]);
}

function maintenanceKey(entry) {
  return JSON.stringify([entry.id, entry.checkpoint]);
}

function renderMaintenanceSelection() {
  const selected = selectedMaintenanceEntries();
  const entry = selected.length === 1 ? selected[0] : null;
  const blocked = maintenance.busy || maintenance.loading;
  $('maintenance-refresh').disabled = blocked;
  $('maintenance-kind').disabled = blocked;
  $('maintenance-choices').disabled = blocked || !maintenance.entries.length;
  $('maintenance-delete').disabled = blocked || !selected.length;
  $('maintenance-selection-count').textContent = maintenance.entries.length
    ? `已勾選 ${number(selected.length)} 項，共 ${number(maintenance.entries.length)} 項`
    : maintenance.loading ? '正在載入…' : $('maintenance-kind').value === 'run' && !maintenance.inventory
      ? '正在載入實驗紀錄清單…' : '沒有可維護的項目';
  const rename = $('maintenance-rename'); const hiddenRuns = state.session?.runs ? Math.max(0, state.session.runs.length - maintenance.entries.length) : 0;
  rename.hidden = !entry?.file;
  const name = $('maintenance-name');
  const nameKey = entry?.file ? JSON.stringify([entry.id, entry.name]) : '';
  if (name.dataset.item !== nameKey) {
    name.dataset.item = nameKey;
    name.value = entry?.file ? entry.name : '';
  }
  for (const input of rename.elements) input.disabled = blocked || !entry?.file;
  const kind = $('maintenance-kind').value;
  showNotice('maintenance-detail', entry?.file ? modelSpec(entry.architecture)
    : kind === 'run' ? '刪除實驗紀錄會連同該實驗的模型與 Checkpoint，以及以它為起點的衍生研究，一併移到維護回收區。'
      + `${state.session?.capabilities?.includes('maintenance_trial_delete')
          ? 'autoresearch 探測輪只有「已結束」且「研究迴路沒在跑」時才列入，刪除時連 course 整包進回收區（results.tsv 帳本保留，可從 runs/.studio-trash 還原）。'
          : 'autoresearch 探測輪由研究迴路控制，不列入清單。'}${hiddenRuns ? `左列 ${number(state.session.runs.length)} 筆實驗裡，這 ${number(hiddenRuns)} 筆正在訓練或受研究迴路控制，不在此清單。` : ''}`
    : selected.some((item) => item.checkpoint && item.selected) ? '刪除目前的 Checkpoint 後，該版本將無法續訓。' : '');
}

function maintenanceSupports(capability) {
  // /session 每 1.25–3.5 秒才回來：能力清單還沒到時改用 /maintenance 的形狀判定，絕不把清單清成空白。
  if (state.session?.capabilities) return state.session.capabilities.includes(capability);
  return capability === 'maintenance_family' ? Array.isArray(maintenance.inventory?.runs)
    : Array.isArray(maintenance.inventory?.models);
}

function listMaintenanceEntries(previous = []) {
  const kind = $('maintenance-kind').value;
  if (kind === 'run' && maintenance.inventory && !maintenanceSupports('maintenance_family')) {
    maintenance.entries = [];
    $('maintenance-items').replaceChildren();
    showNotice('maintenance-error', '請重新啟動 Studio 以載入實驗紀錄刪除功能。');
    renderMaintenanceSelection();
    return;
  }
  const inventory = maintenance.inventory;
  const entries = kind === 'model' ? inventory?.models : kind === 'study' ? inventory?.studies
    : kind === 'run' ? inventory?.runs
    : inventory?.checkpoints.filter((entry) => entry.kind === kind);
  maintenance.entries = entries || [];
  const selected = new Set(previous.map(maintenanceKey));
  $('maintenance-items').replaceChildren(...maintenance.entries.map((entry, index) => {
    const item = node('label');
    const checkbox = node('input');
    checkbox.type = 'checkbox';
    checkbox.value = index;
    checkbox.checked = selected.has(maintenanceKey(entry));
    item.append(checkbox, node('span', maintenanceLabel(entry)));
    return item;
  }));
  renderMaintenanceSelection();
}

async function refreshMaintenance(previous = selectedMaintenanceEntries()) {
  if (state.session && !state.session.capabilities.includes('maintenance')) {
    showNotice('maintenance-error', '請重新啟動 Studio 以載入維護功能。');
    return;
  }
  const requestId = ++maintenance.requestId;
  maintenance.loading = true;
  renderMaintenanceSelection();
  showNotice('maintenance-error', '');
  try {
    const inventory = await request('/maintenance');
    if (requestId !== maintenance.requestId) return;
    maintenance.inventory = inventory;
    listMaintenanceEntries(previous);
  } catch (error) {
    if (requestId === maintenance.requestId) showNotice('maintenance-error', error.message);
  } finally {
    if (requestId === maintenance.requestId) {
      maintenance.loading = false;
      renderMaintenanceSelection();
    }
  }
}

async function applyMaintenance(action, entries, {name, preview, seeds} = {}) {
  if (!entries.length || maintenance.busy || maintenance.loading) return;
  maintenance.busy = true;
  renderMaintenanceSelection();
  showNotice('maintenance-status', '');
  showNotice('maintenance-error', '');
  try {
    if (action === 'rename') {
      const entry = entries[0];
      const result = await request('/maintenance/rename', {...maintenancePayload(entry), name});
      await refreshMaintenance(entries);
      showNotice('maintenance-status', `已重新命名為「${sizedModelLabel(result.name, modelParameters(entry))}」。`);
      await refresh();
      return;
    }
    const failed = [];
    let removed = 0;
    if (preview) {
      const endpoint = maintenanceSupports('maintenance_family')
        ? '/maintenance/family/delete' : '/maintenance/models/delete';
      const result = await request(endpoint, {...(seeds ?? {ids: entries.map(({id}) => id)}), preview_id: preview.preview_id});
      removed = result.items.length + result.items.reduce((count, item) => count + (item.checkpoint_count || 0), 0);
    } else {
      for (const entry of entries) {
        try {
          await request('/maintenance/delete', maintenancePayload(entry));
          removed += 1;
        } catch (error) {
          failed.push({entry, message: `${maintenanceLabel(entry)} · ${error.message}`});
        }
      }
    }
    await refreshMaintenance(failed.map(({entry}) => entry));
    if (removed) {
      showNotice('maintenance-status', `已將 ${number(removed)} 項移到維護回收區。`);
      await refresh();
    }
    if (failed.length) showNotice('maintenance-error', failed.map(({message}) => message).join('\n'));
  } catch (error) {
    showNotice('maintenance-error', error.message);
  } finally {
    maintenance.busy = false;
    renderMaintenanceSelection();
  }
}

$('maintenance-refresh').addEventListener('click', () => void refreshMaintenance());
$('maintenance-kind').addEventListener('change', () => listMaintenanceEntries());
$('maintenance-items').addEventListener('change', renderMaintenanceSelection);
$('maintenance-rename').addEventListener('submit', (event) => {
  event.preventDefault();
  const name = $('maintenance-name').value.trim();
  const entries = selectedMaintenanceEntries();
  if (name && entries.length === 1 && entries[0].file) void applyMaintenance('rename', entries, {name});
});
$('maintenance-delete').addEventListener('click', async () => {
  const entries = selectedMaintenanceEntries();
  if (!entries.length || maintenance.busy || maintenance.loading) return;
  maintenance.busy = true;
  renderMaintenanceSelection();
  showNotice('maintenance-error', '');
  try {
    const kind = $('maintenance-kind').value;
    if (kind === 'model' && !maintenanceSupports('maintenance_model_family')) {
      throw new Error('請重新啟動 Studio 以載入模型關聯刪除功能。');
    }
    const ids = entries.map(({id}) => id);
    const seeds = kind === 'model' ? {ids} : kind === 'run' ? {run_ids: ids} : null;
    const family = maintenanceSupports('maintenance_family');
    const preview = seeds ? await request(family ? '/maintenance/family/preview' : '/maintenance/models/preview', seeds) : null;
    confirmRemoval({entries, preview, seeds}, kind);
  } catch (error) {
    showNotice('maintenance-error', error.message);
  } finally {
    maintenance.busy = false;
    renderMaintenanceSelection();
  }
});
function confirmRemoval(confirmation, kind) {
  const {entries, preview} = confirmation;
  if (confirmation.seeds && (!preview?.preview_id || !preview.items?.length)) {
    throw new Error('無法確認關聯項目，請重新整理後再試。');
  }
  const labels = {model: '模型', 'training-checkpoint': '訓練 Checkpoint',
    'research-checkpoint': '研究 Checkpoint', study: '研究紀錄', run: '實驗紀錄'};
  const items = preview?.items ?? entries;
  $('maintenance-confirm-items').replaceChildren(...items.map((entry) => {
    const label = maintenanceLabel(entry);
    const checkpoints = entry.checkpoint_count ? ` · 含 ${number(entry.checkpoint_count)} 份研究 Checkpoint` : '';
    return node('li', preview ? `${labels[entry.kind] || entry.kind} · ${label}${checkpoints}` : label);
  }));
  $('maintenance-confirm-message').textContent = preview
    ? `選定的${kind === 'run' ? '實驗' : '模型'}及關聯項目共 ${items.length} 項，將一起移到維護回收區。`
    : `已勾選的 ${number(entries.length)} 項將移到維護回收區。`;
  maintenance.confirmation = confirmation;
  $('maintenance-confirm').returnValue = 'cancel';
  $('maintenance-confirm').showModal();
}

$('maintenance-confirm').addEventListener('close', async ({target}) => {
  const confirmation = maintenance.confirmation;
  maintenance.confirmation = null;
  if (target.returnValue !== 'delete' || !confirmation) return;
  if (!confirmation.sidebar) return applyMaintenance('delete', confirmation.entries, confirmation);
  const {seeds, preview} = confirmation;
  maintenance.busy = true;
  renderMaintenanceSelection();
  try {
    const result = await request('/maintenance/family/delete', {...seeds, preview_id: preview.preview_id});
    showRunListStatus(`已將 ${result.items.length} 項移到維護回收區。`);
    if (state.view === 'maintenance') await refreshMaintenance();
    await refresh();
  } catch (error) {
    showRunListStatus(error.message, true);
  } finally {
    maintenance.busy = false;
    renderMaintenanceSelection();
  }
});

adaptiveForm.addEventListener('input', ({target}) => {
  if (target.name === 'device' && target.checked) {
    for (const input of adaptiveForm.querySelectorAll('[name="device"]')) {
      if ((input.value === 'cpu') !== (target.value === 'cpu')) input.checked = false;
    }
  }
  updateAdaptiveSettings();
});
adaptiveForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (sourceVersionPending('adaptive-source')) return;
  const [source, id] = pickSource('adaptive-source');
  if (source === 'resume') {
    await adaptiveMutation(`/adaptive/${encodeURIComponent(id)}/resume`, {}, 'adaptive-form-error');
    return;
  }
  if (source && !state.session?.capabilities.includes('adaptive_weight_sources')) {
    showNotice('adaptive-form-error', adaptiveSourceUpgrade);
    return;
  }
  const devices = Array.from(adaptiveForm.querySelectorAll('[name="device"]:checked'), (input) => input.value);
  if (!devices.length) return showNotice('adaptive-form-error', '請勾選至少一個運算裝置。');
  const staged = field(adaptiveForm, 'mode').value === 'shape-comparison';
  if (staged && source) return showNotice('adaptive-form-error', 'FFN 階段比較請將訓練來源改為建立新模型。');
  const payload = {devices};
  if (source) payload[{model: 'model_id', run: 'checkpoint_run_id', research: 'research_checkpoint_id'}[source]] = id;
  if (study.manualShape) payload.manual_model_shape = study.manualShape;
  if (study.shapeStrategies?.length) payload.shape_strategies = study.shapeStrategies;
  const preserve = field(adaptiveForm, 'preserve_source_weights');
  if (!preserve.disabled && preserve.checked) payload.preserve_source_weights = true;
  const speed = field(adaptiveForm, 'tune_throughput');
  if (!speed.disabled && speed.checked) {
    payload.tune_throughput = true;
    payload.throughput_parameter_limit = Number(field(adaptiveForm, 'throughput_parameter_limit').value);
  }
  for (const name of ['name', 'mode', 'precision']) payload[name] = field(adaptiveForm, name).value;
  for (const name of ['steps_per_round', 'population', 'growth_patience', 'seed', 'data_seed']) {
    payload[name] = Number(field(adaptiveForm, name).value);
  }
  const rounds = field(adaptiveForm, 'rounds').value;
  payload.rounds = rounds === '' ? null : Number(rounds);
  if (state.session?.capabilities.includes('adaptive_training_parameters')) {
    const maxSteps = field(adaptiveForm, 'max_steps');
    payload.max_steps = maxSteps.disabled || maxSteps.value === '' ? null : maxSteps.valueAsNumber;
    for (const name of ['learning_rate', 'validation_every', 'accumulation_steps', 'batch_size']) {
      payload[name] = field(adaptiveForm, name).valueAsNumber;
    }
    if (payload.learning_rate <= 0) return showNotice('adaptive-form-error', '學習率須大於 0。');
  }
  if (state.session?.capabilities.includes('adaptive_shape_search')) {
    for (const name of ['allow_growth', 'allow_pruning']) {
      const option = field(adaptiveForm, name);
      if (!option.disabled) payload[name] = option.checked;
    }
  }
  const advanced = field(adaptiveForm, 'advanced_shape_search');
  if (staged || (!advanced.disabled && advanced.checked)) {
    payload.advanced_shape_search = true;
    const lossless = field(adaptiveForm, 'lossless_expansion');
    if (!lossless.disabled && lossless.checked) payload.lossless_expansion = true;
    const operatorMode = field(adaptiveForm, 'operator_mode');
    if (!operatorMode.disabled) payload.operator_mode = operatorMode.value;
    if (staged) payload.staged_ffn_hidden = Number(field(adaptiveForm, 'staged_ffn_hidden').value);
    for (const name of adaptiveAdvancedFields) {
      const option = field(adaptiveForm, name);
      if (!option.disabled && option.value !== '') payload[name] = Number(option.value);
    }
  }
  if (state.session?.capabilities.includes('adaptive_evaluation_sources')) {
    for (const name of Object.keys(adaptiveDatasetDefaults)) {
      const selected = field(adaptiveForm, name).value;
      if (selected) payload[name] = selected;
    }
  }
  if (state.session?.capabilities.includes('adaptive_evaluation_notes')) {
    for (const name of Object.keys(adaptiveNoteLabels)) {
      const text = field(adaptiveForm, name).value.trim();
      if (text) payload[name] = text;
    }
  }
  await adaptiveMutation('/adaptive', payload, 'adaptive-form-error');
});
$('adaptive-source').addEventListener('change', syncAdaptiveSource);
$('training-workflow').addEventListener('change', syncTrainingWorkflow);
$('adaptive-strategy-preview').addEventListener('change', renderAdaptiveStrategyExample);
field(adaptiveForm, 'filter_shape_strategies').addEventListener('invalid', () => {
  $('adaptive-strategies').open = true;
});
$('adaptive-shape-branch').addEventListener('change', renderAdaptiveRoundDiagram);
for (const name of Object.keys(adaptiveDatasetDefaults)) {
  field(adaptiveForm, name).addEventListener('change', ({target}) => {
    const other = field(adaptiveForm, name === 'target_validation_dataset' ? 'final_test_dataset' : 'target_validation_dataset');
    if (adaptiveFactorDataset(target.value)) other.value = target.value;
    else if (adaptiveFactorDataset(other.value)) other.value = '';
    updateAdaptiveEvaluationHelp();
    if (study.sources) updateAdaptiveSources(study.sources);
    updateAdaptiveSettings();
  });
}
$('adaptive-study').addEventListener('change', ({target}) => {
  study.selected = target.value;
  study.window = 0;
  const card = cards.adaptive.get(study.selected);
  if (card) card.element.open = true;
  void refreshAdaptive();
});
$('adaptive-round').addEventListener('change', ({target}) => {
  study.window = Number(target.value);
  void refreshAdaptive();
});
for (const action of ['pause', 'resume', 'finish']) {
  $(`adaptive-${action}`).addEventListener('click', () => {
    if (study.selected) void adaptiveMutation(`/adaptive/${encodeURIComponent(study.selected)}/${action}`, {}, 'adaptive-error');
  });
}

document.querySelector('.navigation').addEventListener('click', (event) => {
  const button = event.target.closest('[data-view]');
  if (button) {
    showView(button.dataset.view);
    window.scrollTo(0, 0);
  }
});
$('run-list').addEventListener('click', async (event) => {
  const archiveId = event.target.closest('[data-archive]')?.dataset.archive;
  if (archiveId) { await archiveRun(archiveId); return; }
  const deleteId = event.target.closest('[data-delete]')?.dataset.delete;
  if (deleteId) { await deleteRunRecord(deleteId); return; }
  const unarchiveId = event.target.closest('[data-unarchive]')?.dataset.unarchive;
  if (unarchiveId) { await unarchiveRun(unarchiveId); return; }
  const run = event.target.closest('[data-run]')?.dataset.run;
  if (!run) return;
  state.selected = run;
  state.follow = false;  // a manual pick pins the monitor to that experiment
  state.detail = null;
  syncRunListSelection();  // 立刻變色，不等 refresh
  showView('training');
  renderMonitor();
  revealMonitor();
  await refresh();
});
$('run-search').addEventListener('input', () => {
  if (state.session) renderHistory(state.session);
});
$('archive-toggle').addEventListener('click', () => {
  state.archivedShown = !state.archivedShown;
  $('run-search').value = '';
  setPanelExpanded(document.querySelector('[data-panel-toggle="history-title"]'), true);
  renderHistory(state.session);
  $('run-list').scrollTop = 0;
});
$('plan-edit').addEventListener('click', () => {
  setTrainingSettings(true);
  field(training, 'steps').focus();
});
$('retry').addEventListener('click', refresh);
$('benchmark-split').addEventListener('change', renderBenchmark);
$('compare-run').addEventListener('change', async (event) => {
  const id = ++comparisonRequestId;
  const source = event.target.value;
  comparison = null;
  renderBenchmark();
  if (!source) { showNotice('compare-note', ''); return; }
  showNotice('compare-note', '正在載入對照實驗…');
  try {
    const detail = await request(`/runs/${encodeURIComponent(source)}`);
    if (id !== comparisonRequestId || $('compare-run').value !== source) return;
    comparison = detail;
    showNotice('compare-note', detail.benchmark ? '' : '這個實驗沒有可比較的評測結果。');
    renderBenchmark();
  } catch (error) {
    if (id === comparisonRequestId) showNotice('compare-note', error.message);
  }
});
function openRunTest(id) {
  const model = state.session.models.find((entry) => entry.run_id === id && entry.latest);
  if (!model) return;
  renderSourceVersions('model-select', model.id);
  resetResult();
  showView('testing');
}

$('run-controls').addEventListener('click', async (event) => {
  const button = event.target.closest('[data-action]');
  if (!button || !state.selected) return;
  if (button.dataset.action === 'test') {
    openRunTest(state.selected);
    return;
  }
  if (button.dataset.action === 'loop') {
    const loop = state.session?.autoresearch;
    $('loop-confirm-message').textContent = `autoresearch 帳本已有 ${number(loop?.trial_count || 0)} 輪探測。`
      + '寫入停止要求後，迴路會在下一輪邊界停下；正在跑的這輪會先跑完。';
    $('loop-confirm').returnValue = 'cancel';
    $('loop-confirm').showModal();
    return;
  }
  if (button.dataset.action === 'resume' && state.session.capabilities?.includes('checkpoint_resume')) {
    openResume();
    return;
  }
  button.disabled = true;
  try {
    await request('/runs/' + encodeURIComponent(state.selected) + '/' + button.dataset.action, {});
    await refresh();
  } catch (error) {
    showNotice('training-message', error.message);
  } finally {
    button.disabled = button.dataset.action === 'save' && !!state.detail?.save_pending;
  }
});
$('loop-confirm').addEventListener('close', async ({target}) => {
  if (target.returnValue !== 'stop') return;
  try {
    const status = await request('/autoresearch/stop', {});
    showNotice('training-message', status.control === 'stop'
      ? '已寫入研究迴路停止要求（runs/autoresearch/run.control）：下一輪邊界會停下。' : '停止要求已清除。');
    await refresh();
  } catch (error) {
    showNotice('training-message', error.message);
  }
});
$('resume-close').addEventListener('click', () => resumeDialog.close());
resumeDialog.addEventListener('close', () => { ++checkpointRequestId; });
$('resume-source').addEventListener('change', () => {
  if (resumeDialog.open) void loadCheckpoint();
});
resumeForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if ($('resume-submit').disabled) return;
  const {run, steps} = Object.fromEntries(new FormData(resumeForm));
  $('resume-source-group').disabled = true;
  $('resume-source').disabled = true;
  $('resume-fields').disabled = true;
  $('resume-submit').disabled = true;
  try {
    await request(`/runs/${encodeURIComponent(run)}/resume`, {
      steps: steps === '' ? null : Number(steps), ...resumeGpus.configuration(),
    });
    resumeDialog.close();
    state.selected = run;
    state.detail = null;
    await refresh();
  } catch (error) {
    showNotice('resume-error', error.message);
    $('resume-fields').disabled = false;
    $('resume-submit').disabled = false;
  } finally {
    $('resume-source-group').disabled = false;
    $('resume-source').disabled = false;
  }
});
$('download-snapshot').addEventListener('click', () => {
  if (!currentSnapshot) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(currentSnapshot)], {type: 'application/json'}));
  const link = node('a');
  link.href = url;
  link.download = 'neurorsa-snapshot-loop-' + currentSnapshot.loop + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
function setPanelExpanded(toggle, expand) {
  const body = $(toggle.getAttribute('aria-controls'));
  body.hidden = !expand;
  body.parentElement.classList.toggle('panel-collapsed', !expand);
  toggle.setAttribute('aria-expanded', String(expand));
  toggle.textContent = expand ? '收合' : '展開';
  toggle.setAttribute('aria-label', `${toggle.textContent}${$(toggle.dataset.panelToggle).textContent}`);
}
for (const toggle of document.querySelectorAll('[data-panel-toggle]')) {
  const body = $(toggle.getAttribute('aria-controls'));
  setPanelExpanded(toggle, !body.hidden);
  toggle.addEventListener('click', () => setPanelExpanded(toggle, body.hidden));
}
$('training-settings-collapse').addEventListener('click', () => {
  setTrainingSettings(false);
  $('training-settings-toggle').focus();
});
$('training-settings-toggle').addEventListener('click', () => {
  setTrainingSettings(true);
  $('training-settings-collapse').focus();
});
training.addEventListener('invalid', () => {
  if ($('training-settings').hidden) setTrainingSettings(true);
}, true);
training.addEventListener('input', (event) => {
  if (event.target === field(training, 'dataset')) {
    applyDatasetCapacity(event.target.value);
    const batch = field(training, 'batch_size');
    if (event.target.value && Number(batch.value) === state.session?.defaults.batch_size) batch.value = 1;
  }
  updateEstimates();
});
training.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!state.session || legacyStudioBusy() || state.starting
      || sourceVersionPending('training-source')) return;
  showNotice('form-error', '');
  const [source, id] = pickTrainingSource();
  if (source === 'run') {
    openResume(id);
    return;
  }
  const original = trainingSourceArchitecture();
  if (source && !original) return;
  state.starting = true;
  updateRunList(state.session);
  const payload = trainingGpus.configuration();
  for (const [key, value] of new FormData(training)) {
    if (Object.hasOwn(payload, key)) continue;
    if (Object.hasOwn(state.session.defaults, key) &&
        (!['h0_alpha', 'ffn_hidden', 'attention_hidden'].includes(key) || value !== '')) {
      if (key === 'steps') payload[key] = value === '' ? null : Number(value);
      else if (key === 'dataset') payload[key] = value || null;
      else payload[key] = ['name', 'precision', 'kind', 'sampling'].includes(key) ? value : Number(value);
    }
  }
  if (payload.kind === 'mlp') payload.heads = 1;
  if (payload.kind && payload.kind !== 'looped') payload.loops = 1;
  if (original) {
    const target = Number(field(training, 'modulus_bits').value);
    const manual = field(training, 'manual_training_shape');
    if (!manual.disabled && manual.checked) {
      payload.manual_model_shape = Object.fromEntries(adaptiveShapeFields.filter((key) => !field(training, key).disabled)
        .map((key) => [key, payload[key]]));
      for (const key of adaptiveShapeFields) delete payload[key];
    }
    Object.assign(payload, original, {modulus_bits: target});
    payload[source === 'transfer' ? 'checkpoint_run_id' : 'model_id'] = id;
    if (state.session.capabilities.includes('capacity_transfer')) payload.target_modulus_bits = target;
  }
  try {
    const run = await request('/runs', payload);
    state.selected = run.id;
    state.detail = {...run, training: payload, loss: [], step: 0};
    renderMonitor();
    revealMonitor();
  } catch (error) {
    if ($('training-settings').hidden) setTrainingSettings(true);
    showNotice('form-error', error.message);
    $('form-error').focus();
  } finally {
    state.starting = false;
    updateTrainingButton();
    await refresh();
  }
});
$('training-source').addEventListener('change', () => {
  $('training-checkpoint-action').value = 'run';
  void syncTrainingSource();
});
$('training-checkpoint-action').addEventListener('change', syncTrainingSource);

for (const id of ['training-source', 'adaptive-source', 'model-select', 'resume-source']) {
  $(`${id}-group`).addEventListener('change', () => renderSourceVersions(id));
}

$('test-task').addEventListener('change', updateOperands);
$('model-select').addEventListener('change', () => {
  resetResult();
  selectModelInfo();
});
testing.addEventListener('input', ({target}) => {
  if (!['model-select', 'model-select-group'].includes(target.id)) resetResult();
});
testing.addEventListener('submit', async (event) => {
  event.preventDefault();
  const model = $('model-select').value;
  if (!model || state.testing) return;
  const id = ++testId;
  state.testing = true;
  $('test-button').disabled = true;
  showNotice('test-error', '');
  renderInspection(null);
  badge($('result-status'), '運算中', 'running');
  const version = sourceMenus.get('model-select').find(({value}) => value === model);
  const name = `${sizedModelLabel(version.name, version.parameters)} · ${version.label}`;
  const known = operands[$('test-task').value];
  const payload = Object.fromEntries(['a', 'b', 'c'].map((key) => [key, known.includes(key) ? field(testing, key).value.trim() : null]));
  const snapshotLoop = field(testing, 'snapshot_loop').value;
  const snapshotFile = field(testing, 'snapshot_file').files[0];
  const inspect = field(testing, 'inspect').checked || snapshotLoop !== '' || !!snapshotFile;
  try {
    const route = `/models/${encodeURIComponent(model)}`;
    const result = await request(`${route}/solve`, payload);
    if (id !== testId) return;
    renderResult(result, name);
    if (inspect) {
      const options = {...payload};
      if (snapshotLoop !== '') options.snapshot_loop = Number(snapshotLoop);
      if (snapshotFile) {
        const arch = state.session.models.find(({id}) => id === model)?.architecture;
        const tokens = 2 * (arch?.modulus_bits || 16) + 1 + (arch?.state_slots || 0);
        const tensorLimit = 4 * Math.ceil((tokens * (arch?.hidden || 0) * 4 + 1024) / 3);
        if (snapshotFile.size > Math.max(100000, tensorLimit) + 4096) throw new Error('快照大小超出所選模型的容量。');
        try {
          options.restore = JSON.parse(await snapshotFile.text());
        } catch {
          throw new Error('無法讀取快照，請選擇此模型匯出的 JSON 檔案。');
        }
        if (!options.restore || typeof options.restore !== 'object' || Array.isArray(options.restore)) {
          throw new Error('快照格式不正確，請重新匯出。');
        }
      }
      const details = await request(`${route}/inspect`, options);
      if (id === testId) renderInspection(details);
    }
  } catch (error) {
    if (id === testId) {
      showNotice('test-error', error.message);
      if ($('result-status').classList.contains('running')) badge($('result-status'), '測試失敗', 'failed');
    }
  } finally {
    if (id === testId) {
      state.testing = false;
      $('test-button').disabled = !$('model-select').value;
    }
  }
});

const canvas = $('loss-chart');
new ResizeObserver(() => drawChart()).observe(canvas);
window.addEventListener('resize', () => drawChart());
canvas.addEventListener('pointermove', (event) => {
  if (!chartLayout) return;
  const offset = event.clientX - canvas.getBoundingClientRect().left;
  const {points, x, width} = chartLayout;
  const point = points.reduce((nearest, next) => Math.abs(x(next.step) - offset) < Math.abs(x(nearest.step) - offset) ? next : nearest);
  const tooltip = $('chart-tooltip');
  tooltip.textContent = `步數 ${number(point.step)}\n分類 ${decimal(chartLoss(point, 'classification_loss'))}\n數值 ${decimal(chartLoss(point, 'numeric_loss'))}`;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.max(0, Math.min(width - tooltip.offsetWidth, offset + 8))}px`;
  tooltip.style.top = '12px';
});
canvas.addEventListener('pointerleave', () => { $('chart-tooltip').hidden = true; });

// ============ 自迴路 Autoloop：cron 驅動的兩條自轉（監控／控制／調整）============
const autoloop = {rendered: '', evolveConfig: null, evolveLoading: false, touched: false, busy: false,
  devices: [], prefer: ''};

async function autoloopRequest(path, method, payload) {
  const options = {cache: 'no-store', method};
  if (method !== 'GET') {   // fetch 不允許 GET 帶 body
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(payload ?? {});
  }
  const response = await fetch(`/studio/api${path}`, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const details = data?.detail;
    const message = Array.isArray(details)
      ? details.map(({loc, msg}) => `${(loc || []).slice(-2).join('.')} · ${msg}`).join('。')
      : details;
    throw new Error(typeof message === 'string' && message ? message : `自迴路操作失敗（${response.status}）`);
  }
  return data;
}

const autoloopText = (value, unit = '') =>
  value === null || value === undefined || value === '' ? '—' : `${value}${unit}`;
const autoloopDuration = (minutes) => !Number.isFinite(minutes) ? '—'
  : minutes >= 90 ? `${(minutes / 60).toFixed(1)} 小時` : `${Math.round(minutes)} 分鐘`;

function autoloopLoopState(loop) {
  if (loop?.control === 'pause') return {text: loop.running ? '已要求暫停' : '已暫停', tone: 'pending'};
  if (loop?.control === 'stop') return {text: loop.running ? '已要求停止' : '已停止', tone: 'disconnected'};
  if (loop?.running) return {text: '執行中', tone: 'running'};
  if (loop?.enabled === false) return {text: '已停用', tone: 'pending'};
  if (!loop?.available) return {text: '尚無紀錄', tone: 'pending'};
  if (loop.status === 'completed') return {text: '已完成', tone: 'completed'};
  return {text: '等待排程', tone: ''};
}

function autoloopFact(id, text) {
  const element = $(id);
  if (element && element.textContent !== text) element.textContent = text;
}

function renderAutoloop(data, session) {
  if (!data) return;
  autoloop.devices = (session?.devices || []).filter(({id}) => id.startsWith('cuda:'));
  const tuning = data.tuning || {};
  const evolve = data.evolve || {};
  const lease = data.lease || {};
  badge($('autoloop-status'), lease.held ? `GPU 被 ${lease.loop === 'evolve' ? '進化' : '調參'} 佔用`
    : (tuning.running || evolve.running) ? '自迴路運作中' : '待命',
    lease.held || tuning.running || evolve.running ? 'running' : '');
  autoloopFact('autoloop-lease', lease.held
    ? `${lease.loop === 'evolve' ? '進化迴路' : '調參迴路'} 持有 GPU 租約（PID ${number(lease.pid)} · ${autoloopText(lease.device === null ? null : `cuda:${lease.device}`)}），已使用 ${autoloopDuration(lease.age_minutes)}，上限 ${autoloopDuration(lease.max_age_minutes)}。`
    : lease.owner_alive
      ? `GPU 租約已到期，原程序 PID ${number(lease.pid)} 仍在執行。請確認 GPU 使用情況。`
      : lease.pid ? `原程序 PID ${number(lease.pid)} 已結束，租約紀錄仍在。` : '目前沒有 GPU 租約。');
  badge($('autoloop-tuning-state'), autoloopLoopState(tuning).text, autoloopLoopState(tuning).tone);
  badge($('autoloop-evolve-state'), autoloopLoopState(evolve).text, autoloopLoopState(evolve).tone);
  autoloopFact('autoloop-tuning-control', tuning.control ? `寫入 \`stop\`／\`pause\`（目前：${tuning.control}）` : '無旗標');
  autoloopFact('autoloop-tuning-runner', tuning.runner_alive ? `執行中（PID ${number(tuning.runner_pid)}）` : '未執行');
  autoloopFact('autoloop-tuning-device', tuning.running ? `cuda:${tuning.device}（執行中）`
    : tuning.device === null || tuning.device === undefined ? '—' : `cuda:${tuning.device}（上次執行）`);
  autoloopFact('autoloop-tuning-trials', `${number(tuning.trial_count)} 筆（升格 ${number(tuning.promoted_count)} · 待升格 ${number(tuning.pending_count)}）`);
  autoloopFact('autoloop-tuning-best', tuning.best_primary === null || tuning.best_primary === undefined ? '—'
    : `${decimal(tuning.best_primary)} · 閘門 ${tuning.contract?.gate_block || 'A'}`);
  autoloopFact('autoloop-tuning-contract', `${number(tuning.contract?.cycles)} 輪 × ${number(tuning.contract?.budget_seconds)} 秒／trial · 上限 ${number(tuning.contract?.max_minutes)} 分鐘 · ${tuning.contract?.proposer || '—'}`);
  showNotice('autoloop-tuning-hint', `帳本 ${autoloopDuration(tuning.ledger_age_minutes)}前更新，卡住警戒 ${autoloopDuration(tuning.stall_minutes || data.config?.tuning?.stall_minutes)}。基線 dev exact_match 全為 0 時，升格只看 gate Δ（見帳本 contract）。`);
  autoloopFact('autoloop-evolve-control', evolve.control ? `控制檔旗標：${evolve.control}（按「解除旗標」後才可再次啟動）` : '無旗標');
  autoloopFact('autoloop-evolve-rounds', `${number(evolve.rounds)} 輪${evolve.last_round?.round != null ? ` · 最近第 ${number(evolve.last_round.round)} 輪 ${evolve.last_round.action || ''}` : ''}`);
  autoloopFact('autoloop-evolve-incumbent', autoloopText(evolve.incumbent));
  autoloopFact('autoloop-evolve-score', `${decimal(evolve.peak_score)}／dev ${decimal(evolve.dev_exact_match)}${Number.isFinite(evolve.plateau) ? ` · 停臺 ${number(evolve.plateau)} 輪` : ''}${Number.isFinite(evolve.rollbacks) ? ` · 回滾 ${number(evolve.rollbacks)}` : ''}`);
  autoloopFact('autoloop-evolve-parameters', number(evolve.parameters));
  autoloopFact('autoloop-evolve-live', evolve.live_round
    ? `第 ${number(evolve.live_round.round)} 輪 · ${evolve.live_round.phase || '—'} · ${(evolve.live_round.branches || []).join('、')}（${(evolve.live_round.planned_steps || []).map((step) => number(step)).join('、')} 步）· ${autoloopDuration(evolve.live_round.age_minutes)}前更新`
    : `狀態 ${evolve.status || '—'}${evolve.report?.stop_reason ? ` · 停止原因 ${evolve.report.stop_reason}` : ''}`);
  showNotice('autoloop-evolve-hint', `落盤 ${number(evolve.disk_gb)} GB／上限 ${number(evolve.max_disk_gb)} GB · 設定檔 ${evolve.config_file || '—'} · 輸出 ${evolve.output || '—'}`);
  renderAutoloopTrials(tuning);
  renderAutoloopRounds(evolve);
  if (!autoloop.touched) autoloopFillKnobs(data);
}

function renderAutoloopTrials(tuning) {
  const rows = tuning.latest_trials || [];
  showNotice('autoloop-trials-note', rows.length ? `帳本 ${autoloopDuration(tuning.ledger_age_minutes)}前更新 · 最近 ${rows.length} 筆（primary 全為 0 時看 gate Δ 與 decision）` : '');
  const html = rows.map((row) => `<tr><td>${esc(row.trial_id)}</td><td>${esc(row.role)}</td><td>${esc(row.changed_key)}</td>`
    + `<td>${esc(row.after_value)}</td><td>${esc(row.seed)}</td><td>${esc(row.primary)}</td>`
    + `<td>${esc(row.delta_primary)}</td><td class="${String(row.decision).toLowerCase() === 'promoted' ? 'autoloop-promoted' : ''}">${esc(row.decision)}</td></tr>`).join('');
  const body = $('autoloop-trials-rows');
  if (body.innerHTML !== html) body.innerHTML = html || '<tr><td colspan="8">尚無 trial。</td></tr>';
}

function renderAutoloopRounds(evolve) {
  const rows = evolve.branches || [];
  const last = evolve.last_round || {};
  showNotice('autoloop-rounds-note', rows.length
    ? `第 ${number(last.round)} 輪 · 動作 ${last.action || '—'} · 親本 ${last.parent || '—'} · 採納 ${last.adopted || '—'}` : '');
  const html = rows.map((branch) => {
    const knobs = branch.knobs || {};
    return `<tr><td>${esc(branch.branch)}</td><td>${esc(branch.status)}</td><td>${decimal(branch.dev_exact_match)}</td>`
      + `<td>${number(branch.parameters)}</td><td>${esc(knobs.learning_rate ?? '—')}</td>`
      + `<td>${esc(knobs.numeric_weight ?? '—')}</td><td>${esc(knobs.replay_ratio ?? '—')}</td>`
      + `<td>${number(branch.steps)}</td><td>${number(Math.round((branch.seconds || 0) * 10) / 10)}</td></tr>`;
  }).join('');
  const body = $('autoloop-rounds-rows');
  if (body.innerHTML !== html) body.innerHTML = html || '<tr><td colspan="9">尚無進化輪。</td></tr>';
}

const AUTOLOOP_KNOBS = [
  ['autoloop-tuning-enabled', (config) => config.tuning.enabled, (payload, value) => { payload.tuning.enabled = value; }],
  ['autoloop-cycles', (config) => config.tuning.cycles, (payload, value) => { payload.tuning.cycles = value; }],
  ['autoloop-budget', (config) => config.tuning.budget_seconds, (payload, value) => { payload.tuning.budget_seconds = value; }],
  ['autoloop-max-minutes', (config) => config.tuning.max_minutes, (payload, value) => { payload.tuning.max_minutes = value; }],
  ['autoloop-proposer', (config) => config.tuning.proposer, (payload, value) => { payload.tuning.proposer = value; }],
  ['autoloop-stall', (config) => config.tuning.stall_minutes, (payload, value) => { payload.tuning.stall_minutes = value; }],
  ['autoloop-evolve-enabled', (config) => config.evolve.enabled, (payload, value) => { payload.evolve.enabled = value; }],
  ['autoloop-evolve-max-disk', (config) => config.evolve.max_disk_gb, (payload, value) => { payload.evolve.max_disk_gb = value; }],
  ['autoloop-evolve-stall', (config) => config.evolve.stall_minutes, (payload, value) => { payload.evolve.stall_minutes = value; }],
  ['autoloop-min-vram', (config) => config.resources.min_free_vram_gb, (payload, value) => { payload.resources.min_free_vram_gb = value; }],
  ['autoloop-min-disk', (config) => config.resources.min_disk_gb, (payload, value) => { payload.resources.min_disk_gb = value; }],
  ['autoloop-lease-age', (config) => config.resources.lease_max_age_minutes, (payload, value) => { payload.resources.lease_max_age_minutes = value; }],
];
const EVOLVE_KNOBS = [
  ['evolve-rounds', 'rounds'], ['evolve-steps', 'steps_per_round'], ['evolve-population', 'population'],
  ['evolve-gate-tolerance', 'gate_tolerance'],
];
const EVOLVE_LEARNING_KNOBS = [['evolve-lr', 'learning_rate'], ['evolve-batch', 'batch_size']];


// 偏好顯卡：抄既有設定區的裝置群組（deviceLabel＋即時 VRAM），語意改成「偏好」而非「選卡」。
function autoloopDeviceCards() { return autoloop.devices; }
function autoloopFreeMib(card) {
  const total = typeof card?.vram_total_mib === 'number' ? card.vram_total_mib : 0;
  return Math.max(0, total - (typeof card?.vram_used_mib === 'number' ? card.vram_used_mib : 0));
}
function autoloopPreferredOptions(prefer) {
  const cards = autoloopDeviceCards();
  const options = [{value: '', label: '不指定（挑 free VRAM 最大的卡）'}];
  for (const card of cards) options.push({value: String(card.label || '').trim(), label: deviceLabel(card), card});
  const known = new Set(options.map(({value}) => value));
  if (prefer && !known.has(prefer)) {
    // 舊設定檔的字串（例如「5070」）不能靜默丟掉：列成自訂偏好，並標示目前有没有卡符合。
    const hits = cards.filter(({label}) => String(label).includes(prefer)).map(({id}) => id.toUpperCase());
    options.push({value: prefer, label: `自訂偏好「${prefer}」${hits.length ? ` · 目前符合 ${hits.join('、')}` : ' · 目前沒有卡符合'}`});
  }
  return options;
}
function autoloopPickIndex(options) {
  // 與發車器同一規則：先符合偏好，再挑 free VRAM 最大，且要過 min_free_vram_gb 閘門。
  const resources = state.session?.autoloop?.config?.resources;
  const minFree = (resources?.min_free_vram_gb || 0) * 1024;
  const prefer = String(resources?.prefer_model ?? '');
  const ranked = options.map((option, index) => ({index,
    rank: option.card && prefer && String(option.card.label).includes(prefer) ? 0 : 1,
    free: -autoloopFreeMib(option.card), card: option.card}))
    .filter(({card}) => card && autoloopFreeMib(card) >= minFree)
    .sort((left, right) => left.rank - right.rank || left.free - right.free);
  return ranked.length ? ranked[0].index : -1;
}
function syncAutoloopPreferred(prefer) {
  const group = $('autoloop-prefer-model');
  const options = autoloopPreferredOptions(prefer);
  const inventory = JSON.stringify(options.map(({value}) => value));
  const focused = group.contains(document.activeElement) ? document.activeElement.value : null;
  if (group.dataset.inventory !== inventory) {
    group.replaceChildren(...options.map(({value, label, card}) => {
      const input = node('input');
      input.type = 'radio';
      input.name = 'autoloop-prefer-model';
      input.value = value;
      const choice = node('label', null, 'checkbox');
      const description = node('span', label);
      if (card) {
        const usage = node('span', `VRAM ${vramUsage(card)}`, 'device-vram');
        usage.dataset.cudaDevice = card.id;
        description.append(usage);
      }
      description.append(node('span', '', 'device-prefer-hint'));
      choice.append(input, description);
      return choice;
    }));
    group.dataset.inventory = inventory;
  }
  const inputs = [...group.querySelectorAll('input')];
  const current = prefer ?? autoloop.prefer ?? '';
  for (const input of inputs) input.checked = input.value === current;
  if (!inputs.some((input) => input.checked) && inputs.length) inputs[0].checked = true;
  const pick = autoloopPickIndex(options);
  inputs.forEach((input, index) => {
    const hints = [];
    if (options[index].card) hints.push(`${number(autoloopFreeMib(options[index].card))} MiB 可用`);
    if (index === pick) hints.push('預計使用');
    const hint = input.parentElement.querySelector('.device-prefer-hint');
    const text = hints.length ? ` · ${hints.join(' · ')}` : '';
    if (hint.textContent !== text) hint.textContent = text;
  });
  autoloop.prefer = current;
  if (focused) inputs.find((input) => input.value === focused)?.focus();
  if (state.session?.devices) updateVramUsage(state.session.devices);
}
function autoloopPreferredValue() {
  const checked = document.querySelector('#autoloop-prefer-model input:checked');
  return checked ? checked.value : '';
}

function autoloopFillKnobs(data) {
  const config = data.config;
  const payload = {tuning: {}, evolve: {}, resources: {}};
  if (!config?.tuning || !config.evolve || !config.resources) return fillEvolveKnobs();
  autoloop.prefer = config.resources.prefer_model;
  syncAutoloopPreferred(autoloop.prefer);
  for (const [id, read, write] of AUTOLOOP_KNOBS) {
    const element = $(id);
    const value = read(config);
    if (element.type === 'checkbox') element.checked = !!value;
    else if (String(element.value) !== String(value)) element.value = value;
    write(payload, element.type === 'checkbox' ? element.checked : element.value);
  }
  fillEvolveKnobs();
}

function fillEvolveKnobs() {
  const study = autoloop.evolveConfig;
  if (!study?.config) return;
  for (const [group, nested] of [[EVOLVE_KNOBS, false], [EVOLVE_LEARNING_KNOBS, true]]) {
    for (const [id, key] of group) {
      const value = nested ? study.config.learning?.[key] : study.config[key];
      const element = $(id);
      const text = value === null || value === undefined ? '' : String(value);
      if (String(element.value) !== text) element.value = text;
    }
  }
}

function autoloopKnobPayload() {
  const payload = {tuning: {}, evolve: {}, resources: {}};
  for (const [id, read, write] of AUTOLOOP_KNOBS) {
    const element = $(id);
    if (element.type === 'checkbox') write(payload, element.checked);
    else if (element.value !== '') write(payload, element.type === 'number' ? Number(element.value) : element.value);
  }
  payload.resources.prefer_model = autoloopPreferredValue();   // 由現測的顯卡群組取值
  return payload;
}

function autoloopEvolvePayload() {
  const payload = {};
  for (const [id, key] of [...EVOLVE_KNOBS, ...EVOLVE_LEARNING_KNOBS]) {
    const element = $(id);
    if (element.value === '') {
      if (id === 'evolve-rounds') payload[key] = null;   // 留空＝無限輪
      continue;
    }
    payload[key] = element.type === 'number' ? Number(element.value) : element.value;
  }
  return payload;
}

async function autoloopAct(loop, action, button) {
  if (autoloop.busy) return;
  autoloop.busy = true;
  const label = button.textContent;
  button.disabled = true;
  try {
    const data = await autoloopRequest(`/autoloop/${loop}/${action}`, 'POST');
    state.session = {...state.session, autoloop: data};
    renderAutoloop(data, state.session);
    badge($(loop === 'evolve' ? 'autoloop-evolve-state' : 'autoloop-tuning-state'),
      action === 'launch' ? `已啟動 PID ${number(data.launched?.pid)}（cuda:${data.launched?.device}）`
        : action === 'clear' ? '旗標已清除' : action === 'pause' ? '已要求暫停' : '已要求停止',
      action === 'launch' ? 'running' : action === 'clear' ? '' : (action === 'pause' ? 'pending' : 'disconnected'));
    showNotice('autoloop-error', '');
  } catch (error) {
    showNotice('autoloop-error', `${loop === 'evolve' ? '進化' : '調參'}迴路 ${action} 失敗：${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = label;
    autoloop.busy = false;
  }
}

async function autoloopSaveKnobs(button, stateId) {
  if (autoloop.busy) return;
  autoloop.busy = true;
  button.disabled = true;
  try {
    const data = await autoloopRequest('/autoloop/config', 'PUT', autoloopKnobPayload());
    const next = {...(state.session?.autoloop || {}), config: data.config};
    state.session = {...state.session, autoloop: next};
    autoloopFillKnobs(next);
    badge($(stateId), data.rejected?.length ? `已存檔，拒絕 ${data.rejected.length} 筆` : '已存檔',
      data.rejected?.length ? 'pending' : 'completed');
    showNotice('autoloop-error', data.rejected?.length ? `設定檔已寫入，但這些值被擋掉：${data.rejected.join('；')}` : '');
  } catch (error) {
    showNotice('autoloop-error', `儲存迴路設定失敗：${error.message}`);
  } finally {
    button.disabled = false;
    autoloop.busy = false;
  }
}

async function autoloopSaveEvolve(button) {
  if (autoloop.busy) return;
  autoloop.busy = true;
  button.disabled = true;
  try {
    const data = await autoloopRequest('/autoloop/evolve-config', 'PUT', autoloopEvolvePayload());
    autoloop.evolveConfig = {config: data.config, path: data.path, available: true};
    autoloopFillKnobs(state.session?.autoloop || {});
    showNotice('autoloop-error', '');
    showNotice('autoloop-evolve-hint', `已寫入 ${data.path}（下次啟動時生效，目前執行中的工作沿用原設定）。`);
  } catch (error) {
    showNotice('autoloop-error', `儲存進化設定失敗：${error.message}`);
  } finally {
    button.disabled = false;
    autoloop.busy = false;
  }
}

async function autoloopLoadEvolveConfig() {
  if (autoloop.evolveConfig || autoloop.evolveLoading) return;
  autoloop.evolveLoading = true;
  try {
    autoloop.evolveConfig = await autoloopRequest('/autoloop/evolve-config', 'GET');
    if (!autoloop.touched) autoloopFillKnobs(state.session?.autoloop || {config: autoloop.evolveConfig});
  } catch (error) {
    showNotice('autoloop-error', `讀進化設定失敗：${error.message}`);
  } finally {
    autoloop.evolveLoading = false;
  }
}

function bindAutoloop() {
  for (const button of document.querySelectorAll('#autoloop-panel [data-loop-action]')) {
    button.addEventListener('click', () => autoloopAct(button.dataset.loop, button.dataset.loopAction, button));
  }
  $('autoloop-save').addEventListener('click', (event) => autoloopSaveKnobs(event.currentTarget, 'autoloop-save-state'));
  $('evolve-config-save').addEventListener('click', (event) => autoloopSaveEvolve(event.currentTarget));
  const settings = $('autoloop-settings');
  settings.addEventListener('toggle', () => {
    if (settings.open) void autoloopLoadEvolveConfig();
  }, {once: true});
  // 偏好顯卡的 radio 是動態生成的 → 用事件委派，一次罩住全部控件。
  $('autoloop-settings').addEventListener('input', () => { autoloop.touched = true; });
  $('autoloop-settings').addEventListener('change', (event) => {
    autoloop.touched = true;
    if (event.target?.name === 'autoloop-prefer-model') syncAutoloopPreferred(event.target.value);
  });
}

bindAutoloop();

// 深連結 ?view=adaptive：遠端監控、截圖驗證、直接跳自迴路面板都靠它。
const requestedView = new URLSearchParams(location.search).get('view');
if (['training', 'adaptive', 'testing', 'maintenance'].includes(requestedView)) showView(requestedView);
if (new URLSearchParams(location.search).get('knobs') !== null) $('autoloop-settings').open = true;



updateOperands();
window.setInterval(() => {
  if (state.view === 'adaptive') renderAdaptiveClock(study.detail);
}, 1000);
(async function poll() {
  await refresh();
  const session = state.session;
  window.setTimeout(poll, session?.active_runs?.length || session?.active_adaptives?.length
    || session?.active_run || session?.active_adaptive ? 1250 : 3500);
})();
