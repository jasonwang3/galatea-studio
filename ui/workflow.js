// The diagram follows the worker's current draft, independently of the image being previewed.
const sheetSteps = [
  ["parse", "设定解析", "planner", "读取描述，补全设为自动的角色特征。"],
  ["draw", "画图", "artist", "按本阶段要求绘制三视图，返工时会收到修改意见。"],
  ["measure", "测量", null, "检查三视图的对齐、比例和边缘，生成测量数据。"],
  ["review", "审图", "judge", "对照角色设定和阶段要求评分，给出修改意见。"],
  ["blind", "盲审", "blind", "独立观察图稿，不读取人物设定。按阶段与审图并行。"],
  ["diversity", "身份审核", "diversity", "新角色检查与其他角色的差异，已有角色重创仅核对自身身份。"],
  ["decide", "择优", null, "检查硬性要求和目标分数，选稿、退回画师或等待人工复核。"],
];
const modelSteps = [
  ["recognize", "识别", null, "读取配套的全身和头部定稿，定位轮廓与五官。"],
  ["sculptor", "造型", "sculptor", "根据两张定稿设计初始形体。"],
  ["modeler", "建模", null, "根据造型方案生成网格和材质，应用本轮修正。"],
  ["geometry", "网格检查", null, "检查网格闭合、连通与穿插。"],
  ["shape", "轮廓检查", null, "比对三个角度的轮廓与原图。"],
  ["identity", "角色还原度", "judge", "按头高测量五官，独立比对定稿、骨相和三视图。偏离原型可单独退回修模。"],
  ["vision", "视觉审核", "judge", "审查整体形象与八个解剖区域。"],
  ["decide", "验收", null, "汇总检查结果。通过后进入绑定，有问题时自动退回修模并重新检查。"],
  ["repair", "修模", "repair", "视觉问题交给修模师，本地几何问题由程序校正。"],
  ["rig", "绑定", null, "重建四边面，拟合骨架，检查蒙皮。"],
  ["motion", "动作检查", null, "模拟并检查动作、碰撞和布料形变。"],
];
const staticSteps = [
  ["recognize","识别",null,"核对全身、头部和骨相参考，提取三视图脸型并建立修前参照。"],
  ["modeler","静态精修",null,"生成静态网格与材质，检查接缝、穿插、指趾连接和轮廓。"],
  ["geometry","证据核对",null,"校验局部渲染和模型，避免重复送审。"],
  ["identity","角色还原度","judge","与原型和骨相逐视角比对。"],
  ["face","独立脸型","judge","单独审核额颞、颧颊、下颌、颏部与侧貌。"],
  ["vision","整体与专项","judge","并行审核整体造型和八个解剖专项。"],
  ["decide","静态验收",null,"汇总各项判定，任一项不通过都不能定稿。"],
  ["repair","诊断返修","repair","按证据调整，原因不明或达到总轮数时停止。"],
  ["archive","文件复核",null,"核对原稿、骨相、模型及本轮审图证据。"],
  ["publish","保存定稿",null,"独立保存当前静态模型和审核记录，保留旧版。"],
];
const flowNames = {
  waiting: "等待", running: "运行中", done: "已完成", skipped: "已跳过",
  paused: "已暂停", failed: "中断", retrying: "重试中", "needs-review": "待复核",
};
const iconPaths = {
  parse: "M6 3h9l4 4v14H5V3h1m8 0v5h5M9 12h6m-6 4h4",
  draw: "m15 5 4 4M4 20l5-1L21 7a2 2 0 0 0 0-3l-1-1a2 2 0 0 0-3 0L5 15l-1 5Z",
  measure: "m3 15 12-12 6 6L9 21l-6-6Zm5-5 2 2m1-5 3 3m-9 3 3 3",
  review: "M4 5h16v14H4zM8 12l3 3 5-6",
  blind: "M2 12Q12-3 22 12 12 27 2 12ZM15 12a3 3 0 1 0-6 0 3 3 0 0 0 6 0",
  diversity: "M9 5H4v14h5m6 0h5V5h-5m-3-2v18M6 12h2m8 0h2",
  decide: "M3 12 12 3l9 9-9 9-9-9Zm6 0 2 2 4-4",
  repair: "M4 11a8 8 0 1 1 2 7M4 5v6h6",
  recognize: "M3 9V4h5m8 0h5v5m0 6v5h-5M3 15v5h5M3 12h18",
  sculptor: "M3 17 17 3l4 4L7 21H3v-4Zm3-3 4 4m1-8 4 4",
  modeler: "m12 2 9 5v10l-9 5-9-5V7Zm0 20V12L3 7m9 5 9-5",
  identity: "M3 9V4h5m8 0h5v5m0 6v5h-5M3 15v5h5M8 10v1m8-1v1m-7 4q3 3 6 0",
  geometry: "m12 3 9 17H3ZM3 20l9-6 9 6m-9-6V3",
  rig: "M8 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0Zm14 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0Zm-7 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM7 9l4 6m2 0 4-6",
  motion: "M3 12h4l3-9 4 18 3-9h4",
};
function flowIcon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", iconPaths[id] || iconPaths[id === "shape" ? "recognize" : "blind"]);
  svg.append(path);
  return svg;
}

const motionRejection = /动作(?:复检|复核|审核|验收)未通过/;

function failedModelStep(run) {
  if (run?.model_status !== "failed") return null;
  const flow = run.model_workflow;
  if (flow?.stop === "motion" || flow?.stop === "rig") return flow.stop;
  // Older rejections only identified the failed check in the error message.
  if (motionRejection.test(run.model_note)) return "motion";
  if (/关节试姿出现严重压缩或拉伸/.test(run.model_note)) return "rig";
  if (flow?.stop || flow?.nodes?.decide?.status === "failed" ||
      /眼窝至面颊横向折痕|口周至下巴横向折痕|复核未通过|专项未通过/.test(run.model_note)) return "decide";
  return null;
}

function modelCheckNote(run, note) {
  return run?.model_ready ? note : note?.replace(/，(?:已)?保留(?:原|旧)模型。?$/, "");
}

function flowSummary(run, model = false) {
  if (!run) return "流程预览";
  const state = model ? run.model_status : run.status;
  const flow = model ? run.model_workflow : run.workflow;
  const steps = model ? (flow?.static || run.static_final ? staticSteps : modelSteps) : sheetSteps;
  if (state === "ready" || (model && !state && run.model_ready)) return "模型已完成";
  const failed = model && failedModelStep(run);
  if (failed === "motion") return "动作检查未通过";
  if (failed === "rig") return "绑定检查未通过";
  if (failed) return "检查未通过";
  if (!model && run.head_pending && state === "done" && !run.busy) return "头部未启动";
  if (!state) return "未开始";
  if (["paused", "failed", "done", "needs-review"].includes(state)) return labels[state];
  const active = steps.filter(([id]) => ["running", "retrying"].includes(flow?.nodes?.[id]?.status));
  if (!active.length) return state === "queued" && flow?.rework ? "等待返工" : labels[state] || "等待建模";
  return active.map(([id, name]) => {
    if (flow.nodes[id].status === "retrying") return name + "重试中";
    if (id === "draw" && flow.rework) return "画师返工中";
    return name + "中";
  }).join(" · ");
}

function queueItems(items) {
  const attention = ["needs-review", "failed", "paused"];
  return items.flatMap(run => {
    const model = run.status === "done" && (run.model_busy || attention.includes(run.model_status));
    if (!model && !run.busy && !attention.includes(run.status) && !(run.head_pending && run.status === "done")) return [];
    return [{run, model, busy: Boolean(run.busy || run.model_busy)}];
  }).sort((a, b) => Number(b.busy) - Number(a.busy));
}

function renderQueue() {
  const items = queueItems(runs);
  const busy = items.filter(item => item.busy).length;
  const waiting = items.length - busy;
  $("queueCount").textContent = "任务队列" + (busy ? " · " + busy + " 进行中" : "") +
    (waiting ? " · " + waiting + " 待处理" : "");
  $("queueButton").classList.toggle("has-jobs", busy > 0);
  if (!$("queueDialog").open) return;
  const list = $("queueList");
  const focus = document.activeElement?.dataset.run;
  list.replaceChildren();
  for (const {run, model, busy} of items) {
    const row = node("button");
    row.type = "button";
    row.dataset.run = run.id;
    const stage = model ? "3D 模型" : run.mode === "full" ? stagesOf(run.target)[run.i] :
      targetNames[run.target] + " · " + modes[run.mode];
    const info = node("span");
    info.append(node("b", run.name), node("small", stage + " · " + formatTime(run.created)));
    const rework = (model ? run.model_workflow : run.workflow)?.rework;
    row.append(info, node("strong", flowSummary(run, model), busy && !rework ? "in-progress" : "attention"));
    row.onclick = () => {
      $("queueDialog").close();
      select(run.id);
      setFlowView(model);
    };
    list.append(row);
    if (focus === run.id) row.focus({preventScroll:true});
  }
  if (!items.length) list.append(node("p", "当前没有运行中或待处理的任务。已完成的作品可在创作记录中查看。"));
}

const diagram = { key: "", view: null, selected: "" };
function updateElapsed() {
  const timer = $("flowElapsed");
  if (!timer) return;
  const seconds = Math.max(0, Math.floor((Number(timer.dataset.end) || Date.now()/1000) - Number(timer.dataset.start)));
  timer.textContent = seconds < 60 ? seconds + " 秒" : Math.floor(seconds/60) + " 分 " + seconds%60 + " 秒";
}
function setFlowView(model) {
  diagram.view = model;
  diagram.selected = "";
  $("flowBody").hidden = false;
  render(true);
}
function setupWorkflow() {
  setInterval(updateElapsed, 1000);
  $("sheetFlow").onclick = () => setFlowView(false);
  $("modelFlow").onclick = () => setFlowView(true);
  $("flowToggle").onclick = () => {
    $("flowBody").hidden = !$("flowBody").hidden;
    render(true);
  };
  $("queueButton").disabled = false;
  $("queueButton").onclick = () => { $("queueDialog").showModal(); renderQueue(); };
  $("queueClose").onclick = () => $("queueDialog").close();
}

// Six equally spaced columns. The SVG and the node centers share the same x scale.
// The two independent reviewers occupy separate branches before the join.
const flowCenters = [68, 241, 414, 587, 587, 760, 933, 414, 933, 760];
const flowY = [58, 58, 58, 32, 84, 58, 58, 152, 152, 152];

function flowWires(graph, model, stopped, steps) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 1000 " + (model ? 184 : 146));
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  function wire(i, d, x, y, dir = 0, back = false) {
    const status = graph?.nodes?.[steps[i][0]]?.status;
    const active = !stopped && ["running","retrying"].includes(status) &&
      (back || !graph?.rework || steps[i][0] !== (model ? "modeler" : "draw"));
    const color = back ? (graph?.rework && !stopped ? "back" : "optional") :
      active ? "live" : status === "done" ? "passed" : "";
    const line = document.createElementNS(svg.namespaceURI, "path");
    line.setAttribute("d", d);
    line.setAttribute("class", color + (active && (!back || graph?.rework) ? " moving" : ""));
    const arrow = document.createElementNS(svg.namespaceURI, "path");
    arrow.setAttribute("d", "M-6 -3.5 0 0 -6 3.5");
    arrow.setAttribute("transform", "translate(" + x + " " + y + ") rotate(" + dir + ")");
    arrow.setAttribute("class", color + " tip");
    svg.append(line, arrow);
  }
  wire(1, "M135 58H171", 171, 58);
  wire(2, "M308 58H344", 344, 58);
  wire(3, "M481 58C506 58 490 32 517 32", 517, 32);
  wire(4, "M481 58C506 58 490 84 517 84", 517, 84);
  wire(5, "M654 32C679 32 663 58 690 58", 690, 58);
  wire(5, "M654 84C679 84 663 58 690 58", 690, 58);
  wire(6, "M827 58H863", 863, 58);
  if (model) {
    wire(7, "M907 80V103Q907 118 891 118H453Q440 118 440 128", 440, 128, 90, true);
    wire(2, "M388 130V82", 388, 82, -90, true);
    wire(8, "M946 80V128", 946, 128, 90);
    wire(9, "M866 152H830", 830, 152, 180);
  } else {
    wire(1, "M933 80V111Q933 126 917 126H257Q241 126 241 111V82", 241, 82, -90, true);
  }
  return svg;
}

function flowAction(title, action, cls = "") {
  const button = node("button", title, cls);
  button.type = "button";
  button.onclick = action;
  return button;
}

function openFlowIssue() {
  showModelReason(true);
  $("modelWhy").focus({preventScroll:true});
  $("modelIssue").scrollIntoView({block:"center"});
}

function renderWorkflow(s, partner) {
  const head = s?.target === "head" ? s : partner;
  const key = [s?.id, head?.id, profile.id, activeTarget].join("/");
  const modelActive = head?.status === "done" && (head.model_busy || ["failed","paused"].includes(head.model_status));
  const state = modelActive ? head.model_status : s?.status;
  const needsHelp = ["failed","paused","needs-review"].includes(state);
  if (diagram.key !== key || (modelActive && !diagram.modelActive) || (s?.busy && !diagram.busy) ||
      (needsHelp && !diagram.needsHelp)) {
    diagram.key = key;
    diagram.view = null;
    diagram.selected = "";
    if (s?.busy || modelActive || needsHelp) $("flowBody").hidden = false;
  }
  diagram.needsHelp = needsHelp;
  diagram.modelActive = modelActive;
  diagram.busy = s?.busy;
  const model = diagram.view ?? Boolean(modelActive);
  const run = model ? head : s;
  const graph = model ? head?.model_workflow : s?.workflow;
  const staticMode = !head || graph?.static || head.static_final || (!head.model_status && !head.model_ready);
  const steps = model ? (staticMode ? staticSteps : modelSteps) : sheetSteps;
  const missingSteps = model && ["failed","paused"].includes(head?.model_status) &&
    !steps.some(([id]) => graph?.nodes?.[id] && graph.nodes[id].status !== "waiting");
  const stage = model ? (graph?.static ? "静态第 "+graph.attempt+" / "+graph.limit+" 轮" :
    head?.static_final ? "静态定稿" : missingSteps ? "未记录节点进度" :
    graph?.rework && Number.isInteger(graph.repair_limit) ?
      "造型返修 " + (graph.repairs ?? graph.attempt - 1) + "/" + graph.repair_limit :
      graph ? "造型第 " + graph.attempt + " 轮" : "全身和头部定稿后建模") :
    s ? (s.mode === "full" ? (s.i+1) + "/" + stagesOf(s.target).length + " " + stagesOf(s.target)[s.i] : modes[s.mode]) +
      (graph ? " · 第 " + graph.attempt + " 稿" : "") :
      ($("mode").value === "full" ? stagesOf(activeTarget).length + " 个绘制阶段" : modes[$("mode").value]);
  const summary = flowSummary(run, model);
  const viewState = model ? head?.model_status : s?.status;
  const stopped = ["failed","paused","needs-review"].includes(viewState);
  const failed = model && failedModelStep(head);
  const explainCheck = failed && !$("modelIssue").hidden &&
    (missingSteps || graph?.nodes[failed]?.status === "failed");
  $("flowStage").textContent = stage;
  $("flowStatus").textContent = summary;
  $("flowStatus").className = (model ? head?.model_busy : s?.busy) ?
    graph?.rework ? "attention" : "in-progress" :
    stopped ? "attention" : "";
  $("sheetFlow").setAttribute("aria-pressed", String(!model));
  $("modelFlow").setAttribute("aria-pressed", String(model));
  $("modelFlow").classList.toggle("has-jobs", !!head?.model_busy);
  $("sheetFlow").classList.toggle("has-jobs", !!s?.busy);
  const collapsed = $("flowBody").hidden;
  $("flowToggleLabel").textContent = collapsed ? "展开" : "收起";
  $("flowToggle").setAttribute("aria-expanded", String(!collapsed));
  $("flowToggle").title = collapsed ? "展开流程图" : "收起流程图";
  $("flowToggle").setAttribute("aria-label", $("flowToggle").title);
  $("flow").classList.toggle("collapsed", collapsed);
  if (collapsed) return;

  const box = $("graph");
  const oldFocus = document.activeElement?.dataset.step;
  box.classList.toggle("model", model);
  box.replaceChildren(flowWires(graph, model, stopped, steps));
  const selectedKey = diagram.selected;
  function choose(id) {
    diagram.selected = selectedKey === id ? "" : id;
    renderWorkflow(s, partner);
  }
  function explain() {
    if (selectedKey) choose(selectedKey);
    openFlowIssue();
  }
  function append(b, id) {
    b.dataset.step = id;
    if (!b.hasAttribute("aria-controls")) b.setAttribute("aria-pressed", String(selectedKey === id));
    box.append(b);
    if (oldFocus === id) b.focus({preventScroll:true});
  }
  for (const [i, [id, title, role, desc]] of steps.entries()) {
    const info = graph?.nodes?.[id];
    const status = info?.status || "waiting";
    const localRepair = model && id === "repair" && status === "skipped" && info?.note === "本轮使用本地几何校正";
    const issue = explainCheck && id === failed;
    const chooseDraft = !model && viewState === "needs-review" && id === "decide" && !$("chooseDraft").hidden;
    const blocked = !missingSteps && viewState === "failed" && status === "waiting";
    const rework = graph?.rework && (id === "draw" || id === "repair");
    const active = ["running","retrying"].includes(status);
    const assignment = cfg.agentSettings.roles.find(r => r.role === role);
    const b = flowAction("", issue ? explain : chooseDraft ? () => $("chooseDraft").click() : () => choose(id), "flow-node");
    b.dataset.state = issue ? "failed" : blocked ? "blocked" : active && rework ? "reworking" : status;
    b.style.left = flowCenters[i]/10 + "%";
    b.style.top = flowY[i] + "px";
    const label = node("b", issue ? ({motion: "动作", rig: "绑定", decide: "验收"}[id] + "未通过") :
      chooseDraft ? "待你选稿" : title);
    if (!issue && !chooseDraft && status !== "done") label.prepend(flowIcon(id));
    const sub = issue ? "查看原因 ↗" : chooseDraft ? "查看候选 ↘" : localRepair ? "本地校正" :
      missingSteps ? "未记录" :
      blocked ? "未执行" :
      !graph ? assignment?.providerName || "本地" :
      model && id === "decide" && status === "failed" ? "未通过" :
      active && rework && status !== "retrying" ? "返工中" :
      status === "waiting" && ["done","ready"].includes(viewState) ? "未记录" :
      flowNames[status];
    const detail = node("span", sub);
    if (active) detail.prepend(node("i"));
    if (issue) {
      b.setAttribute("aria-controls", "modelExplanation");
      b.setAttribute("aria-expanded", String(!$("modelExplanation").hidden));
      b.title = "查看 3D 验收未通过的原因和每轮检查记录";
    } else if (chooseDraft) {
      b.setAttribute("aria-controls", "review");
      b.title = "查看候选稿及审图建议";
    } else {
      const agent = info?.providerName || (graph && status === "waiting" && assignment?.providerName);
      b.title = [sub, agent, (model ? modelCheckNote(run, info?.note) : info?.note) || desc].filter(Boolean).join(" · ");
    }
    b.setAttribute("aria-label", label.textContent + "，" + sub);
    detail.hidden = !issue && (status === "done" || sub === flowNames.waiting);
    b.append(label, detail);
    append(b, id);
  }
  if (!model) {
    const back = flowAction(graph?.rework ? "退回画师" : "未达标返工", () => choose("return"), "flow-back");
    back.prepend(flowIcon("repair"));
    back.classList.toggle("used", !!graph?.rework && !stopped);
    append(back, "return");
  }
  renderFlowDetail({run, model, graph, steps, summary, selectedKey});
}

function sheetResult(run, id, graph) {
  const draft = run.events.filter(e => e.i === run.i)[graph.attempt - 1];
  if (!draft) return "";
  if (id === "review") return draft.score + " 分 · " + draft.note;
  if (id === "blind") return draft.blind?.note;
  if (id === "measure" && draft.measure) {
    const m = draft.measure;
    return "顶部相差 " + m.align_top_pct + "% · 底部相差 " + m.align_bottom_pct + "% · 人物占高 " + m.height_pct + "%";
  }
  if (id === "diversity" && draft.identity_audit?.mode === "self") {
    const source = draft.identity_audit.body ? "本套全身定稿" : "历史同角色定稿";
    return source + " · " + draft.identity_audit.reference + (draft.version_review?.approved === false ? " · 身份未通过" : "");
  }
  if (id === "diversity" && draft.similar) {
    return draft.similar.peers.map((peer, k) => peer + " 相似度 " + draft.similar.similarity[k]).join(" · ");
  }
  return "";
}

function renderFlowDetail({run, model, graph, steps, summary, selectedKey}) {
  const box = $("flowDetail");
  const chosen = steps.find(([id]) => id === selectedKey);
  const active = steps.filter(([id]) => ["running","retrying"].includes(graph?.nodes?.[id]?.status));
  const state = model ? run?.model_status : run?.status;
  const needsHelp = ["failed","paused","needs-review"].includes(state);
  const hasIssue = model && !$("modelIssue").hidden;
  const busy = model ? run?.model_busy : run?.busy;
  const selectedStep = chosen || (selectedKey ? null : active[0]);
  const [id, title, role, description] = selectedStep || [];
  const info = graph?.nodes?.[id];
  const stoppedAt = state === "failed" && steps.find(([key]) => graph?.nodes?.[key]?.status === "failed");
  const blocked = stoppedAt && info?.status === "waiting";
  const assignment = cfg.agentSettings.roles.find(r => r.role === role);
  const isReturn = selectedKey === "return";
  const reason = graph?.rework && (isReturn || ["draw","repair","modeler"].includes(id) ||
    (!selectedKey && !busy && !needsHelp)) ? graph.reason : "";
  const show = !!(selectedKey || busy || (model && needsHelp && !hasIssue) || (reason && !needsHelp));
  box.hidden = !show;
  if (!show) { box.replaceChildren(); return; }
  const focused = box.contains(document.activeElement) && document.activeElement.textContent;
  const copy = node("div", "", "detail-copy");
  const actions = node("div", "", "detail-actions");
  const error = needsHelp && (model ? modelCheckNote(run, run.model_note) : run.error);
  let heading = title || summary;
  const result = !model && info?.status === "done" && sheetResult(run, id, graph);
  let detail = (model ? modelCheckNote(run, info?.note) : info?.note) || result || description;
  if (isReturn) {
    heading = "返工";
    detail = model ? "验收退回后自动修模，重新检查网格、轮廓和造型。无新方案或达到返修上限时停止。" :
      "未通过验收时，画师会根据意见重画并重新送审。没有合格候选时，流程会暂停等你选稿或继续修改。";
  } else if (blocked) {
    detail = "流程在「" + stoppedAt[1] + "」停止，本轮未执行此步骤。" + description;
  } else if (!chosen && needsHelp) {
    heading = summary;
    detail = error || (run.pending ? "继续后从当前图稿恢复审查。" : "继续后从中断的节点恢复。");
  } else if (!chosen && active.length > 1) {
    heading = "并行执行";
    detail = active.map(([key, name]) => [name, graph.nodes[key].providerName].filter(Boolean).join(" · ")).join("，");
  } else if (!chosen && model) {
    detail = run?.model_note || description;
  } else if (!chosen && !selectedStep) {
    detail = run?.log?.at(-1)?.msg || "已加入本地队列";
  }
  const timer = node("time");
  if (selectedStep && (chosen || (active.length === 1 && !needsHelp))) {
    const provider = info?.providerName || (!graph || info?.status === "waiting" ? assignment?.providerName : "");
    const agent = [provider, info?.model].filter(Boolean).join(" / ");
    if (agent) heading += " · " + agent;
    if (info?.started && (info.ended || ["running","retrying"].includes(info.status))) {
      timer.id = "flowElapsed";
      timer.dataset.start = info.started;
      timer.dataset.end = info.ended || "";
    }
  }
  if (reason && !blocked && (chosen || isReturn || !needsHelp)) {
    detail = "返工原因　" + reason;
    if (!chosen && !isReturn && !busy) {
      heading = "本轮返工原因";
      detail = reason;
    }
  }
  const caption = node("strong", heading);
  if (timer.id) caption.append(" · ", timer);
  copy.append(caption);
  if (detail?.length > 110) {
    const full = node("details");
    full.open = !!box.querySelector("details[open]");
    full.append(node("summary", detail.slice(0, 62) + "…"), node("span", detail));
    copy.append(full);
  } else {
    copy.append(node("span", detail));
  }
  if (reason && graph.previous && !model && run.events.some(e => e.file === graph.previous)) {
    actions.append(flowAction("查看上一稿", () => {
      $("big").dataset.grid = "true";
      $("big").src = pic(run.id, graph.previous);
      $("dialogCaption").textContent = run.name + " · 上一稿 · " + graph.previous;
      $("bigRulers").hidden = true;
      $("lightbox").showModal();
    }));
  }
  if (hasIssue && (blocked || ["failed","paused"].includes(info?.status) || id === "decide")) {
    actions.append(flowAction("查看原因", openFlowIssue));
  }
  if (chosen && role) actions.append(flowAction("配置 Agent", () => openAgents(role)));
  if (run && graph && (!chosen || role)) {
    const search = {parse:"设定解析", draw:"画师", review:"审图总监", blind:"盲审", diversity:"差异审查"};
    const audit = run.events?.findLast(e => e.identity_audit)?.identity_audit;
    if (audit?.mode === "self") search.diversity = audit.body ? "审图总监" : "同角色身份复核";
    actions.append(flowAction("Agent 记录", () => window.showAgentLog(run.id, run.name, model, chosen ? search[id] : "")));
  }
  if (selectedKey) actions.append(flowAction("收起详情", () => {
    diagram.selected = "";
    render(true);
    $("graph").querySelector('[data-step="'+selectedKey+'"]')?.focus({preventScroll:true});
  }, "text-btn"));
  box.replaceChildren(copy, actions);
  updateElapsed();
  if (focused) [...actions.children].find(b => b.textContent === focused)?.focus({preventScroll:true});
}
