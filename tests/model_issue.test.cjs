const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const cause = "眼窝至面颊横向折痕";
const report = angle => ({
  reason: cause,
  attempts: [{local_issues: [cause], geometry: {cheek_bend_deg: angle}}],
});

function pair(id, status = "failed", ready = false) {
  const shared = {name: id, status: "done", body_identity: id};
  const keys = {body: "body-" + id, head: "head-" + id};
  const body = {...shared, id: keys.body, target: "body", head_id: keys.head};
  const head = {...shared, id: keys.head, target: "head", body_id: keys.body,
    model_available: true, model_ready: ready, model_busy: false,
    model_status: status, model_note: status === "failed" ? cause : "建模已中断"};
  return {body, head, keys};
}

function element() {
  return {
    children: [], disabled: false, hidden: false, dataset: {}, style: {}, classList: {toggle() {}},
    setAttribute(name, value) { this[name] = value; },
    contains() { return false; }, querySelector() { return null; },
    hasAttribute(name) { return Object.hasOwn(this, name); },
    append(...items) { this.children.push(...items); },
    prepend(...items) { this.children.unshift(...items); },
    replaceChildren(...items) { this.children = items; },
    get textContent() { return this.children.map(c => c.textContent ?? c).join(""); },
    set textContent(text) { this.replaceChildren(text); },
  };
}

function studio({readReport = () => null, start = () => new Promise(() => {})} = {}) {
  const ui = {}, calls = [], opened = [];
  const document = {
    getElementById: id => ui[id] ??= element(),
    createElement: element,
    createElementNS: element,
    querySelectorAll: () => [],
    addEventListener() {},
  };
  function invoke(command, {action, data}) {
    // Keep boot pending. Exercise the real pairing and issue handlers in isolation.
    if (action === "config") return new Promise(() => {});
    calls.push([action, {...data}]);
    if (action === "model_rejection") return readReport(data);
    if (action === "model_start") return start(data);
    throw new Error("Unexpected request " + command + " " + action);
  }
  const window = {__TAURI__: {core: {invoke}}, openFigure: (...args) => opened.push(args)};
  const ctx = vm.createContext({document, window});
  for (const name of ["characters", "workflow", "app"]) {
    vm.runInContext(fs.readFileSync(require.resolve("../ui/" + name + ".js"), "utf8"), ctx);
  }
  const render = vm.runInContext(`({body, head}, target = "head") => {
    characters = characterHistory([head, body]);
    const run = target === "head" ? head : body;
    renderPair(run, pairedRun(run));
  }`, ctx);
  const diagram = vm.runInContext(`({body, head}) => {
    cfg = {agentSettings: {roles: []}};
    renderWorkflow(head, body);
  }`, ctx);
  return {ui, calls, opened, render, diagram};
}

test("motion feedback leaves approved models openable without triggering a rebuild", () => {
  const job = pair("a", "ready", true);
  job.head.motion_pending = ["抬膝"];
  const {ui, calls, opened, render} = studio();
  render(job);
  assert.match(ui.pairStatus.textContent, /造型已通过.*抬膝.*待修/);
  assert.equal(ui.modelIssue.hidden, true);
  ui.showModel.onclick();
  assert.equal(opened.length, 1);
  assert.deepEqual(calls, []);
});

for (const status of ["failed", "paused"]) {
  test(status + " 3D jobs only rebuild on explicit retry, even across paired views", async () => {
    const job = pair("a", status);
    const {ui, calls, opened, render} = studio({readReport: () => report(18.04)});
    for (const target of ["body", "head"]) {
      render(job, target);
      assert.equal(ui.modelIssue.hidden, false);
      assert.equal(ui.showModel.hidden, true);
      assert.equal(ui.modelExplanation.hidden, true);
      assert.equal(ui.retryModel.disabled, false);
    }
    assert.deepEqual(calls, []);
    await ui.modelWhy.onclick();
    assert.equal(ui.modelExplanation.hidden, false);
    const reads = status === "failed" ? [["model_rejection", job.keys]] : [];
    assert.deepEqual(calls, reads);
    if (status === "failed") assert.match(ui.modelRounds.textContent, /18\.04/);
    await ui.modelWhy.onclick();
    assert.equal(ui.modelExplanation.hidden, true);

    // The launch is still pending when a poll refreshes the other view and a
    // second click arrives. The handler must guard the head ID as well as the button.
    ui.retryModel.onclick();
    render(job, "body");
    assert.equal(ui.retryModel.disabled, true);
    ui.retryModel.onclick();
    assert.deepEqual(calls, [...reads, ["model_start", job.keys]]);
    assert.deepEqual(opened, []);
  });

  test(status + " rebuilding preserves read-only access to the last approved model", () => {
    const job = pair("a", status, true);
    const {ui, calls, opened, render} = studio();
    for (const target of ["body", "head"]) {
      render(job, target);
      assert.equal(ui.modelIssue.hidden, false);
      assert.equal(ui.showModel.hidden, false);
      ui.showModel.onclick();
      assert.deepEqual(opened.pop(), [job.body.id, job.head.id, job.head.name, target, false]);
    }
    assert.deepEqual(calls, []);
  });
}

test("first build uses the diagram, while opening a running model cannot start another build", () => {
  const job = pair("a", null);
  const {ui, calls, render, opened} = studio();
  render(job, "body");
  assert.equal(ui.modelIssue.hidden, true);
  assert.equal(ui.showModel.hidden, false);
  assert.deepEqual(calls, []);
  ui.showModel.onclick();
  render(job);
  assert.equal(ui.showModel.disabled, true);
  ui.showModel.onclick();
  assert.deepEqual(calls, [["model_start", job.keys]]);
  assert.deepEqual(opened, []);

  const running = pair("b", "running");
  running.head.model_busy = true;
  render(running);
  assert.equal(ui.showModel.disabled, false);
  ui.showModel.onclick();
  assert.deepEqual(opened, [[running.keys.body, running.keys.head, "b", "head", false]]);
  assert.equal(calls.length, 1);
});

test("a late rejection report cannot replace another character's inspection results", async () => {
  const a = pair("a"), b = pair("b");
  let finish;
  const pending = new Promise(resolve => { finish = resolve; });
  const {ui, calls, render} = studio({readReport: keys => keys.head === a.head.id ? pending : report(21.25)});
  render(a);
  const request = ui.modelWhy.onclick();
  render(b, "body");
  assert.equal(ui.modelExplanation.hidden, true);
  await ui.modelWhy.onclick();
  assert.match(ui.modelRounds.textContent, /21\.25/);
  finish(report(34.56));
  await request;
  assert.match(ui.modelRounds.textContent, /21\.25/);
  assert.doesNotMatch(ui.modelRounds.textContent, /34\.56/);
  assert.deepEqual(calls, [["model_rejection", a.keys], ["model_rejection", b.keys]]);
});

test("missing or unrelated legacy reports do not leak old rounds or trigger a rebuild", async () => {
  const a = pair("a"), b = pair("b"), c = pair("c");
  const reports = [report(22.31), null, {...report(34.56), reason: "其他失败原因"}];
  const {ui, calls, render} = studio({readReport: () => reports.shift()});
  render(a);
  await ui.modelWhy.onclick();
  assert.match(ui.modelRounds.textContent, /22\.31/);
  for (const job of [b, c]) {
    render(job);
    await ui.modelWhy.onclick();
    assert.equal(ui.modelExplanation.hidden, false);
    assert.doesNotMatch(ui.modelRounds.textContent, /22\.31|34\.56/);
    assert.equal(ui.retryModel.disabled, false);
  }
  assert.deepEqual(calls, [a, b, c].map(job => ["model_rejection", job.keys]));
});

test("regional rejections remain visible when the overall review passes", async () => {
  const job = pair("regional");
  job.head.model_note = "眼部专项未通过";
  job.head.model_workflow = {stop: "budget", repairs: 1, repair_limit: 1};
  const attempt = {
    vision: {approved: true, note: "整体造型已通过"},
    specialists: {
      eyes: {approved: false, blocking: true, score: 83.6, scores: {"眼球弧度": 86, "眼神与风格": 70}},
      hands: {approved: false, score: 83.4, scores: {"腕掌比例": 79}},
      ears: {approved: true, score: 87},
    },
    fit: {iris_height: 1.05, lids: 1.02},
    repair: {
      executed: true, actor: "独立修模师",
      adjustments: {iris_height: 1.3, lids: 1, palm_turn: 0.7, strap_mode: 0.7},
      applied: {iris_height: 1.12, lids: 1.02, palm_turn: 0.7, strap_mode: 0.7},
    },
  };
  const {ui, calls, render} = studio({readReport: () => ({
    reason: job.head.model_note, attempts: [attempt, {...attempt, fit: attempt.repair.applied, repair: null}],
  })});
  render(job);
  await ui.modelWhy.onclick();
  assert.match(ui.modelIssueHint.textContent, /已自动返修 1 次/);
  assert.match(ui.modelRounds.textContent, /专项未通过.*眼部 83\.6 分.*眼神与风格 70 分.*严重问题.*手部 83\.4 分/);
  assert.doesNotMatch(ui.modelRounds.textContent, /整体造型已通过|耳部|睑缘厚度|iris_height|30%/);
  assert.match(ui.modelRounds.textContent, /独立修模师.*虹膜高度增加 6\.7%.*掌向改为拇指朝内.*无肩带/);
  assert.doesNotMatch(ui.modelRounds.children[1].textContent, /已修模/);
  assert.deepEqual(calls, [["model_rejection", job.keys]]);
});

test("legacy fits show effective changes and an unexecuted repair stays a proposal", async () => {
  const job = pair("legacy");
  const {ui, calls, render} = studio({readReport: () => ({reason: cause, attempts: [
    {local_issues: [cause], fit: {nose: 1.1, hem: 0.97}},
    {fit: {hem: 0.9506, softness: 1.06}, vision: {approved: false, note: "额外阴影"},
      repair: {executed: false, adjustments: {tear_fill: 1.12}, applied: {}}},
    {vision: {note: "旧记录仅有评语"}, specialists: null},
  ]})});
  render(job);
  await ui.modelWhy.onclick();
  const [old, stopped, note] = ui.modelRounds.children;
  assert.match(old.textContent, /鼻部前突量恢复默认.*裤脚宽度减少 2%.*面部平滑度增加 6%/);
  assert.match(stopped.textContent, /额外阴影.*没有新的安全修改方案/);
  assert.doesNotMatch(stopped.textContent, /已修模|眼下填充量/);
  assert.match(note.textContent, /旧记录仅有评语/);
  assert.deepEqual(calls, [["model_rejection", job.keys]]);
});

test("a legacy motion rejection keeps the approved sculpt separate and offers an explicit retry", async () => {
  const job = pair("legacy-motion");
  const reason = "抬膝动作复检未通过 · 裤褶、局部伸缩超限，保留原模型";
  job.head.model_note = reason;
  const {ui, calls, render, diagram} = studio({readReport: () => ({
    reason, attempts: [{vision: {approved: true, note: "整体造型已通过"}}],
  })});
  render(job);
  diagram(job);
  assert.match(ui.modelIssueTitle.textContent, /动作检查未通过.*抬膝.*裤褶/);
  assert.equal(ui.flowStatus.textContent, "动作检查未通过");
  assert.match(ui.modelIssueHint.textContent, /动作返修不占用造型返修次数/);
  assert.doesNotMatch(ui.modelIssueTitle.textContent + ui.modelCause.textContent, /保留原模型|上次通过/);
  await ui.modelWhy.onclick();
  assert.match(ui.modelRounds.textContent, /造型第 1 轮.*整体造型已通过/);
  assert.equal(ui.retryModel.disabled, false);
  assert.deepEqual(calls, [["model_rejection", job.keys]]);
  ui.retryModel.onclick();
  assert.deepEqual(calls.at(-1), ["model_start", job.keys]);
});

for (const [step, name, reason] of [["motion", "动作", "下肢伸缩超限"], ["rig", "绑定", "蒙皮权重异常"]]) {
  test(step + " rejection links the failed step, without blaming sculpt repair limits", () => {
    const job = pair(step, "failed", true);
    job.head.model_note = reason;
    job.head.model_workflow = {
      stop: step, repairs: 1, repair_limit: 1, attempt: 2, rework: true,
      nodes: {decide: {status: "done"}, [step]: {status: "failed", note: reason}},
    };
    const {ui, calls, render, diagram} = studio();
    render(job);
    diagram(job);
    assert.equal(ui.flowStatus.textContent, name + "检查未通过");
    assert.equal(ui.flowStage.textContent, "造型返修 1/1");
    const links = ui.graph.children.filter(el => el["aria-controls"] === "modelExplanation");
    assert.deepEqual(links.map(el => el.dataset.step), [step]);
    assert.match(ui.modelIssueHint.textContent, /静态造型已通过/);
    assert.doesNotMatch(ui.modelIssueHint.textContent, /已自动返修|已用完/);
    assert.match(ui.modelCause.textContent, /上次通过检查的模型仍可查看/);
    assert.equal(ui.retryModel.disabled, false);
    assert.deepEqual(calls, []);
    job.head.model_status = "ready";
    render(job);
    assert.equal(ui.modelIssue.hidden, true);
    assert.equal(ui.modelLabel.textContent, "查看 3D 模型");
  });
}

test("a failed launch releases its own retry guard without changing the selected job", async () => {
  const a = pair("a"), b = pair("b");
  let rejectStart;
  const pending = new Promise((_, reject) => { rejectStart = reject; });
  const {ui, calls, render} = studio({start: () => pending});
  render(a);
  const request = ui.retryModel.onclick();
  render(b);
  assert.equal(ui.retryModel.disabled, false);
  rejectStart(new Error("launch failed"));
  await request;
  assert.equal(ui.retryModel.disabled, false);
  render(a);
  assert.equal(ui.retryModel.disabled, false);
  await ui.retryModel.onclick();
  assert.equal(ui.retryModel.disabled, false);
  assert.deepEqual(calls, [["model_start", a.keys], ["model_start", a.keys]]);
});

test("static jobs show the actual round and never offer an action rebuild", () => {
  const job = pair("new", "running");
  job.head.static_job = {round:2,limit:3};
  job.head.model_busy = true;
  job.head.model_note = "正在核对脸型";
  job.head.model_workflow = {static:true,attempt:2,limit:3,nodes:{face:{status:"running"}}};
  const {ui, calls, render, diagram} = studio();
  render(job);
  diagram(job);
  assert.equal(ui.staticDetail.textContent,"查看静态进度");
  assert.match(ui.pairStatus.textContent,/2\/3.*核对脸型/);
  assert.equal(ui.showModel.hidden,true);
  assert.match(ui.graph.textContent,/独立脸型/);
  assert.doesNotMatch(ui.graph.textContent,/绑定|动作检查/);
  Object.assign(job.head,{model_busy:false,model_status:"failed",model_note:"无明确修法"});
  render(job);
  assert.equal(ui.modelIssue.hidden,true);
  assert.equal(ui.staticDetail.textContent,"查看静态退回原因");
  assert.match(ui.pairStatus.textContent,/无明确修法/);
  assert.deepEqual(calls,[]);
});
