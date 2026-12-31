const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const ctx = vm.createContext({
  labels: {paused:"已暂停", failed:"运行中断", done:"已完成", "needs-review":"待人工复核"},
});
for (const name of ["workflow", "agent-panel"]) {
  vm.runInContext(fs.readFileSync(require.resolve("../ui/" + name + ".js"), "utf8"), ctx);
}

test("parallel reviewers and retries are independent of draft revisions", () => {
  const nodes = {review:{status:"running"}, blind:{status:"running"}};
  const run = {busy:true, status:"reviewing", workflow:{nodes,rework:true}};
  assert.equal(ctx.flowSummary(run), "审图中 · 盲审中");
  nodes.review.status = "done";
  assert.equal(ctx.flowSummary(run), "盲审中");
  nodes.blind.status = "retrying";
  assert.equal(ctx.flowSummary(run), "盲审重试中");
  nodes.blind.status = "waiting";
  nodes.draw = {status:"running"};
  assert.equal(ctx.flowSummary(run), "画师返工中");
  run.status = "paused";
  assert.equal(ctx.flowSummary(run), "已暂停");
});

test("queue includes modeling and review holds, sorted after active runs", () => {
  const held = {id:"a", status:"needs-review"};
  const failed = {id:"b", status:"done", model_status:"failed"};
  const model = {id:"c", status:"done", model_busy:true, model_status:"running",
    model_workflow:{nodes:{repair:{status:"running"}},rework:true}};
  const complete = {id:"d", status:"done", model_status:"ready"};
  const rows = ctx.queueItems([held, failed, model, complete]);
  assert.equal(rows.length, 3);
  assert.equal(rows[0].run.id, "c");
  assert.equal(ctx.flowSummary(model,true), "修模中");
  assert.equal(rows[1].model, false);
  assert.equal(rows[2].model, true);
  assert.equal(ctx.flowSummary(failed,true), "运行中断");
});

test("3D acceptance, generic interruption and an unstarted head have separate next steps", () => {
  const rejected = {status:"done", model_status:"failed", model_note:"眼窝至面颊横向折痕"};
  assert.equal(ctx.flowSummary(rejected, true), "检查未通过");
  rejected.model_note = "连接中断";
  assert.equal(ctx.flowSummary(rejected, true), "运行中断");
  rejected.model_workflow = {nodes:{decide:{status:"failed"}}};
  assert.equal(ctx.flowSummary(rejected, true), "检查未通过");
  const pending = {status:"done", head_pending:true, busy:false};
  assert.equal(ctx.flowSummary(pending), "头部未启动");
  assert.equal(ctx.queueItems([pending])[0].model, false);
  pending.head_pending = false;
  assert.equal(ctx.queueItems([pending]).length, 0);
});

test("node results use the current stage and attempt even while previewing an older image", () => {
  const run = {i:1, events:[{i:0,score:91}, {i:1,score:72}, {i:1,score:95,note:"合格",blind:{note:"独立观察"}}]};
  assert.equal(ctx.sheetResult(run,"review",{attempt:2}), "95 分 · 合格");
  assert.equal(ctx.sheetResult(run,"blind",{attempt:2}), "独立观察");
  assert.equal(ctx.sheetResult(run,"review",{attempt:3}), "");
});

test("login is only required by adapters used by this operation", () => {
  const settings = {
    roles:["planner","artist","judge","blind","sculptor"].map(role => ({
      role,name:role,resolvedProvider:["planner","sculptor"].includes(role) ? "codex" : "local",
    })),
    providers:[{id:"local",available:true},{id:"codex",available:true}],
  };
  assert.equal(ctx.agentBlocker(settings,false,"full",false,false), "");
  assert.match(ctx.agentBlocker(settings,false,"full",false,true), /planner/);
  assert.match(ctx.agentBlocker(settings,false,"full",true,false), /sculptor/);
  assert.equal(ctx.agentBlocker(settings,false,"expression",false,true), "");
  settings.providers[0].available = false;
  assert.match(ctx.agentBlocker(settings,true,"full",false,false), /artist/);
});
