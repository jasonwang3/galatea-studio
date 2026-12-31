const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const script = fs.readFileSync(require.resolve("../ui/characters.js"), "utf8");
const group = vm.runInNewContext(script + "\ncharacterHistory");
const body = { id: "b", target: "body", name: "晴芽", body_identity: "accepted", created: 1 };
const head = { ...body, id: "h", target: "head", created: 2 };

test("refinement hides old downstream drafts until the next candidates arrive", () => {
  const {fileAt, previewStage} = vm.runInNewContext(script + "\n({fileAt, previewStage})");
  const run = {
    i: 1,
    accepted: {0: "clay.png"},
    events: [{i: 0, file: "clay.png"}, {i: 1, file: "old.png"}, {i: 2, file: "old-final.png"}],
    stage_since: {1: 3, 2: 3},
  };
  assert.equal(previewStage(run), 0);
  assert.equal(fileAt(run, 1), undefined);
  assert.equal(fileAt(run, 2), undefined);
  run.pending = "new.png";
  assert.equal(previewStage(run), 1);
  assert.equal(fileAt(run, 1), "new.png");
  run.pending = null;
  run.events.push({i: 1, file: "new.png"});
  assert.equal(fileAt(run, 1), "new.png");
  run.accepted[1] = "old.png";
  assert.equal(fileAt(run, 1), "old.png");
  assert.equal(fileAt({accepted: ["0", "1", "2"]}, 0), "0");
});

test("paired runs share one card at the latest creation time, including unfinished heads", () => {
  for (const status of ["queued", "generating", "needs-review", "failed", "done"]) {
    const { records, byRun } = group([{ ...head, body_id: "b", status }, { ...body, head_id: "h" }]);
    assert.equal(records.length, 1);
    assert.equal(byRun.get("b"), byRun.get("h"));
    assert.equal(records[0].id, "b");
    assert.equal(records[0].created, 2);
    assert.equal(records[0].heads[0].status, status);
  }
});

test("legacy matches require both a unique source image and a matching name", () => {
  const other = { ...body, id: "other", body_identity: "old" };
  const { records, byRun } = group([head, body, other]);
  assert.equal(records.length, 2);
  assert.equal(byRun.get("h").body, body);
  assert.equal(byRun.get("other").heads.length, 0);
  assert.equal(group([head, { ...body, name: "新角色" }]).records.length, 2);
  assert.equal(group([head, body, { ...body, id: "another" }]).records.length, 3);
});

test("an invalid explicit link never falls back to a similarly named record", () => {
  const pair = { ...head, body_id: "b" };
  assert.equal(group([pair, body]).records.length, 2);
  assert.equal(group([pair, { ...body, head_id: "h", body_identity: "changed" }]).records.length, 2);
  assert.equal(group([pair, { ...body, id: "different" }]).records.length, 2);
});

test("multiple head versions stay available, while drafts without references and expressions stay separate", () => {
  const extra = { ...head, id: "newer", created: 3 };
  const { records, byRun } = group([extra, { ...head, body_id: "b" }, { ...body, head_id: "h" }]);
  assert.equal(records.length, 1);
  assert.equal(byRun.get("newer"), byRun.get("h"));
  assert.equal(records[0].heads[0], extra);
  assert.equal(records[0].heads.length, 2);
  assert.equal(group([{ ...head, mode: "expression" }, body]).records.length, 2);
  assert.equal(group([{ ...head, body_identity: null }, { ...body, body_identity: null }]).records.length, 2);
  assert.equal(group([head]).records[0].heads[0], head);
  assert.equal(group([]).records.length, 0);
});
