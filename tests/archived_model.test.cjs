const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

test("detached heads open only their own saved models, without requesting a rebuild", () => {
  const elements = {};
  const opened = [];
  const document = {
    getElementById: id => elements[id] ??= {children: []},
    querySelectorAll: () => [],
    addEventListener() {},
  };
  // Keep the initial configuration request pending and exercise just the pairing controls.
  const window = {
    __TAURI__: {core: {invoke: () => new Promise(() => {})}},
    openFigure: (...args) => opened.push(args),
  };
  const context = vm.createContext({document, window});
  for (const file of ["characters", "app"]) {
    vm.runInContext(fs.readFileSync(require.resolve(`../ui/${file}.js`), "utf8"), context);
  }
  const render = vm.runInContext(`(run, list) => {
    characters = characterHistory(list);
    renderPair(run, pairedRun(run));
  }`, context);
  const body = {id: "b", target: "body", status: "done", head_id: "h", body_identity: "original"};
  const head = {id: "h", body_id: "b", target: "head", status: "done", name: "测试",
    body_identity: "original", model_ready: true, model_available: true};
  render(head, [head, body]);
  elements.showModel.onclick();
  assert.deepEqual(opened.pop(), ["b", "h", "测试", "head", false]);

  const extra = {...head, id: "extra", body_id: undefined, source_body_id: "b"};
  for (const list of [[head, extra], [head, extra, {...body, body_identity: "changed"}]]) {
    for (const run of [head, extra]) {
      render(run, list);
      assert.equal(elements.pairProgress.hidden, false);
      assert.equal(elements.showModel.hidden, false);
      assert.equal(elements.recordViews.hidden, true);
      elements.showModel.onclick();
      assert.deepEqual(opened.pop(), ["", run.id, run.name, "head"]);
    }
  }
  const unapproved = {...head, model_ready: false};
  render(unapproved, [unapproved]);
  assert.equal(elements.pairProgress.hidden, true);
});
