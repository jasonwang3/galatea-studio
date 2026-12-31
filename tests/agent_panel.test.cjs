const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function panel(agentOptions) {
  const ctx = vm.createContext({
    agentOptions,
    Option: class {
      constructor(text, value) { Object.assign(this, {text, value}); }
    },
  });
  vm.runInContext(fs.readFileSync(require.resolve("../ui/agent-panel.js"), "utf8"), ctx);
  return ctx;
}

const tick = () => new Promise(resolve => setImmediate(resolve));
const info = {
  currentModel:"gpt-test", currentEffort:"high",
  models:[{value:"gpt-test", name:"Test"}, {value:"local/model", name:"Local"}],
  efforts:[{value:"high", name:"High"}, {value:"xhigh", name:"Extra High"}],
};

test("roles share a catalog but changing a model reads its own reasoning choices", async () => {
  const calls = [];
  const ctx = panel(async (id, model) => {
    calls.push([id, model]);
    return model ? {...info, currentModel:model, efforts:[{value:"enabled", name:"Yes"}]} : info;
  });
  const catalog = ctx.agentCatalog("local", () => {});
  const base = catalog.read();
  assert.equal(catalog.read(), base);
  assert.equal(catalog.forModel("local/model"), base);
  await tick();
  assert.equal(catalog.forModel("gpt-test"), base);
  assert.equal(catalog.forModel("missing"), null);
  const other = catalog.forModel("local/model");
  assert.equal(catalog.forModel("local/model"), other);
  await tick();
  assert.deepEqual(calls, [["local", ""], ["local", "local/model"]]);
  assert.equal(other.info.efforts[0].value, "enabled");
  assert.equal(catalog.forModel("").info.currentEffort, "high");
});

test("a stale response cannot overwrite a retry or refresh a closed panel", async () => {
  const pending = [];
  const ctx = panel(() => new Promise((resolve, reject) => pending.push({resolve, reject})));
  let refreshes = 0;
  const catalog = ctx.agentCatalog("local", () => refreshes++);
  catalog.read();
  catalog.requests.clear();
  catalog.read();
  pending[1].resolve(info);
  await tick();
  pending[0].reject(new Error("late"));
  await tick();
  assert.equal(refreshes, 1);
  assert.equal(catalog.read().info, info);
  catalog.forModel("local/model");
  catalog.requests.clear();
  pending[2].resolve(info);
  await tick();
  assert.equal(refreshes, 1);
});

test("dropdowns retain exact IDs and saved settings while loading or offline", () => {
  const ctx = panel();
  const select = {
    replaceChildren(option) { this.options = [option]; },
    add(option) { this.options.push(option); },
    get selectedOptions() { return this.options.filter(o => o.value === this.value); },
  };
  ctx.fillChoices(select, "", {info});
  assert.equal(select.title, "默认 · gpt-test");
  assert.equal(select.value, "");
  ctx.fillChoices(select, "local/model", {info});
  assert.equal(select.title, "Local");
  assert.equal(select.value, "local/model");
  ctx.fillChoices(select, "xhigh", {info}, true);
  assert.equal(select.title, "超高");
  assert.equal(select.value, "xhigh");
  ctx.fillChoices(select, "custom", {});
  assert.equal(select.disabled, true);
  assert.equal(select.value, "custom");
  ctx.fillChoices(select, "custom", {error:"offline"});
  assert.equal(select.value, "custom");
  assert.equal(select.disabled, false);
  ctx.fillChoices(select, "custom", {info});
  assert.equal(select.ariaInvalid, "true");
  assert.match(select.title, /重新选择/);
  ctx.fillChoices(select, "", {info:{models:[], efforts:[]}});
  assert.equal(select.ariaInvalid, "false");
  assert.equal(select.title, "程序默认");
  assert.equal(select.disabled, true);
});
