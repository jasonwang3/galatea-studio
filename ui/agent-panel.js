// Codex login is per adapter. Pure ACP workflows may run without a Codex account.
function agentBlocker(settings, ready, mode, paired, parse) {
  const required = ["artist", "judge"];
  if (mode !== "expression") required.push("blind");
  if (mode !== "expression" && parse) required.push("planner");
  if (paired) required.push("sculptor");
  for (const role of settings.roles) {
    if (!required.includes(role.role)) continue;
    const provider = settings.providers.find(p => p.id === role.resolvedProvider);
    if (!provider?.available) return role.name + "没有可用的程序，请检查 Agent 配置";
    if (!ready && provider.id === "codex") return role.name + "使用 Codex，请登录 ChatGPT 或更换 Agent";
  }
  return "";
}

function submissionBlocker(paired) {
  const parse = $("gender").value === "auto" || !$("age").value || Object.values(currentTraits()).includes("auto");
  return agentBlocker(cfg.agentSettings, cfg.ready, $("mode").value, paired, parse);
}

const effortLabels = {
  none:"无", minimal:"最低", low:"低", medium:"中", high:"高", xhigh:"超高",
  max:"最大", ultra:"极高", persistent:"持续", default:"自动", auto:"自动",
  enabled:"开启", disabled:"关闭",
};
const roleDetails = {
  planner: ["parse", "读取描述，补全角色设定"],
  artist: ["draw", "绘制三视图并按意见返工"],
  judge: ["review", "对照设定评分，审核模型"],
  blind: ["blind", "独立看图，不读取角色设定"],
  diversity: ["diversity", "比对同批角色的外形"],
  sculptor: ["sculptor", "根据定稿设计三维造型"],
  repair: ["repair", "修正造型与动作问题"],
};

// One connection per provider and selected model, shared across all seven roles.
// Keep the draft independent of in-flight requests and of disabled select options.
const agentConnections = new Map();
let agentRows = [];

function agentCatalog(id, refresh) {
  const requests = new Map();
  function read(model = "") {
    if (!requests.has(model)) {
      const state = {};
      requests.set(model, state);
      agentOptions(id, model).then(
        info => { state.info = info; },
        error => { state.error = error.message || "ACP 连接失败"; },
      ).then(() => {
        if (requests.get(model) === state) refresh();
      });
    }
    return requests.get(model);
  }
  function forModel(model) {
    const base = read();
    if (!model || !base.info || base.info.currentModel === model) return base;
    if (!base.info.models.some(item => item.value === model)) return null;
    return read(model);
  }
  return {requests, read, forModel};
}

function choiceLabel(item, effort) {
  if (effort && Object.hasOwn(effortLabels, item.value)) return effortLabels[item.value];
  if (!effort && /^gpt-/i.test(item.value)) return item.value;
  return item.name || item.value;
}

// A background reply for a different model must not rebuild an open native menu.
const renderedChoices = new WeakMap();
function fillChoices(select, selected, state, effort = false) {
  const {info, error} = state || {};
  const pending = state && !info && !error;
  const last = renderedChoices.get(select);
  if (last && last.info === info && last.pending === pending && last.error === error &&
      last.selected === selected) return;
  renderedChoices.set(select, {info, error, pending, selected});
  const choices = (effort ? info?.efforts : info?.models) || [];
  const current = effort ? info?.currentEffort : info?.currentModel;
  const active = choices.find(item => item.value === current);
  const names = new Map();
  for (const item of choices) names.set(item.name, (names.get(item.name) || 0) + 1);
  const display = item => names.get(item.name) > 1 ? item.value : choiceLabel(item, effort);
  const placeholder = pending ? "连接中…" : error ? "读取失败" : "程序默认";
  const label = active ? "默认 · " + display(active) : choices.length ? "默认" : placeholder;
  select.replaceChildren(new Option(label, ""));
  for (const item of choices) {
    const option = new Option(display(item), item.value);
    option.title = item.value;
    select.add(option);
  }
  // An offline agent or a changed catalog must not erase saved selections.
  const missing = selected && !choices.some(item => item.value === selected);
  const stale = info && missing && selected !== current;
  if (missing) {
    const name = choiceLabel({value:selected}, effort);
    select.add(new Option(name + (stale ? "（未列出）" : ""), selected));
  }
  select.value = selected;
  select.disabled = pending || (!choices.length && !selected);
  select.ariaInvalid = stale ? "true" : "false";
  select.title = stale ? "Agent 未列出原设置「" + selected + "」，请重新选择或使用默认值" :
    error || select.selectedOptions[0].text;
}

function agentRow(settings, saved, draft) {
  const {role, name} = saved;
  const row = node("div", "", "role-row");
  row.dataset.role = role;
  const [icon, description] = roleDetails[role];
  const title = node("div", "", "role-name");
  title.append(flowIcon(icon), node("b", name), node("small", description));

  const provider = node("select");
  provider.setAttribute("aria-label", name + "的执行程序");
  if (["blind", "diversity"].includes(role)) provider.add(new Option("跟随审图总监", "inherit"));
  for (const item of settings.providers) {
    const option = new Option(item.name + (item.available ? "" : "（不可用）"), item.id);
    option.disabled = !item.available;
    provider.add(option);
  }
  if (![...provider.options].some(o => o.value === draft.provider)) {
    const missing = new Option(draft.provider + "（未找到）", draft.provider);
    missing.disabled = true;
    provider.add(missing);
  }
  provider.add(new Option("＋ 添加本机 Agent…", "_add"));
  provider.value = draft.provider;
  const model = node("select");
  model.setAttribute("aria-label", name + "的模型");
  const effort = node("select");
  effort.setAttribute("aria-label", name + "的推理强度");
  const preview = node("small", "", "role-preview");
  row.append(title, provider, model, effort, preview);

  provider.onchange = () => {
    if (provider.value === "_add") {
      provider.value = draft.provider;
      toggleRegistration(true, role);
      return;
    }
    draft.provider = provider.value;
    const restore = saved.provider === draft.provider && draft.provider !== "inherit";
    draft.model = restore ? saved.model : "";
    draft.effort = restore ? saved.effort : "";
    updateRoleHints();
  };
  model.onchange = () => {
    draft.model = model.value;
    draft.effort = "";
    updateRoleHints();
  };
  effort.onchange = () => {
    draft.effort = effort.value;
    updateRoleHints();
  };
  return {row, saved, draft, model, effort, preview};
}

function refreshAgentChoices() {
  const judge = agentRows.find(item => item.draft.role === "judge");
  for (const {row, draft, model, effort, preview} of agentRows) {
    const inherited = draft.provider === "inherit";
    const id = inherited ? judge.draft.provider : draft.provider;
    const agent = agentConnections.get(id);
    const unavailable = !agent?.provider.available;
    row.classList.toggle("unavailable", unavailable);
    model.hidden = effort.hidden = inherited || unavailable;
    preview.hidden = !model.hidden;
    if (model.hidden) {
      preview.textContent = unavailable ? "此程序不可用，请重新分配" :
        [agent.provider.name, judge.model.selectedOptions[0].text, judge.effort.selectedOptions[0].text].join(" · ");
      preview.title = preview.textContent;
      continue;
    }
    fillChoices(model, draft.model, agent.catalog.read());
    fillChoices(effort, draft.effort, agent.catalog.forModel(draft.model), true);
  }
  for (const {catalog, result, check, provider} of agentConnections.values()) {
    if (!provider.available) continue;
    const base = catalog.requests.get("");
    const info = base?.info;
    const active = agentRows.filter(({draft}) => draft.provider === provider.id)
      .map(({draft}) => catalog.requests.get(draft.model));
    active.push(base);
    const busy = active.some(item => item && !item.info && !item.error);
    const failure = active.find(item => item?.error);
    check.disabled = busy;
    check.textContent = busy ? "连接中…" : failure ? "重试" : info ? "重新连接" : "连接";
    result.className = failure ? "error-line" : info ? "agent-connected" : "";
    result.textContent = failure ? failure.error : info ? [
      "已连接", info.models.length ? info.models.length + " 个模型" : "使用程序默认模型",
      info.image ? "支持图片输入" : "仅文本输入",
    ].join(" · ") : busy ? "正在读取模型与推理选项" : "未连接";
  }
}

function assignmentChanged({saved, draft}) {
  return saved.provider !== draft.provider || (draft.provider !== "inherit" &&
    (saved.model !== draft.model || saved.effort !== draft.effort));
}

function updateRoleHints() {
  refreshAgentChoices();
  let changed = 0;
  for (const item of agentRows) {
    const dirty = assignmentChanged(item);
    item.row.classList.toggle("changed", dirty);
    if (dirty) changed++;
  }
  const error = cfg.agentSettings.error;
  agentMessage(changed ? changed + " 个角色有改动，保存后从下一次调用生效。" : error, !changed && !!error);
}

function currentAssignments() {
  return agentRows.map(({draft}) => ({...draft}));
}

function agentMessage(text, error = false) {
  $("agentMessage").classList.toggle("error-line", error);
  $("agentMessage").textContent = text || ($("registration").hidden ? "保存后从下一次调用生效，正在进行的任务不会中断。" : "");
}

function providerRow(provider) {
  const {id, name, available, discovered} = provider;
  const builtin = provider.builtin || id === "codex";
  const catalog = agentConnections.get(id)?.catalog || agentCatalog(id, refreshAgentChoices);
  const line = node("div", "", "provider-row");
  const source = node("small", builtin ? "内置" : discovered ? "自动发现" : "手动添加", "agent-source");
  const result = node("small", available ? "未连接" : "程序不可用");
  result.setAttribute("role", "status");
  const check = flowAction("连接", () => {
    catalog.requests.clear();
    catalog.read();
    refreshAgentChoices();
  });
  check.setAttribute("aria-label", "连接 " + name);
  check.disabled = !available;
  agentConnections.set(id, {provider, catalog, result, check});
  if (builtin && available) catalog.read();
  line.append(node("b", name), source, result, check);
  if (!builtin && !discovered) {
    const remove = flowAction("移除", () => {
      if ([...cfg.agentSettings.roles, ...currentAssignments()].some(r => r.provider === id)) {
        return agentMessage("请先改派使用此程序的角色并保存", true);
      }
      if (confirm("从工坊移除「" + name + "」？本机程序会保留。")) {
        updateAgents("remove_agent", {provider:id});
      }
    }, "danger-ghost text-btn");
    line.append(remove);
  }
  return line;
}

function resetAgentConnections(keep = []) {
  for (const [id, {catalog}] of agentConnections) {
    if (keep.some(provider => provider.id === id)) continue;
    catalog.requests.clear();
    agentConnections.delete(id);
  }
}

function renderAgents(settings, keepEdits = false) {
  const heading = node("div", "", "role-row role-heading");
  for (const title of ["任务角色", "执行程序", "模型", "推理强度"]) heading.append(node("span", title));
  $("roleTable").replaceChildren(heading);
  $("assignProvider").replaceChildren(new Option("仅添加，稍后再分配", ""));
  agentRows = settings.roles.map(saved => {
    const {role, name, provider, model, effort} = saved;
    const edit = keepEdits && agentRows.find(item => item.saved.role === role && assignmentChanged(item));
    const initial = provider === "inherit" ? {role, provider, model:"", effort:""} : {role, provider, model, effort};
    const item = agentRow(settings, saved, edit ? edit.draft : initial);
    $("roleTable").append(item.row);
    $("assignProvider").add(new Option(name, role));
    return item;
  });
  $("registryPath").textContent = settings.registryPath;
  $("providerList").replaceChildren(...settings.providers.map(providerRow));
  for (const {name, hint} of settings.suggestions || []) {
    const line = node("div", "", "provider-row");
    line.append(node("b", name), node("small", hint));
    $("providerList").append(line);
  }
  updateRoleHints();
}

async function openAgents(role) {
  const dialog = $("agentDialog");
  if (dialog.open) return;
  agentRows = [];
  $("roleTable").replaceChildren();
  $("providerList").replaceChildren();
  dialog.showModal();
  await updateAgents("agent_settings");
  dialog.querySelector(".panel-body").scrollTop = 0;
  if (role) $("roleTable").querySelector('[data-role="' + role + '"] select')?.focus();
}

function toggleRegistration(open, role = "") {
  const dialog = $("agentDialog");
  dialog.classList.toggle("adding-agent", open);
  $("registration").hidden = $("pickProvider").hidden = !open;
  $("saveAgents").hidden = open;
  $("addProvider").setAttribute("aria-expanded", String(open));
  $("addProvider").textContent = open ? "返回角色分配" : "添加 Agent";
  $("assignProvider").value = role;
  if (!dialog.open) return;
  if (open) agentMessage("");
  else updateRoleHints();
  (open ? $("providerName") : $("addProvider")).focus();
}

async function updateAgents(action, data) {
  const dialog = $("agentDialog");
  const target = $("assignProvider").value;
  const buttons = ["pickProvider","saveAgents","reloadAgents","agentClose","addProvider","assignProvider"];
  for (const id of buttons) $(id).disabled = true;
  $("roleTable").inert = $("providerList").inert = true;
  dialog.oncancel = e => e.preventDefault();
  try {
    agentMessage(action === "add_agent" ? "请在系统窗口中选择并确认可信的程序" :
      action === "agent_settings" ? "正在扫描本机 Agent…" : "正在更新…");
    const settings = await call(action, data);
    if (!settings) return agentMessage("已取消添加");
    $("roleTable").inert = $("providerList").inert = false;
    cfg.agentSettings = settings;
    applyReadyState(cfg.ready);
    render(true);
    if (action === "save_agent_settings") {
      dialog.close();
      toast(settings.error || "Agent 分配已保存，从下一次调用生效");
    } else {
      resetAgentConnections(action === "agent_settings" ? [] : settings.providers);
      renderAgents(settings, true);
      if (action === "add_agent") {
        toggleRegistration(false);
        $("providerName").value = $("providerArgs").value = "";
        const added = settings.providers.at(-1);
        const chosen = settings.roles.find(r => r.role === target);
        if (chosen) {
          const select = $("roleTable").querySelector('[data-role="' + target + '"] select');
          select.value = added.id;
          select.onchange();
          select.focus();
          agentMessage("已为" + chosen.name + "选择「" + added.name + "」，保存分配后生效");
        } else {
          agentMessage("已添加「" + added.name + "」，可在上方分配角色");
          agentConnections.get(added.id).check.focus();
        }
      }
    }
  } catch (error) {
    if (!agentRows.length) renderAgents(cfg.agentSettings);
    agentMessage(error.message, true);
  } finally {
    for (const id of buttons) $(id).disabled = false;
    $("roleTable").inert = $("providerList").inert = false;
    dialog.oncancel = null;
  }
}

function setupAgents() {
  const dialog = $("agentDialog");
  const assignment = node("label", "分配给");
  const select = node("select");
  select.id = "assignProvider";
  assignment.append(select);
  $("registration").querySelector(".register-row").append(assignment);
  $("registration").onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing && e.target.tagName === "INPUT") {
      e.preventDefault();
      $("pickProvider").click();
    }
  };
  $("pickProvider").classList.add("primary-sm");
  $("pickProvider").hidden = true;
  dialog.querySelector(".panel-foot").append($("pickProvider"));
  $("agentButton").disabled = false;
  $("agentButton").onclick = () => openAgents();
  $("agentClose").onclick = () => dialog.close();
  dialog.onclose = () => {
    resetAgentConnections();
    toggleRegistration(false);
    $("providerArgs").value = $("providerName").value = "";
  };
  $("addProvider").onclick = () => toggleRegistration($("registration").hidden);
  $("pickProvider").onclick = () => {
    const name = $("providerName").value.trim();
    if (!name) {
      $("providerName").focus();
      return agentMessage("请先填写 Agent 名称", true);
    }
    return updateAgents("add_agent", {name, args:$("providerArgs").value});
  };
  $("reloadAgents").onclick = () => updateAgents("agent_settings");
  $("saveAgents").onclick = () => updateAgents("save_agent_settings", {roles:currentAssignments()});
}
