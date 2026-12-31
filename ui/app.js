const $ = (id) => document.getElementById(id);

let cfg,
  runs = [],
  characters = characterHistory([]),
  selected = null,
  activeTarget = "body",
  draftScope = "pair",
  lastRecord = null,
  step = 2,
  version = "",
  latest = true,
  refreshQueue = Promise.resolve(),
  submitting = false,
  showRuler = false,
  comparingBase = false,
  pollTimer = null,
  styleId = "figure_25d",
  autoStyle = false,
  previewTimer = null,
  promptVersion = 0;

const labels = {
  queued: "排队等待",
  planning: "解析设定",
  generating: "生成中",
  reviewing: "独立审图中",
  deciding: "择优判定",
  done: "已完成",
  paused: "已暂停",
  failed: "运行中断",
  "needs-review": "待人工复核",
};

const modes = {
  full: "分阶锁定",
  direct: "快速成稿",
  expression: "神态变体",
};

const targetNames = {
  body: "全身素体",
  head: "头部特写",
};

const RULER_SPECS = {
  body: [
    [4.5, "头顶基准"],
    [16.8, "下巴"],
    [25.5, "胸线"],
    [34.0, "腰线"],
    [42.0, "臀线 · 腿长起点"],
    [68.5, "膝线"],
    [95.5, "脚底基线"],
  ],
  head: [
    [8, "颅顶基准"],
    [38, "眉弓线"],
    [52, "眼心线"],
    [64, "鼻尖"],
    [73, "唇线"],
    [86, "下巴"],
  ],
};

const node = (type, text = "", cls = "") => {
  const n = document.createElement(type);
  if (text) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};

let toastTimer;
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 4500);
}

async function call(action, data = {}) {
  try {
    return await window.__TAURI__.core.invoke("studio", { action, data });
  } catch (error) {
    throw new Error(String(error));
  }
}

async function agentOptions(provider, model = "") {
  const ticket = await call("agent_options", {provider, model});
  for (;;) {
    await new Promise(resolve => setTimeout(resolve, 180));
    const options = await call("agent_options_result", ticket);
    if (options) return options;
  }
}

async function saveArtwork(button, src, title, slices = false) {
  button.disabled = true;
  try {
    const key = new URL(src).pathname.slice(1);
    const file = await call("export", { key, title, slices });
    toast(`已保存到下载文件夹 · ${file}`);
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

const stagesOf = (target) => cfg?.pipelines?.[target] || [];
const current = () => runs.find((s) => s.id === selected);

function applyReadyState(ready) {
  cfg.ready = ready;
  $("link").textContent = ready ? "Codex 已登录" : "登录 ChatGPT";
  $("checkLink").title = ready ? "重新检测 Codex 登录状态" : "使用内置 Codex 登录 ChatGPT";
  $("checkLink").classList.toggle("on", ready);
  modeChange();
}

const styleOf = (id) => cfg.styles[id] || cfg.styles[cfg.defaultStyle];
const checksOf = (text) =>
  text
    .split("\n")
    .map((x) => x.trim())
    .filter(Boolean);

function renderStyles() {
  const box = $("styles");
  box.replaceChildren();
  box.add(new Option(autoStyle ? "按描述 · " + styleOf(styleId).label : "按描述识别", "auto"));
  for (const [id, st] of Object.entries(cfg.styles)) {
    const option = new Option(st.label, id);
    option.title = st.summary || "";
    box.add(option);
  }
  box.value = autoStyle ? "auto" : styleId;
  box.title = styleOf(styleId).summary || "";
}

function selectStyle(id, override = null, resolved = null) {
  autoStyle = id === "auto";
  if (autoStyle) id = resolved || cfg.defaultStyle;
  styleId = cfg.styles[id] ? id : cfg.defaultStyle;
  const st = styleOf(styleId);
  const src = override || st;
  $("spRender").value = src.render || "";
  $("spFace").value = src.face || "";
  $("spBody").value = src.body || "";
  $("spChecks").value = (src.checks || []).join("\n");
  $("spDelete").hidden = !st.custom;
  $("spName").value = "";
  renderStyles();
  syncStyleEdited();
}

// The local resolver also runs at submission, even if the preview is pending.
function previewPrompt() {
  clearTimeout(previewTimer);
  const version = ++promptVersion;
  const heads = $("heads");
  heads.options[0].text = "按描述识别";
  if (!autoStyle && heads.value !== "auto") return;
  const brief = $("brief").value;
  previewTimer = setTimeout(async () => {
    let hint;
    try { hint = await call("prompt_defaults", { brief }); }
    catch { return; }
    if (version !== promptVersion || brief !== $("brief").value) return;
    if (heads.value === "auto") heads.options[0].text = "按描述 · " + hint.head_count + " 头身";
    if (autoStyle && !styleEdits() && hint.style !== styleId) {
      selectStyle("auto", null, hint.style);
      render(true);
    }
  }, 140);
}

function styleEdits() {
  const st = styleOf(styleId);
  const cur = {
    render: $("spRender").value.trim(),
    face: $("spFace").value.trim(),
    body: $("spBody").value.trim(),
    checks: checksOf($("spChecks").value),
  };
  const same =
    cur.render === st.render &&
    cur.face === st.face &&
    cur.body === st.body &&
    cur.checks.join("\n") === (st.checks || []).join("\n");
  return same ? null : cur;
}

function syncStyleEdited() {
  $("styleEdited").hidden = !styleEdits();
}

function currentTraits() {
  const out = {};
  for (const sel of $("traits").querySelectorAll("select")) out[sel.dataset.key] = sel.value;
  return out;
}

function renderTraits(keep = {}) {
  const male = $("gender").value === "male";
  const prev = { ...currentTraits(), ...keep };
  const box = $("traits");
  box.replaceChildren();
  for (const key of ["bone", "face_shape", "eye_shape", "brow", "aegyo", "nose", "lips", "body_type"]) {
    const t = cfg.traits[key];
    const wrap = node("label", t.label);
    wrap.htmlFor = "trait-" + key;
    wrap.hidden = key === "body_type" && activeTarget === "head";
    const sel = node("select");
    sel.id = "trait-" + key;
    sel.dataset.key = key;
    sel.add(new Option("自动", "auto"));
    for (const [oid, o] of Object.entries(t.options)) {
      if (male && (o.female_only || !o.male_ok)) continue;
      sel.add(new Option(o.label, oid));
    }
    sel.value = [...sel.options].some((o) => o.value === prev[key]) ? prev[key] : "auto";
    wrap.append(sel);
    box.append(wrap);
  }
}

function rebuildParentOptions() {
  const prior = $("parent").value;
  $("parent").replaceChildren();
  for (const s of runs) {
    if (s.status === "done" && (s.target || "head") === activeTarget) {
      $("parent").add(new Option(`${s.name} · ${s.id.slice(9, 15)}`, s.id));
    }
  }
  const prompt = $("parent").options.length ? "请选择原角色定稿" : "需先生成至少一位同类型角色定稿";
  $("parent").add(new Option(prompt, ""), 0);
  $("parent").value = [...$("parent").options].some(o => o.value === prior) ? prior : "";
}

const drafts = new Map();
const chosenHeads = new Map();
const personalKey = "galatea.characterPresets.v1";
const blank = { id: "blank", name: "", brief: "" };
let profile = blank, baseline = "", lastProfile = blank, personal = [];
let showingSample = false;

function formData() {
  const payload = {
    name: $("name").value,
    brief: $("brief").value,
    target: activeTarget,
    mode: $("mode").value,
    parent: $("mode").value === "expression" ? $("parent").value : "",
    threshold: $("threshold").value,
    retries: $("retries").value,
    static_rounds: $("staticRounds").value,
    style: autoStyle ? "auto" : styleId,
    gender: $("gender").value,
    age: $("age").value,
    head_count: $("heads").value,
    traits: currentTraits(),
  };
  const edits = styleEdits();
  if (edits) payload.style_prompt = edits;
  return payload;
}

// The output scope is independent of the character and survives preset switches.
function fingerprint() {
  const { target, ...fields } = formData();
  return JSON.stringify(fields);
}

function setTarget(target) {
  activeTarget = target === "head" ? "head" : "body";
  const head = activeTarget === "head";
  $("ratioField").hidden = $("bodyPromptLabel").hidden = $("spBody").hidden = head;
  $("trait-body_type").parentElement.hidden = head;
  $("traitsTitle").textContent = head ? "骨相与五官" : "骨相、五官与体型";
  rebuildParentOptions();
  modeChange();
}

function defaultRedraws(paired) {
  if (!paired) return 2;
  let saved;
  try { saved = localStorage.getItem("galatea.drawingRetries"); } catch {}
  return /^[0-5]$/.test(saved) ? Number(saved) : 4;
}

function fill(p) {
  const sp = p.spec || p;
  $("name").value = p.name || "";
  $("brief").value = p.builtin ? p.brief.replace(/^\d+\s*岁/, "") : p.brief;
  if (p.spec) {
    selectStyle(sp.style.id, sp.style);
  } else {
    selectStyle(p.style || (p === blank ? "auto" : cfg.defaultStyle), p.style_prompt);
  }
  $("gender").value = sp.gender || "auto";
  $("age").value = sp.age ?? "";
  $("heads").value = sp.head_count || (p === blank ? "auto" : "9");
  previewPrompt();
  // Earlier full-body records predate the bone field. Only restore it for an exact image match.
  const preset = p.spec && p.body_identity && basePreset();
  renderTraits(Object.fromEntries(Object.keys(cfg.traits).map(k =>
    [k, sp.traits?.[k] || preset?.traits?.[k] || "auto"])));
  $("mode").value = p.mode || "full";
  $("threshold").value = p.threshold ?? 90;
  const paired = draftScope === "pair" && $("mode").value !== "expression";
  delete $("retries").dataset.singleValue;
  delete $("retries").dataset.pairedValue;
  $("retries").dataset.paired = String(paired);
  $("retries").value = p.drawing_limit ?? p.retries ?? defaultRedraws(paired);
  $("staticRounds").max = cfg.staticRounds.max;
  let preferred;
  try { preferred = Number(localStorage.getItem("galatea.staticRounds")); } catch {}
  $("staticRounds").value = p.static_rounds ?? (Number.isInteger(preferred) && preferred>=1 && preferred<=cfg.staticRounds.max ? preferred : cfg.staticRounds.default);
  setTarget(activeTarget);
  $("parent").value = p.parent || "";
  updateCount();
}

function syncEditor() {
  const dirty = fingerprint() !== baseline;
  const personalActive = personal.some(p => p.id === profile.id);
  for (const b of $("presets").children) {
    const active = profile.id === b.dataset.id;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  }
  $("personal").hidden = !personal.length;
  $("myPresets").value = personalActive ? profile.id : "";
  $("forget").hidden = !personalActive;
  $("resetPreset").hidden = !dirty;
  $("resetPreset").textContent = profile.spec ? "还原设定" : profile === blank ? "清空" : "恢复预设";
  $("draftState").textContent = selected ? "创作记录" : dirty ? "草稿已修改" :
    profile.builtin ? "内置预设" : personalActive ? "我的预设" : "新草稿";
  $("savePreset").hidden = $("mode").value === "expression";
  $("sample").textContent = selected || showingSample ? "返回草稿" : "查看流程样板";
}

function resetView(keepStage = false) {
  latest = !keepStage;
  version = "";
  comparingBase = false;
  $("refinePanel").hidden = true;
  syncEditor();
  render(true);
}

function showProfile(p, { history = false, reset = false } = {}) {
  const keepStage = !latest && !history && !selected && !showingSample &&
    !$("timeline").hidden && !profile.spec && !p.spec;
  if (!selected && baseline) lastProfile = profile;
  profile = p;
  showingSample = false;
  selected = history ? p.id : null;
  if (history) lastRecord = p.id;
  activeTarget = history ? p.target || "head" : draftScope === "head" ? "head" : "body";
  if (reset) drafts.delete(p.id);
  fill(p);
  baseline = fingerprint();
  if (!history && drafts.has(p.id)) fill(drafts.get(p.id));
  $("editor").scrollTop = 0;
  $("flowBody").hidden = !history || (p.status === "done" && !p.model_busy &&
    !["failed", "paused"].includes(p.model_status));
  toggleArtMenu(false);
  resetView(keepStage);
  if (history) {
    const entry = $("history").querySelector('[aria-current="true"]');
    if (entry?.hidden) {
      historyFilter = "all";
      $("historySearch").value = "";
      filterHistory();
    }
    entry?.scrollIntoView({block:"nearest"});
  }
  if ($("previewTop").getBoundingClientRect().top < 0)
    $("previewTop").scrollIntoView({ block: "start" });
}

function select(id) {
  const run = runs.find(r => r.id === id);
  if (run) showProfile(run, { history: true });
  else showProfile(lastProfile);
  $("previewTop").scrollIntoView({ block: "start" });
}

function edit() {
  if (!baseline) return;
  modeChange();
  const leaveHistory = Boolean(selected) || showingSample;
  selected = null;
  showingSample = false;
  updateCount();
  if (fingerprint() !== baseline) drafts.set(profile.id, formData());
  else drafts.delete(profile.id);
  if (leaveHistory) resetView();
  else {
    syncEditor();
    render(true);
  }
}

function updateCount() {
  $("count").textContent = `${$("brief").value.length} / 2200`;
}

function listPersonal() {
  $("myPresets").replaceChildren(new Option("我的预设", ""));
  for (const p of personal) $("myPresets").add(new Option(p.name, p.id));
}

function savePersonal(items) {
  try {
    localStorage.setItem(personalKey, JSON.stringify(items));
  } catch {
    toast("无法保存预设，请检查可用存储空间");
    return false;
  }
  personal = items;
  listPersonal();
  return true;
}

$("savePreset").onclick = () => {
  if (!$("form").reportValidity()) return;
  const data = formData();
  const name = data.name.trim();
  if (!name || !data.brief.trim()) return toast("请填写角色名和描述");
  const previous = personal.find(p => p.name === name);
  if (previous && !confirm(`更新我的预设「${name}」？`)) return;
  const id = previous?.id || "custom-" + Date.now();
  const origin = basePreset()?.id;
  const item = { ...data, name, id, origin };
  if (!savePersonal([item, ...personal.filter(p => p.id !== id)])) return;
  showProfile(item, { reset: true });
  toast(`已保存到我的预设 · ${name}`);
};
$("myPresets").onchange = () => {
  const p = personal.find(p => p.id === $("myPresets").value);
  if (p) showProfile(p);
  else syncEditor();
};
$("forget").onclick = () => {
  if (!confirm(`删除我的预设「${profile.name}」？已生成的作品会保留。`)) return;
  if (!savePersonal(personal.filter(p => p.id !== profile.id))) return;
  drafts.delete(profile.id);
  showProfile(cfg.presets[0]);
};
$("newCharacter").onclick = () => {
  showProfile(blank);
  $("name").focus();
};
$("resetPreset").onclick = () => showProfile(profile, { reset: true });
$("showDraft").onclick = () => {
  if (selected) select(null);
  else if (showingSample) $("sample").click();
  else $("editor").scrollTop = 0;
};
$("createAnother").onclick = () => $("newCharacter").click();
$("showHistory").onclick = () => {
  if (!runs.length) return toast("还没有作品。生成角色后，可以在这里查看进度和结果。");
  if (selected) return $("historySearch").focus();
  const previous = runs.find(r => r.id === lastRecord);
  const active = queueItems(runs)[0]?.run;
  select((previous || active || runs[0]).id);
};

function initPresets() {
  try {
    const items = JSON.parse(localStorage.getItem(personalKey) || "[]");
    if (Array.isArray(items)) personal = items;
  } catch {
    toast("读取本机预设失败，仍可使用内置预设");
  }
  listPersonal();
  for (const p of cfg.presets) {
    const b = node("button");
    b.type = "button";
    b.dataset.id = p.id;
    const face = node("span", "", "portrait");
    face.style.backgroundImage = `url("${pic("preset/" + p.id + "/head", stagesOf("head").length - 1)}")`;
    b.title = `${p.age} 岁 · ${p.tag}`;
    b.append(face, node("b", p.name), node("small", cfg.traits.face_shape.options[p.traits.face_shape].label));
    b.onclick = () => showProfile(p);
    $("presets").append(b);
  }
}

function modeChange() {
  if (!cfg) return;
  const mode = $("mode").value;
  const paired = draftScope === "pair" && mode !== "expression";
  const redraw = $("retries");
  if (!selected && redraw.dataset.paired !== String(paired)) {
    redraw.dataset[paired ? "singleValue" : "pairedValue"] = redraw.value;
    redraw.value = redraw.dataset[paired ? "pairedValue" : "singleValue"] ?? defaultRedraws(paired);
    redraw.dataset.paired = String(paired);
  }
  for (const button of document.querySelectorAll(".target-switch button")) {
    const scope = button.dataset.target;
    const active = scope === (paired ? "pair" : activeTarget);
    button.hidden = scope === "pair" && mode === "expression";
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
  $("goText").textContent = submitting ? "正在提交…" : mode === "expression" ? "生成神态变体" :
    paired ? "生成完整角色" : activeTarget === "body" ? "生成全身三视图" : "生成头部特写";
  $("source").hidden = mode !== "expression";
  $("charFields").hidden = $("traitsPanel").hidden = $("stylePrompt").hidden = mode === "expression";
  $("age").parentElement.hidden = $("gender").parentElement.hidden = mode === "expression";
  if (mode === "expression") {
    $("brief").placeholder =
      "只描述要调整的新神态、视线与嘴角变化，例如：轻抬一侧眉梢，闭口浅笑，目光微向左看…";
  } else {
    $("brief").placeholder =
      "描述身份、性格、瞳色和肤色等细节。下方可微调五官与体型。";
  }
  const blocker = submissionBlocker(paired);
  $("demo").disabled = !!agentBlocker(cfg.agentSettings, cfg.ready, "full", false);
  $("go").disabled = submitting || !!blocker;
  $("go").title = blocker;
  $("hint").textContent = blocker || (mode === "expression" ? "沿用原角色定稿，仅改变神态" :
    paired ? "依次绘制全身和头部，定稿后自动静态精修、验收并保存" :
    activeTarget === "head" && profile.spec && bodySource() ? "沿用全身定稿，头部完成后自动静态精修、验收并保存" :
    (mode === "full" ? "分 " + stagesOf(activeTarget).length + " 个阶段绘制" : "直接绘制成稿") + "，自动审图与返修");
}

function pic(id, name) {
  return `artwork://localhost/${id}/${encodeURIComponent(name)}`;
}
function samplePic(target, idx) {
  return `artwork://localhost/sample/${target}/${idx}`;
}

function baseCompareSrc(s, viewStep) {
  if (!s) return null;
  if (s.mode === "expression") {
    return s.has_base ? pic(s.id, "base.png") : null;
  }
  if (s.mode === "full" && viewStep > 0 && s.accepted[viewStep - 1]) {
    return pic(s.id, s.accepted[viewStep - 1]);
  }
  return null;
}

function buildRulerDOM(container, target) {
  container.replaceChildren();
  for (const x of [33.33, 66.67]) {
    const col = node("div", "", "ruler-col");
    col.style.left = x + "%";
    container.append(col);
  }
  for (const [pct, title] of RULER_SPECS[target] || RULER_SPECS.body) {
    const line = node("div", "", "ruler-line");
    line.style.top = pct + "%";
    line.append(node("span", title));
    container.append(line);
  }
}

function syncRulers(viewTarget) {
  for (const id of ["rulers", "bigRulers"]) {
    const el = $(id);
    el.hidden = !showRuler;
    if (showRuler) buildRulerDOM(el, viewTarget);
  }
  $("rulerBtn").classList.toggle("active", showRuler);
  $("dialogRuler").classList.toggle("active", showRuler);
}

function formatTime(unixSec) {
  return new Date(unixSec * 1000).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function basePreset() {
  if (profile.spec) {
    return profile.body_identity && cfg.presets.find(p => p.body_identity === profile.body_identity);
  }
  return cfg.presets.find(p => p.id === (profile.origin || profile.id));
}

function bodySource() {
  if (activeTarget !== "head" || $("mode").value === "expression") return "";
  if (profile.spec) {
    const finishedBody = profile.target === "body" && profile.status === "done";
    return finishedBody || profile.body_identity ? profile.id : "";
  }
  return basePreset()?.id || "";
}

function selectedHead(record) {
  return record.heads.find(h => h.id === chosenHeads.get(record.id)) || record.heads[0];
}

function pairedRun(s) {
  const record = characters.byRun.get(s?.id);
  if (!record?.body || !record.heads.length) return null;
  return s.target === "body" ? selectedHead(record) : record.body;
}

let modelIssue = null;
const startingModels = new Set();

const modelRegions = {
  eyes: "眼部", ears: "耳部", nose: "鼻部", mouth: "唇部",
  contour: "颧骨与下颌", hands: "手部", feet: "足部", trunk: "躯干与肌肉",
};
const modelControls = {
  head_width: "头宽", head_depth: "头深", gap: "腿间距", hem: "裤脚宽度", span: "臂展",
  legs: "双腿总宽", face_uv: "五官纹理采样宽度", decal: "面部贴图范围", brow: "眉弓起伏",
  socket: "眶上沟深度", globe: "眼球前突量", tear_fill: "眼下填充量", lids: "睑缘厚度",
  aperture: "睑裂高度", eye_plane: "眼球扁平度", iris_height: "虹膜高度", fork: "对耳轮分叉起伏",
  helix: "耳轮厚度", antihelix: "对耳轮起伏", concha: "耳甲腔深度", ear_tilt: "上耳廓外张量",
  ear_flare: "耳廓外张量", nose: "鼻部前突量", ala: "鼻翼起伏", softness: "面部平滑度",
  lip_pad: "唇部体积", lip_cleft: "唇缝深度", lips: "唇部起伏", lip_arc: "嘴角上扬弧度",
  jaw: "下颌宽度", cheek: "颧部饱满度", chin: "下巴前伸量", malar_smooth: "面颊平滑度",
  splay: "手指张开幅度", curl: "指尖弯曲度", thenar: "大鱼际过渡范围", thumb: "拇指根部体积",
  thumb_reach: "拇指外展幅度", palm_turn: "掌向", instep: "足背隆起", toes: "脚趾前伸量",
  arch: "足弓高度", chest: "胸廓厚度", top_ease: "上衣围度", strap_mode: "肩带",
  hem_back: "裤脚后缘余量", waist: "腰宽", shoulder: "肩臂融合范围", seam: "裤片融合范围",
  clavicle: "锁骨起伏", abdomen: "腹肌起伏", depth: "下肢厚度", inner_thigh: "膝上内缘间隙",
};

function modelRepairText(attempt, nextFit) {
  const repair = attempt?.repair;
  if (repair?.executed === false) return "没有新的安全修改方案";
  // Compare effective settings after clamping. Older journals only store
  // the next round's fit. Missing keys in a complete fit revert to 1.
  const before = attempt?.fit;
  const after = repair?.applied ?? nextFit;
  const changes = [];
  if (before && after) {
    for (const key of new Set([...Object.keys(before), ...Object.keys(after)])) {
      const from = before[key] ?? 1, to = after[key] ?? 1;
      if (!Number.isFinite(from) || !Number.isFinite(to) || from <= 0 || to === from) continue;
      const name = modelControls[key] || key;
      if (key === "palm_turn" || key === "strap_mode") {
        const options = key === "palm_turn" ? ["拇指朝内", "拇指朝外"] : ["无肩带", "有肩带"];
        changes.push(name + "改为" + (to === 1 ? "自动识别" : options[to < 1 ? 0 : 1]));
      } else if (to === 1) {
        changes.push(name + "恢复默认");
      } else {
        const percent = Math.round(Math.abs(to / from - 1) * 1000) / 10;
        changes.push(name + (to > from ? "增加 " : "减少 ") + (percent || "不足 0.1") + "%");
      }
    }
  }
  if (!changes.length && repair?.executed !== true) return "";
  const action = "已修模" + (repair?.actor ? "（" + repair.actor + "）" : "");
  if (changes.length) return action + " · " + changes.join("、");
  const proposed = Object.keys(repair?.adjustments || {}).map(k => modelControls[k] || k);
  return proposed.length ? action + " · 方案涉及" + proposed.join("、") : action;
}

function modelRoundText(attempt, nextFit) {
  const problems = Array.isArray(attempt?.local_issues) ? attempt.local_issues : [];
  const checks = problems.map(problem => {
    const key = problem === "眼窝至面颊横向折痕" ? "cheek_bend_deg" :
      problem === "口周至下巴横向折痕" ? "mouth_bend_deg" : null;
    const angle = key && attempt.geometry?.[key];
    if (!Number.isFinite(angle)) return problem;
    const bands = attempt.geometry.cheek_bands_deg;
    const region = key === "cheek_bend_deg" && bands &&
      Object.keys(bands).find(k => bands[k] === angle);
    const area = {brow: "眉弓", under_eye: "眼下", temple: "外眼角至太阳穴"}[region];
    return (area ? area + "折角" : problem) + " " + angle.toFixed(2) + "°";
  });
  const failed = [];
  for (const [key, region] of Object.entries(attempt?.specialists || {})) {
    if (region?.approved !== false && region?.blocking !== true) continue;
    const score = Number.isFinite(region.score) ? " " + region.score + " 分" : "";
    const [lowest] = Object.entries(region.scores || {})
      .filter(([, mark]) => Number.isFinite(mark)).sort((a, b) => a[1] - b[1]);
    const detail = [];
    if (lowest) detail.push(lowest[0] + " " + lowest[1] + " 分");
    if (region.blocking) detail.push("严重问题或证据不足");
    failed.push((modelRegions[key] || key) + score + (detail.length ? "（" + detail.join("，") + "）" : ""));
  }
  const identity = attempt?.identity;
  if (identity?.review && !identity.approved) {
    const marks = Object.entries(identity.review.scores || {}).map(([k,v])=>k+" "+v).join("，");
    failed.push("角色还原度 "+identity.review.score+" 分"+(marks?"（"+marks+"）":"")+" · "+identity.review.advice);
  } else if (identity?.failed?.length) {
    const titles = {spacing:"虹膜中心距", eye_y:"眼线高度", iris_w:"虹膜宽度", iris_h:"虹膜高度",
      canthus:"眼尾高差", lash_w:"睫毛跨度", lip_w:"嘴角间距", lip_y:"唇线位置"};
    failed.push("还原度测量超限 · "+identity.failed.map(k=>titles[k]||k).join("、"));
  }
  const vision = attempt?.vision;
  const overall = failed.length && vision?.approved ? "" : vision?.note;
  const summary = checks.join("、") || overall || (!failed.length && attempt?.repair?.design);
  return [failed.length && "专项未通过 · " + failed.join("、"), summary,
    modelRepairText(attempt, nextFit)].filter(Boolean).join("\n");
}

async function showModelReason(expanded) {
  const issue = modelIssue;
  if (!issue) return;
  $("modelExplanation").hidden = !expanded;
  $("modelWhy").setAttribute("aria-expanded", String(expanded));
  for (const button of document.querySelectorAll('#graph [aria-controls="modelExplanation"]')) {
    button.setAttribute("aria-expanded", String(expanded));
  }
  $("modelWhyLabel").textContent = expanded ? "收起原因" : "查看原因";
  if (!expanded || issue.loaded || issue.paused) return;
  issue.loaded = true;
  const box = $("modelRounds");
  box.textContent = "正在读取检查记录…";
  try {
    const report = await call("model_rejection", issue.keys);
    if (modelIssue !== issue) return;
    box.replaceChildren();
    // A later interrupted job can leave the previous rejection on disk.
    if (!report || (issue.note && report.reason && !report.reason.startsWith(issue.note)) ||
        !Array.isArray(report.attempts)) return;
    report.attempts.forEach((attempt, i) => {
      const text = modelRoundText(attempt, report.attempts[i + 1]?.fit);
      if (!text) return;
      const row = node("div");
      const detail = node("div");
      for (const line of text.split("\n")) detail.append(node("div", line));
      row.append(node("b", "造型第 " + (i + 1) + " 轮"), detail);
      box.append(row);
    });
  } catch (error) {
    if (modelIssue !== issue) return;
    issue.loaded = false;
    box.textContent = "检查记录读取失败，重新展开可再试。";
  }
}

function setRetryBusy(busy) {
  $("retryModel").disabled = busy;
  $("retryModelLabel").textContent = busy ? "正在启动…" : modelIssue?.retryLabel || "重试 3D 建模";
}

async function startModel(keys, issue = null) {
  if (startingModels.has(keys.head)) return;
  startingModels.add(keys.head);
  if (issue) setRetryBusy(true);
  else $("showModel").disabled = true;
  $("modelRetryError").hidden = true;
  try {
    await call("model_start", keys);
    // Stay on the diagram and let normal polling show the work as it happens.
    const run = current();
    if (run?.id === keys.head || pairedRun(run)?.id === keys.head) setFlowView(true);
    await refresh();
    schedulePoll();
  } catch (error) {
    if (issue && modelIssue === issue) {
      $("modelRetryError").textContent = "未能启动建模。" + error.message;
      $("modelRetryError").hidden = false;
    } else if (!issue) toast("未能启动建模。" + error.message);
  } finally {
    startingModels.delete(keys.head);
    if (modelIssue?.keys.head === keys.head) setRetryBusy(false);
    if (!issue) render(true);
  }
}

function renderModelIssue(body, head) {
  $("modelIssue").hidden = false;
  const step = failedModelStep(head);
  const key = [body.id, head.id, head.updated, head.model_status, head.model_note, head.model_ready, step].join("/");
  if (modelIssue?.key === key) return;
  const original = head.model_note?.trim() || "";
  const note = modelCheckNote(head, original);
  const paused = head.model_status === "paused";
  modelIssue = {key, keys: {body: body.id, head: head.id}, note: original, paused};
  const flow = head.model_workflow;
  const stop = !paused && flow?.stop;
  const stopped = {
    budget: flow?.repair_limit === 0 ? "本次未开启造型自动返修。" : "已用完本次造型返修次数。",
    unchanged: "修改没有改变检查结果，已停止重复送审。",
    no_plan: "修模师没有找到新的可行调整，已停止自动返修。",
  }[stop];
  if (stopped) modelIssue.retryLabel = "再次尝试";
  const postCheck = step === "motion" || step === "rig";
  const title = paused ? "3D 建模已暂停" : postCheck ? "3D " + flowSummary(head, true) :
    step ? "3D 验收未通过" : "3D 建模未完成";
  const short = note.replace("眼窝至面颊横向折痕", "眼窝和脸颊之间有折痕")
    .replace("口周至下巴横向折痕", "嘴周和下巴之间有折痕")
    .replace(motionRejection, "").replace(/^\s*·\s*/, "");
  $("modelIssueTitle").textContent = short ? title + " · " + (short.length > 36 ? short.slice(0, 36) + "…" : short) : title;
  $("modelIssueHint").textContent = step === "motion" ? "静态造型已通过。动作返修不占用造型返修次数。" :
    step === "rig" ? "静态造型已通过，骨骼绑定检查未通过。" :
    stopped ? (flow.repairs ? "已自动返修 " + flow.repairs + " 次。" : "") + stopped :
    "全身和头部定稿已保留。";
  const explanation = [];
  if (note.includes("眼窝至面颊横向折痕")) explanation.push("3D 白模从眼窝到面颊的过渡太陡，形成了横向折痕。");
  if (note.includes("口周至下巴横向折痕")) explanation.push("3D 白模从嘴周到下巴的过渡太陡，形成了横向折痕。");
  if (!explanation.length || note.length > 36) explanation.push(note || "这次建模没有留下具体原因。");
  explanation.push("再次尝试会沿用定稿，优先接着上次造型重新检查，并调用 Agent。" +
    (head.model_ready ? "上次通过检查的模型仍可查看。" : ""));
  $("modelCause").textContent = explanation.join("");
  $("modelRounds").replaceChildren();
  $("modelRetryError").hidden = true;
  showModelReason(false);
  setRetryBusy(startingModels.has(head.id));
}

$("modelWhy").onclick = () => showModelReason($("modelExplanation").hidden);
$("retryModel").onclick = () => modelIssue && startModel(modelIssue.keys, modelIssue);

function openStatic(keys, name) {
  const dialog = $("staticDialog"), start = $("staticStart"), status = $("staticStatus");
  $("staticTitle").textContent = name + " · 静态精修";
  $("staticClose").onclick = () => dialog.close();
  $("staticHistory").replaceChildren();
  status.textContent = "正在读取验收记录…";
  dialog.showModal();
  let timer, resume=false;
  const rounds = $("batchRounds");
  rounds.disabled = true;
  dialog.onclose = () => clearTimeout(timer);
  async function refresh(action) {
    start.disabled = true;
    try {
      const state = await call(action, {...keys,resume,limit:Number(rounds.value)});
      if (action==="static_start" || state.status!=="running") {
        await loadRuns();
        schedulePoll();
      }
      if (!dialog.open) return;
      const limit = state.limit ?? 4;
      rounds.value = String(limit);
      status.textContent = (state.round ? "第 " + state.round + " / "+limit+" 轮 · " : "") + state.note;
      const busy = state.status === "running";
      resume = state.status==="stopped" && state.round>0 && state.round<limit && state.history.some(row=>row.model) && (state.history.length===state.round ||
        (state.history.length>0 && state.history.length+1===state.round && state.note.includes("部件内部三角面自交")));
      start.disabled = busy;
      rounds.disabled = busy || resume;
      start.textContent = busy ? "验收中…" : resume ? "继续剩余轮次" : state.round ? "新建静态验收" : "精修并正式验收";
      $("staticHistory").replaceChildren();
      for (const row of [...state.history].reverse()) {
        const section = document.createElement("section");
        const title = document.createElement("strong");
        title.textContent = "第 " + row.round + " 轮 · " + (row.failed.length ? row.failed.join("、")+"未通过" : "静态验收通过");
        section.append(title);
        const scores = document.createElement("p");
        scores.textContent = Object.entries(row.scores).map(([k,v])=>k+" "+v).join("　");
        section.append(scores);
        if (row.reflection) {
          const check = document.createElement("details"), title = document.createElement("summary");
          const {trends, state, route, lessons, analysis} = row.reflection;
          title.textContent = "连续两次降分 · " + state;
          check.append(title);
          const lines = Object.entries(trends).map(([name, grades]) => name+"　"+grades.join(" → "));
          lines.push(route);
          if (row.reflection.uncertain?.length) lines.push("局部视图不足以证明退化　" + row.reflection.uncertain.join("、"));
          if (row.reflection.control) lines.push("新控制项　" + row.reflection.control + "　核验图　" + row.reflection.panel);
          if (row.reflection.verified_scores) lines.push("下一轮复测　" + Object.entries(row.reflection.verified_scores).map(([k,v])=>k+" "+v).join("　"));
          if (analysis) lines.push(analysis.evidence, analysis.cause, analysis.method, analysis.check, analysis.preserve);
          lines.push("复盘资料　"+Object.keys(lessons).join("、"));
          for (const text of lines) {
            const item = document.createElement("p");
            item.textContent = text;
            check.append(item);
          }
          section.append(check);
        }
        if (Object.keys(row.reused || {}).length) {
          const note = document.createElement("p");
          note.textContent = "证据相同，沿用同批判定　" + Object.entries(row.reused).map(([k,n])=>k+"（第 "+n+" 轮）").join("、");
          section.append(note);
        }
        if (row.reasons.length) {
          const reasons = document.createElement("details"), label = document.createElement("summary");
          label.textContent = "退回原因与修复建议";
          reasons.append(label);
          for (const reason of row.reasons) {
            const p = document.createElement("p");
            p.textContent = reason;
            reasons.append(p);
          }
          section.append(reasons);
        }
        for (const [type, label] of [["page","打开修前修后对照"],["model","在访达中显示 GLB"]]) {
          if (row.geometry_rejected) continue;
          const button = document.createElement("button");
          button.textContent = label;
          button.onclick = () => call("static_open",{...keys,round:row.round,action:type})
            .catch(err=>{status.textContent=err.message;});
          section.append(button);
        }
        if (["passed","save_failed"].includes(state.status) && !state.published && row.round === state.round && !row.failed.length) {
          const save = document.createElement("button");
          save.textContent = "保存并使用静态定稿";
          save.onclick = async () => {
            start.disabled = save.disabled = true;
            try {
              await call("static_publish", {...keys, revision:state.batch, source:row.model});
              await loadRuns();
              if (!dialog.open) return;
              dialog.close();
              window.openFigure(keys.body,keys.head,name,current()?.target);
            } catch (e) {
              status.textContent = e.message;
            } finally { start.disabled = save.disabled = false; }
          };
          section.append(save);
        }
        $("staticHistory").append(section);
      }
      if (busy) timer = setTimeout(()=>refresh("static_status"), 2500);
    } catch (err) {
      status.textContent = err.message;
      start.disabled = false;
    }
  }
  start.onclick = () => refresh("static_start");
  refresh("static_status");
}

function renderPair(s, partner) {
  const record = characters.byRun.get(s?.id);
  const head = s?.target === "head" ? s : partner;
  const canModel = partner && head.model_available && record.body.status === "done";
  const staticJob = head?.static_job;
  const needsRetry = canModel && !staticJob && !head.static_final && head.status === "done" && !head.model_busy &&
    ["failed", "paused"].includes(head.model_status);
  if (needsRetry) renderModelIssue(record.body, head);
  else {
    modelIssue = null;
    $("modelIssue").hidden = true;
  }
  $("pairProgress").hidden = !s?.head_pending && !partner && !record?.archivedModel;
  $("recordViews").hidden = !partner;
  $("staticDetail").hidden = !canModel || !!record?.archivedModel || head.status !== "done";
  $("staticDetail").textContent = staticJob && head.model_busy ? "查看静态进度" :
    staticJob && ["failed","paused"].includes(head.model_status) ? "查看静态退回原因" : "静态精修";
  $("staticDetail").onclick = () => openStatic({body:record.body.id,head:head.id},s.name);
  $("showModel").hidden = true;
  $("showModel").disabled = false;
  const versions = $("headVersion");
  versions.hidden = true;
  if ($("pairProgress").hidden) return;
  if (record?.archivedModel) {
    $("showModel").hidden = false;
    $("modelLabel").textContent = "查看 3D 模型";
    $("showModel").onclick = () => window.openFigure("", s.id, s.name, s.target);
    $("pairStatus").textContent = "保留原全身定稿对应的模型，可查看和导出";
    return;
  }
  if (!partner) {
    $("pairStatus").textContent = s.body_identity ? "全身已定稿 · 等待启动头部任务" :
      "1 / 3　全身" + labels[s.status] + " · 定稿后自动绘制头部";
    return;
  }
  chosenHeads.set(record.id, head.id);
  if (canModel && (!needsRetry || head.model_ready) && (!staticJob || head.model_ready || head.static_final)) {
    $("showModel").hidden = false;
    const building = startingModels.has(head.id);
    $("showModel").disabled = building;
    $("modelLabel").textContent = building ? "正在启动…" : head.model_busy ? "在窗口查看进度" : head.static_final ? "查看 3D 定稿" : needsRetry ? "查看上版 3D" :
      head.model_ready ? "查看 3D 模型" : "生成 3D 模型";
    $("showModel").onclick = head.model_busy || head.model_ready || head.static_final ?
      () => window.openFigure(record.body.id, head.id, s.name, s.target, false) :
      () => startModel({body: record.body.id, head: head.id});
  }
  for (const button of $("recordViews").children) {
    const active = button.dataset.target === s.target;
    button.setAttribute("aria-pressed", String(active));
    button.classList.toggle("active", active);
    button.onclick = () => { if (!active) select(partner.id); };
  }
  if (record.heads.length > 1) {
    versions.hidden = false;
    versions.replaceChildren(...record.heads.map((h, i) =>
      new Option(`头部 v${record.heads.length - i} · ${formatTime(h.created)} · ${h.model_status ? "3D " + flowSummary(h, true) : labels[h.status]}`, h.id)));
    versions.value = head.id;
  }
  $("pairStatus").textContent = head.status === "done" ?
    (staticJob && (head.model_busy || ["failed","paused"].includes(head.model_status)) ?
      (staticJob.round ? "静态 "+staticJob.round+"/"+staticJob.limit+" 轮 · " : "")+head.model_note :
      head.model_busy ? "正在制作 3D 模型" :
      head.static_final ? head.model_note : needsRetry ? "全身和头部已定稿" :
      head.model_ready && head.motion_pending?.length ? "3D 造型已通过 · " + head.motion_pending.join("、") + "动作画面待修" :
      head.model_ready ? "全身、头部和 3D 模型已完成" : "全身和头部均已完成") :
    "2 / 3　全身已定稿 · 头部" + labels[head.status];
}

$("headVersion").onchange = () => select($("headVersion").value);

function toggleArtMenu(open) {
  $("artMenu").hidden = !open;
  $("moreTools").setAttribute("aria-expanded", String(open));
}
$("moreTools").onclick = () => toggleArtMenu($("artMenu").hidden);
document.addEventListener("click", event => {
  if (!$("artMenu").hidden && !$("moreTools").contains(event.target)) toggleArtMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !$("artMenu").hidden) {
    toggleArtMenu(false);
    $("moreTools").focus();
  }
});
document.addEventListener("focusin", event => {
  if (!$("artMenu").hidden && !event.target.closest(".more-tools")) toggleArtMenu(false);
});

function renderWorkspace(s, partner) {
  const history = Boolean(s);
  $("library").hidden = !history;
  $("composer").hidden = history;
  $("workspace").classList.toggle("viewing", history);
  $("showHistory").setAttribute("aria-pressed", String(history));
  $("showDraft").setAttribute("aria-pressed", String(!history));
  $("artTitle").hidden = !!partner;
  $("artTitle").textContent = history ? (s.target === "head" ? "头部特写" : "全身三视图") :
    showingSample ? "流程样板" : "参考图";
  const waitingForHead = s?.head_pending && !partner && s.status === "done";
  const problem = (waitingForHead || ["failed", "needs-review", "paused"].includes(s?.status)) && !s.busy;
  $("sheetIssue").hidden = !problem;
  $("pauseTask").hidden = !s?.busy || s.external;
  $("control").hidden = !problem || s.external;
  $("chooseDraft").hidden = s?.status !== "needs-review" || !s.events.length;
  if (problem) {
    const review = s.status === "needs-review";
    $("sheetIssueTitle").textContent = waitingForHead ? "头部绘制还没开始" :
      review ? "图稿需要你确认" : s.status === "paused" ? "绘制已暂停" : "绘制未完成";
    const hint = $("sheetIssueHint");
    hint.textContent = waitingForHead ? "沿用这张全身定稿，继续绘制头部。" :
      review ? "可让画师按审图建议再修一轮，也可以查看候选稿并自行选用。" :
      s.pending ? "继续后会先审查已有图稿。" : "继续后会从中断的步骤恢复。";
    const reason = $("sheetReason");
    if (reason.dataset.run !== s.id) reason.open = false;
    reason.dataset.run = s.id;
    reason.hidden = !s.error;
    $("sheetError").textContent = s.error || "";
    $("control").textContent = waitingForHead ? "开始绘制头部" : review ? "按建议再修一轮" : "继续绘制";
  }
  $("showModel").classList.toggle("secondary", !!modelIssue || !!(s?.model_busy || partner?.model_busy));
  $("download").classList.toggle("primary-export", s?.status === "done" &&
    $("showModel").hidden && !modelIssue && !problem && !partner);
}

$("chooseDraft").onclick = () => {
  const versions = $("review").querySelector("details");
  versions.open = true;
  versions.scrollIntoView({block: "start"});
  versions.querySelector("summary").focus({preventScroll:true});
};

// Presets have dedicated artwork for every stage. Only actual runs expose job actions.
function referenceForDraft() {
  if (showingSample) return null;
  if ($("mode").value === "expression") {
    const run = runs.find(r => r.id === $("parent").value);
    return run ? { run, name: run.name } : null;
  }
  const base = basePreset();
  if (profile.spec) {
    if (profile.target === activeTarget) return { run: profile, name: profile.name };
    const paired = pairedRun(profile);
    if (paired) return { run: paired, name: paired.name };
  } else if (!profile.builtin && profile.traits) {
    const run = runs.find(s => s.status === "done" && s.mode === "full" && s.target === activeTarget &&
      s.name === profile.name && s.brief === profile.brief && s.spec?.style?.id === profile.style &&
      !s.spec.style.edited && s.spec.gender === profile.gender && s.spec.age === Number(profile.age) &&
      s.spec.head_count === profile.head_count &&
      Object.entries(profile.traits).every(([key, value]) => s.spec.traits[key] === value));
    if (run) return { run, name: run.name };
  }
  if (!base) return null;
  return {
    name: base.name,
    run: {
      id: `preset/${base.id}/${activeTarget}`, target: activeTarget, name: base.name, mode: "full",
      accepted: stagesOf(activeTarget).map((_, i) => String(i)),
    },
  };
}

function updateLightbox() {
  $("big").src = $("pic").src;
  $("dialogCaption").textContent = $("pic").alt;
}

function render(force = false) {
  if (!cfg || !baseline) return;
  const s = current();
  const partner = pairedRun(s);
  const viewTarget = s?.target || activeTarget;
  const ref = s ? null : referenceForDraft();
  const source = s || ref?.run;
  const stageList = stagesOf(viewTarget);
  const lastIdx = stageList.length - 1;
  const key = [selected, profile.id, activeTarget, step, version, s?.updated, s?.busy,
               ref?.run?.id, partner?.id, partner?.updated, partner?.status, s?.status, latest, showRuler, comparingBase, showingSample].join("/");
  if (!force && render.key === key) return;
  render.key = key;
  renderPair(s, partner);
  renderWorkspace(s, partner);
  for (const b of $("history").querySelectorAll("button")) {
    const active = b.dataset.id === characters.byRun.get(selected)?.id;
    b.classList.toggle("active", active);
    b.setAttribute("aria-current", String(active));
  }
  if (!s && !showingSample && (!source || $("timeline").children.length !== stageList.length))
    latest = true;
  if (latest) {
    step = s ? previewStage(s) : lastIdx;
    version = "";
  }
  step = Math.min(lastIdx, Math.max(0, step));
  const file = version || (source && fileAt(source, step));
  const primarySrc = file ? pic(source.id, file) : showingSample ? samplePic(viewTarget, step) : null;
  const compareSrc = baseCompareSrc(source, step);
  if (!compareSrc) comparingBase = false;
  const activeSrc = comparingBase && compareSrc ? compareSrc : primarySrc;
  const stageTitle = stageList[step] || "";
  const label = showingSample ? "流程样板" : s?.name || $("name").value.trim() || "新角色";
  const dirty = fingerprint() !== baseline;
  $("viewportWrap").dataset.target = viewTarget;
  $("view").hidden = !activeSrc;
  $("emptyPreview").hidden = Boolean(activeSrc);
  $("emptyPreview").textContent = s ? (s.error || labels[s.status] + "，等待图稿") :
    $("mode").value === "expression" ? "选择原角色定稿后，可在这里预览原图。" :
    "填写角色设定后点击生成，三视图将显示在这里。";
  if (activeSrc && $("pic").getAttribute("src") !== activeSrc) $("pic").src = activeSrc;
  $("pic").alt = `${ref?.name || label} · ${stageTitle}`;
  $("view").setAttribute("aria-label", $("pic").alt);
  $("rulerBtn").hidden = $("dialogRuler").hidden = !activeSrc;
  syncRulers(viewTarget);
  if (!activeSrc) $("rulers").hidden = $("bigRulers").hidden = true;
  $("compareTag").hidden = !(comparingBase && compareSrc);
  $("previewContext").hidden = !s || !activeSrc || comparingBase || !s.busy || (step === s.i && file === s.pending);
  $("previewContext").textContent = step !== s?.i ? "预览 · " + stageTitle :
    file === s?.workflow?.previous ? "预览 · 上一稿" : "预览 · " + file;
  $("followDraft").hidden = !s || latest || (!s.busy && !version && step === s.i);
  $("compareBtn").hidden = !compareSrc || !file;
  $("compareBtn").classList.toggle("active", comparingBase);
  $("compareBtn").setAttribute("aria-pressed", String(comparingBase));
  $("rulerBtn").setAttribute("aria-pressed", String(showRuler));

  const title = `${source?.name || targetNames[viewTarget]}-${stageTitle}`;
  $("download").hidden = !file;
  $("download").onclick = () => saveArtwork($("download"), primarySrc, title);
  $("slices").hidden = !file;
  $("slices").onclick = () => saveArtwork($("slices"), primarySrc, title + "-三视切片", true);

  $("title").textContent = label;
  $("badgeTarget").textContent = targetNames[viewTarget];
  $("badgeTarget").hidden = Boolean(partner);
  const original = profile.builtin && !dirty && !showingSample;
  $("badgeMode").textContent = s ? modes[s.mode] : original ? "内置预设" : ref ? "角色参考" : "";
  $("badgeMode").hidden = !!s || !$("badgeMode").textContent;
  $("badgeStatus").textContent = s ? flowSummary(s) : showingSample ? "通用示例" :
    original ? "参考预览" : dirty ? "已修改 · 待生成" : ref ? "参考预览" : "待生成";
  $("badgeStatus").hidden = s ? !!partner || !$("pairProgress").hidden || s.status !== "done" : original;
  const identity = bodySource();
  $("previewNote").hidden = Boolean(s) || showingSample || (!ref && !identity) || (original && !identity);
  $("previewNote").textContent = identity
    ? `以「${ref?.name || profile.name}」的全身定稿为身份参考，独立绘制头部三视图。`
    : ref ? `正在参考「${ref.name}」的原图。` : "";
  if (dirty || profile.origin) $("previewNote").textContent += "修改将在重新生成后呈现。";
  $("badgeStatus").className =
    "pill status" +
    (s?.status === "needs-review"
      ? " warn"
      : s?.status === "failed"
        ? " err"
        : "");

  $("reuse").hidden = !s;
  const modeling = s?.model_busy || partner?.model_busy;
  $("removeRun").hidden = !s || s.busy || modeling;
  $("moreTools").hidden = $("slices").hidden && $("reuse").hidden && $("removeRun").hidden;
  $("removeRun").textContent = partner ? (s.target === "body" ? "删除全身" : "删除此版头部") : "删除";
  $("removeRun").title = partner ? "仅删除当前图稿，保留其他图稿" : "删除此条记录";
  const canRefine =
    s &&
    !s.busy && !modeling &&
    !s.external &&
    (Boolean(fileAt(s, step)) || s.status === "needs-review" || s.status === "failed");
  $("openRefine").hidden = !canRefine;
  $("artTools").hidden = !s && !activeSrc;
  renderWorkflow(s, partner);

  $("timeline").replaceChildren();
  $("timeline").hidden = !showingSample && (!source || (!s && source.mode !== "full"));
  stageList.forEach((name, i) => {
    if (source && source.mode !== "full" && i !== lastIdx) return;
    const b = node("button", "", i === step ? "active" : "");
    b.type = "button";
    const labelText =
      s?.mode === "direct"
        ? `${targetNames[viewTarget]}成稿`
        : s?.mode === "expression"
          ? "神态变体成稿"
          : name;
    b.append(node("small", `0${i + 1}`), labelText);
    b.disabled = Boolean(source && !fileAt(source, i));
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(i === step));
    b.onclick = () => {
      step = i;
      latest = false;
      version = "";
      comparingBase = false;
      render(true);
    };
    $("timeline").append(b);
  });

  const review = $("review");
  const opened = review.querySelector("details")?.open;
  review.replaceChildren();
  const e = s?.events.find((ev) => ev.file === file);
  const dimNames = cfg.dimensions?.[viewTarget] || [];

  if (!s) {
    if (showingSample) {
      review.textContent = "通用流程样板，仅用于查看各阶段的效果。选择角色预设即可返回编辑。";
    } else {
      const fields = [...$("traits").querySelectorAll("select")].filter(el => !el.parentElement.hidden);
      const traits = fields.map(el => el.value === "auto" ? cfg.traits[el.dataset.key].label + "自动" :
        el.selectedOptions[0].text);
      review.append(node("strong", styleOf(styleId).label), node("span", "　" + traits.join(" · ")));
    }
    return;
  }

  const headRow = node("div", "", "review-head");
  headRow.append(
    node("strong", e ? `${e.score} 分` : labels[s.status]),
    node(
      "span",
      e?.note ||
        (s.busy ? (!file ? "正在准备本阶段的图稿…" : "图稿已保存，等待审图结果。") :
          s.status === "done" ? "已保存图稿。" : ""),
    ),
  );
  review.append(headRow);
  if (s.spec_summary) review.append(node("p", s.spec_summary, "spec-line"));

  if (e?.scores?.length === 5) {
    const dims = node("div", "", "dims");
    for (const f of e.fatal || []) {
      dims.append(node("span", `严重问题：${f}`, "fatal-chip"));
    }
    e.scores.forEach((val, idx) => {
      const cls = val < 68 ? "bad" : val < 85 ? "low" : "";
      dims.append(
        node(
          "span",
          `${dimNames[idx] || "维度" + (idx + 1)} ${val}`,
          `dim-chip ${cls}`.trim(),
        ),
      );
    });
    review.append(dims);
  }

  if (e?.issues?.length) {
    const box = node("div", "", "issues");
    for (const x of e.issues) box.append(node("p", x, "issue-line"));
    review.append(box);
  }
  const facts = [];
  if (e?.same_identity === true) facts.push("身份核对通过 · 与本套全身定稿一致");
  if (e?.blind?.note) {
    facts.push(`盲审：${e.blind.note}${e.blind.age ? `（看起来约 ${e.blind.age} 岁）` : ""}`);
  }
  if (e?.age_audit) {
    const a = e.age_audit;
    const paired = a.paired ? ` · 独立复核 ${a.paired.join(" → ")} 岁` : "";
    const detail = a.reason || a.reading?.evidence || "缺少对照依据";
    facts.push(`跨轮估龄 ${a.raw.join(" → ")} 岁${paired} · ${detail}`);
  }
  if (e?.maturity_reference) {
    const m = e.maturity_reference;
    facts.push(`成年骨相构造参考 · 设定 ${m.target} 岁，同角色前两稿盲估 ${m.ages.join("、")} 岁。保留本稿的独立盲审与原年龄门槛。`);
  }
  if (e?.study_parts?.length) {
    facts.push(`首稿曲面构造图 · ${e.study_parts.join("、")} · 仅画师使用`);
  }
  if (e?.local_veto) {
    const areas = Object.entries(e.local_veto).map(([part,views]) => part + "（" + views.join("、") + "）");
    facts.push(`本稿保留否决 · 已定位可规划修复的部位 ${areas.join("、")}`);
  }
  if (e?.local_edit?.contour_only) {
    facts.push("从原稿实测位置重建曲面，计入图稿返修次数，重新独立审图。");
  }
  if (e?.aperture_check) {
    const ratio = v => Number.isFinite(v) ? (100 * v).toFixed(1) + "%" : "定位证据不足";
    facts.push(`正面眼裂中段高度占头高 · 全身白模 ${ratio(e.aperture_check.opening)} · 头稿 ${ratio(e.aperture_check.measured)}`);
  }
  if (Number.isFinite(e?.blind?.hip_pct)) {
    facts.push(`盲审估计：髋关节中心自头顶向下 ${e.blind.hip_pct}%`);
  }
  if (e?.identity_audit?.mode === "self") {
    const source = e.identity_audit.body ? "本套全身定稿" : "同角色历史定稿";
    facts.push(`已有角色重创 · 仅核对自身身份 · ${source} ${e.identity_audit.reference}`);
  } else if (e?.identity_audit) {
    const audit = e.identity_audit;
    facts.push(audit.reference ? `同角色参照 · ${audit.reference}` : "无已完成的同角色参照");
    const incomplete = audit.excluded.filter(item => item.status !== "done").length;
    facts.push(`差异审查已排除同角色记录 ${audit.excluded.length} 份，其中未完成 ${incomplete} 份`);
  }
  if (e?.similar) {
    facts.push(
      "差异审查：" + e.similar.peers.map((n, k) => `${n} 相似度 ${e.similar.similarity[k]}`).join("、"),
    );
  }
  if (e?.measure) {
    const headInfo = e.measure.head_pct ? ` · 裸颅占比 ${e.measure.head_pct}%` : "";
    facts.push(
      `测量：头顶相差 ${e.measure.align_top_pct}% · 脚底相差 ${e.measure.align_bottom_pct}% · 人物占高 ${e.measure.height_pct}%${headInfo}`,
    );
  }
  if (facts.length) {
    const box = node("div", "", "facts");
    for (const t of facts) box.append(node("span", t, "fact-chip"));
    if (e.grid) {
      const g = node("button", "查看测量网格");
      g.type = "button";
      g.onclick = () => {
        $("big").hidden = false;
        $("big").dataset.grid = "true";
        $("big").src = pic(s.id, e.grid);
        $("dialogCaption").textContent = `${s.name} · 测量网格`;
        $("lightbox").showModal();
      };
      box.append(g);
    }
    review.append(box);
  }

  if (s.busy) {
    review.append(node("p", s.log.at(-1)?.msg || "已加入本地队列", "status-line"));
  }
  if (s.error) review.append(node("p", s.error, "error-line"));
  for (const w of s.warnings) review.append(node("p", w, "warn-line"));

  const details = node("details");
  details.open = Boolean(opened || s.status === "needs-review");
  details.append(
    node(
      "summary",
      s.drawing_limit != null
        ? `图稿返修已用 ${s.drawing_limit-s.drawing_left}/${s.drawing_limit} 次 · 静态验收独立上限 ${s.static_rounds} 轮`
        : `审图与版本记录 · 已用返修 ${s.used} 次（共 ${s.events.length} 版图稿）`,
    ),
  );
  details.append(node("div", s.brief, "brief-box"));
  const logButton = node("button","查看 Agent 记录");
  logButton.type="button";
  logButton.onclick=()=>window.showAgentLog(s.id, s.name);
  details.append(logButton);

  for (const item of s.events) {
    const row = node("div", "", "event-row");
    const act = node("div", "", "event-actions");
    const isAccepted = s.accepted[item.i] === item.file;
    const viewBtn = node(
      "button",
      `${stageList[item.i] || "阶段"} · ${item.file} · ${item.score} 分${isAccepted ? " ✓ 已选用" : ""}`,
      version === item.file ? "active" : "",
    );
    viewBtn.type = "button";
    viewBtn.onclick = () => {
      step = item.i;
      version = item.file;
      latest = false;
      comparingBase = false;
      render(true);
    };
    act.append(viewBtn);

    const prevReady =
      s.mode !== "full" ||
      Array.from({ length: item.i }, (_, k) => String(k)).every((k) => s.accepted[k]);
    if (!isAccepted && !s.busy && !modeling && !s.external && prevReady) {
      const pickBtn = node("button", "采用此稿");
      pickBtn.type = "button";
      pickBtn.onclick = async () => {
        pickBtn.disabled = true;
        try {
          await call("accept", { id: s.id, file: item.file });
          latest = true;
          version = "";
          await refresh();
          schedulePoll();
          toast(`已采用 ${item.file}`);
        } catch (err) {
          toast(err.message);
        } finally {
          pickBtn.disabled = false;
        }
      };
      act.append(pickBtn);
    }

    for (const f of item.fatal || []) {
      act.append(node("span", f, "fatal-chip"));
    }
    if (item.issues?.length) {
      act.append(node("span", `${item.issues.length} 项待修正`, "warn-chip"));
    }
    row.append(act, node("div", item.note));
    if (item.identity_audit) {
      for (const [i, peer] of item.identity_audit.selected.entries()) {
        row.append(node("small", `对照 ${i + 1} · ${peer.name} · ${peer.id} · ${peer.file} · 相似度 ${item.similar?.similarity[i] ?? "待核验"}`));
      }
    }
    const proof = item.local_edit;
    if (proof) {
      const skin = proof.skin_evidence;
      if (skin) {
        row.append(node("small", `形体基准 ${skin.anchor.file} · ${skin.stage}`));
        for (const v of skin.violations || []) {
          row.append(node("small", `对齐前 · ${v.label} · 基准 ${v.expected}，实测 ${v.actual}，允许差 ${Number(v.limit.toFixed(4))}`));
        }
        const arc = proof.skin_reference?.arc;
        if (arc) row.append(node("small", `连续轮廓基准 · 颏颈转折高度 ${arc.throat} px · 鼻颏水平差 ${arc.projection} px · 另行核验原有像素锁`));
        for (const step of skin.steps || []) {
          if (!step.method) continue;
          const offsets = step.depth == null ? "" : ` · 水平 ${step.depth}，纵向 ${step.profile} px · 区外变化 ${step.outside} 像素`;
          const track = step.measured.arc;
          if (track) {
            row.append(node("small", `候选峰行 ${track.peaks.join(" / ")} · 纵向验证 ${track.vertical_samples} 列 · 连续转折 ${track.throat} px · 连续投影差 ${track.projection} px`));
            if (step.shelf != null) row.append(node("small", `颏底斜率补偿位移 ${step.shelf} px`));
          }
          const status = !step.violations.length ? "已满足几何锁" : step.accepted ? "误差下降，继续求解" : "未采纳";
          row.append(node("small", `${step.method}${offsets} · 正侧头高 ${step.measured.profile_height}，鼻颏差 ${step.measured.setback} px · ${status}`));
        }
        if (skin.after) row.append(node("small", `成稿 · 正面颏底截宽 ${skin.after.width} px · 正侧鼻颏差 ${skin.after.setback} px · 唇缝纵坐标 ${skin.after.mouth} px`));
        for (const camera of skin.body || []) {
          row.append(node("small", `${camera.view}肩至足轮廓重合度 ${(100 * camera.overlap).toFixed(1)}%`));
        }
        if (skin.limbs) {
          const limbs = skin.limbs;
          row.append(node("small", `四肢定位 · ${Object.keys(limbs.joints).length} 个可见区域 · 编辑区外变化 ${limbs.outside} 像素`));
          for (const region of limbs.regions) {
            const delta = region.parts.map(p => `${p} ${region.before[p]} → ${region.after[p] ?? "无法定位"}`).join("，");
            row.append(node("small", `${region.label} · ${region.applied ? "已应用" : "已回滚"} · 轮廓偏差（像素）${delta}`));
          }
          if (limbs.missing.length) row.append(node("small", "未能可靠配准 · " + limbs.missing.join("、")));
        }
        if (skin.material) row.append(node("small", `独立调色 · ${skin.material.pixels} 像素 · 区外变化 ${skin.material.outside} 像素`));
      }
      const evidence = proof.error || skin?.stage || (proof.whole ? "沿用上一稿整体协调" :
        `区域内变化 ${proof.changed} 像素，区外 ${proof.outside} 像素`);
      row.append(node("small", `底稿 ${proof.file} · ${proof.zones.join("、") || "整稿"} · ${evidence}`));
      if (proof.geometry_lock) {
        row.append(node("small", "三视角基准 · " + proof.geometry_lock.file + (proof.error ? " · 保护退回" : " · 已复测")));
        if (proof.preserve?.length) row.append(node("small", "保持项 · " + proof.preserve.join("、")));
      }
      if (proof.contour?.mode === "surface_only") {
        row.append(node("small", `独立曲面返修 · 三视角下脸变化 ${proof.contour.lower_changed} 像素`));
      }
      if (proof.contour?.after) {
        const {before, after, peak, side_changes} = proof.contour;
        row.append(node("small",
          `颏底宽 ${before.width} → ${after.width} 像素 · 下唇缝至颏底占头高 ${(100 * after.lower).toFixed(2)}% · 正侧鼻颏水平差 ${before.setback} → ${after.setback} 像素`));
        row.append(node("small", `三视角横移峰值 ${peak.join(" / ")} 像素 · 正侧保护区变化 ${side_changes} 像素`));
      }
      if (proof.restore) row.append(node("small", `退化前参照 · ${proof.restore.file}`));
      for (const [zone, counts] of Object.entries(proof.coverage || {})) {
        row.append(node("small", `${zone}核心区 · ${Object.entries(counts).map(([v,n]) => v+n+" 像素").join(" · ")}`));
      }
    }
    if (item.repair_check?.error) row.append(node("small", item.repair_check.error));
    const trace = item.repair_check?.chin_trace;
    if (trace) {
      row.append(node("small", `颏底距头顶（像素） · 正面 ${trace.front} · 斜侧 ${trace.oblique} · 正侧 ${trace.profile} · 连续追踪修正 ${trace.changed_columns} 列`));
    }
    const lock = item.repair_check?.surface_lock;
    if (lock) row.append(node("small", `${lock.reason} · 三视角下脸冻结，仅处理独立定位的眼睑或耳廓`));
    const step = item.repair_check?.width_solution;
    if (step) {
      const result = step.reason || `采用 ${Math.abs(step.step).toFixed(4)} px`;
      row.append(node("small", `颏底${step.direction > 0 ? "展宽" : "收窄"} · 建议 ${step.preferred.toFixed(4)} px · 有效下限 ${step.minimum.toFixed(4)} px · 可用上限 ${step.maximum.toFixed(4)} px · ${result}`));
    }
    for (const { operation, reason } of item.repair_check?.deferred || []) {
      row.append(node("small", `本轮暂缓 · ${operation.part}${operation.op} · ${reason} · 待复核`));
    }
    const siteLabels = { tip: "上睑外端", meeting: "睑缘交会", fork: "分叉目标", concha: "耳甲上缘", tragus: "耳屏切迹" };
    for (const site of item.repair_check?.sites || []) {
      if (site.runs) row.append(node("small", `沿睑缘采样 · 原方框 ${site.square_supported}/${site.required} · 当前完整覆盖 ${site.pixels} 像素 · 最低权重 ${site.minimum}`));
      row.append(node("small", `生成前 · ${site.view}${siteLabels[site.point]} (${site.xy.join(", ")}) · 核心区覆盖 ${site.pixels} / ${site.pixels} 像素`));
    }
    for (const site of proof?.site_result || []) {
      row.append(node("small", `出图复测 · ${site.view}${siteLabels[site.point]} (${site.xy.join(", ")}) · 有效变化 ${site.changed} / ${site.pixels} 像素`));
    }
    for (const eye of item.repair_check?.orbit_preview || []) {
      row.append(node("small", eye.view+" · 生成前球面预演 · 交点 "+eye.contact+" 像素"+(eye.arch == null ? "" : " · 弧顶 "+eye.arch+" 像素")));
    }
    if (item.repair_check?.switch_basis) {
      const action = item.repair_check.inherited_solver ? " · 沿用修法" : " · 切换局部重建";
      row.append(node("small", (item.repair_check.switch_reason || "连续降分")+action+" · " + item.repair_check.switch_basis.map(x => x.views.join("、")+x.defect).join(" / ")));
    }
    for (const op of proof?.effects?.records || []) {
      for (const point of op.contacts || []) {
        const middle = point.arch_pixels == null ? "" : " · 弧顶 " + point.arch_pixels + " 像素";
        row.append(node("small", point.view+" · 球面交点 ("+point.contact.join(", ")+") · 眼睑操作贡献 "+point.pixels+" 像素"+middle));
      }
      row.append(node("small", `逐项撤除复算 · ${op.part}${op.op} · ${op.pixels} 像素 · ${Object.entries(op.views).map(([v,n]) => v+n).join(" / ")}`));
    }
    for (const m of proof?.contour?.shape_metrics || []) {
      row.append(node("small", `形态复测 · ${m.view}${m.feature} · ${m.before} → ${m.after} ${m.unit} · 以独立审图为准`));
    }
    for (const op of item.repair_check?.checks || []) {
      row.append(node("small", "生成前已核对 · " + op.views.join("、") + " · " + op.part + op.op + " · " + (typeof op.value === "object" ? JSON.stringify(op.value) : op.value) + " " + op.unit));
    }
    for (const [index, read] of (item.eyelid_evidence?.reads || []).entries()) {
      for (const [view, evidence] of Object.entries(read)) {
        row.append(node("small", "眼睑复核 " + (index + 1) + " · " + view + " · " + evidence.landmark + " · " + evidence.evidence));
      }
    }
    if (item.visual_check) {
      const v = item.visual_check;
      const outcome = { stable: "未确认退化", worse: "确认退化", uncertain: "证据不足" };
      row.append(node("small", `视觉取证 · ${outcome[v.decision]} · ${v.view || ""} ${v.evidence}`));
      if (v.reason) row.append(node("small", v.reason));
    }
    if (item.arbitration) {
      const verdict = item.arbitration;
      row.append(node("small", "修法仲裁 · " + verdict.evidence));
      if (verdict.replan) {
        const plan = verdict.replan;
        row.append(node("small", "独立重规划 · " + Object.keys(plan.conflicts).join("、") +
          " · 保留 " + plan.retained.length + " 项 · " +
          (plan.replacements ? "复核后采用 " + plan.replacements.length + " 项" : "未通过")));
      }
      for (const action of verdict.geometry || []) {
        const paths = action.paths.map(p => "轮廓走向 · " + p.phrase);
        row.append(node("small", [action.category, action.part + action.op, action.views.join("、"), ...paths].join(" · ")));
      }
      if (verdict.decision === "resolve") row.append(node("small", "实际返修指令 · " + verdict.fix));
    }
    if (item.regression) {
      row.append(node("small", "跨轮退化检查 · " +
        [...item.regression.losses, ...item.regression.reopened].join("、")));
    }
    for (const q of item.attribution || []) {
      const context = q.references.map(r => r.phrase + "（" + r.neighbor + "作定位参照）").join("、");
      row.append(node("small", [q.views.join("、"), q.owners.join("、") || "待定位", q.quote, context].filter(Boolean).join(" · ")));
    }
    const history = item.region_history || [];
    for (const region of new Set(history.map(r => r.region))) {
      const rows = history.filter(r => r.region === region);
      const vote = item.region_verification?.[region];
      const views = [...new Set(rows.filter(r => r.view_report && r.view_report !== "未涉及").map(r => r.view))];
      for (const view of views.length ? views : [null]) {
        const group = rows.filter(r => !view || r.view === view);
        const changed = group.reduce((sum, r) => sum + r.changed, 0);
        const owned = group.every(r => r.owned_changed != null)
          ? ` · 本部位授权范围有效变化 ${group.reduce((sum, r) => sum + r.owned_changed, 0)} 像素` : "";
        const detail = vote && (!view || vote.view === view) ? ` · 复核${vote.both ? "确认" : "存疑"} · ${vote.view} · ${vote.evidence}` : "";
        row.append(node("small", `${view || "三视图"}${region} · ${group[0].view_report || group[0].report} · 变化 ${changed} 像素${owned}${detail}`));
      }
    }
    for (const [id, q] of Object.entries(item.region_cases || {})) {
      for (const [stage, audit] of [["复核", item.region_audit],["独立复核", item.region_second_audit]]) {
        if (audit?.[id]) row.append(node("small", id+" · "+stage+"框内操作贡献 · "+Object.entries(audit[id].counts).map(([k,v])=>k+" "+v+" 像素").join(" / ")));
      }
      const route = item.region_routes?.find(r => r.id === id);
      const finding = route ? `定位到${route.owner} · ${route.landmark} · ${route.evidence}` : "归属待核实";
      row.append(node("small", `${id} · ${q.view}${q.region} · ${q.claim} · 核心 ${q.core_pixels} 像素未变，邻区变化 ${q.edge_pixels} 像素 · ${finding}`));
    }
    if (item.unresolved) row.append(node("small", item.issues.join(" · ")));
    if (!isAccepted && item.fix) {
      row.append(node("small", `审图修正建议：${item.fix}`));
    }
    details.append(row);
  }
  review.append(details);
}

let nextLoginCheck = 0;
function schedulePoll() {
  clearTimeout(pollTimer);
  const anyBusy = runs.some((s) => s.busy || s.model_busy);
  const delay = document.hidden ? 20000 : anyBusy ? 1000 : 12000;
  pollTimer = setTimeout(async () => {
    if (!document.hidden) {
      if (cfg && !cfg.ready && Date.now() >= nextLoginCheck) {
        nextLoginCheck = Date.now() + 12000;
        try {
          const ready = await call("login_status");
          if (ready !== cfg.ready) applyReadyState(ready);
        } catch {
          // ignore transient check failures
        }
      }
      await refresh();
    }
    schedulePoll();
  }, delay);
}

function refresh() {
  // A submission needs its own fresh listing even if a background poll is in flight.
  refreshQueue = refreshQueue.then(loadRuns);
  return refreshQueue;
}

let historyFilter = "all";
function filterHistory() {
  const query = $("historySearch").value.trim().toLowerCase();
  let visible = 0;
  for (const row of $("history").children) {
    row.hidden = (historyFilter !== "all" && row.dataset.state !== historyFilter) ||
      !row.dataset.name.toLowerCase().includes(query);
    if (!row.hidden) visible++;
  }
  $("historyEmpty").hidden = visible > 0;
  for (const button of $("historyFilter").children) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === historyFilter));
  }
}

$("historySearch").oninput = filterHistory;
$("historyFilter").onclick = event => {
  const value = event.target.dataset.filter;
  if (value) {
    historyFilter = value;
    filterHistory();
  }
};

function renderHistory() {
  const list = $("history");
  const position = list.scrollTop;
  const focus = list.contains(document.activeElement) && document.activeElement.dataset.id;
  list.replaceChildren();
  let focused;
  for (const record of characters.records) {
    const { body, heads } = record;
    const head = heads[0];
    const cover = heads.find(h => h.status === "done") || body || head;
    const file = cover.status === "done" ? "final.png" : fileAt(cover, previewStage(cover));
    const thumbnail = node("span", "", "record-image");
    const img = node("img");
    img.alt = "";
    img.loading = "lazy";
    img.src = file ? pic(cover.id, file) : samplePic(cover.target, 0);
    thumbnail.append(img);
    const button = node("button");
    button.type = "button";
    button.dataset.id = record.id;
    button.dataset.name = cover.name;
    button.dataset.target = cover.target;
    const item = queueItems(body ? [body, ...heads] : heads)[0];
    const run = item?.run || head || body;
    const done = record.archivedModel ? "3D 已保留" : head?.static_job && head.model_busy ? "静态验收中" :
      head?.static_job && ["failed","paused"].includes(head.model_status) ? "静态待复核" :
      head?.static_final && head.model_ready ? "静态已定稿" : head?.model_ready ? "3D 已完成" :
      body && head ? "图稿已定稿" : run.head_pending ? "等待绘制头部" : "已完成";
    const stage = item?.model ? "3D " : body && head ? (run === body ? "全身 · " : "头部 · ") : "";
    const status = item ? stage + flowSummary(run, item.model) : done;
    button.dataset.state = item ? (item.busy ? "active" : "attention") : run.head_pending ? "active" : "done";
    const scope = body && head || body?.head_pending ? "全身 + 头部" : targetNames[cover.target];
    const info = node("span", "", "record-copy");
    info.append(node("b",cover.name), node("small",scope + " · " + formatTime(record.created)),
      node("span",status,"record-status"));
    button.append(thumbnail,info);
    button.onclick = () => select(run.id);
    list.append(button);
    if (focus === record.id) focused = button;
  }
  filterHistory();
  list.scrollTop = position;
  focused?.focus({preventScroll:true});
}

async function loadRuns() {
  if (!cfg) return;
  try {
    const items = await call("list");
    const sig = (list) =>
      JSON.stringify(list.map((s) => [s.id, s.updated, s.busy, s.status, s.body_identity, s.head_id, s.body_id, s.model_busy, s.model_ready, s.static_final, s.static_job, s.model_status, s.model_note, s.workflow, s.model_workflow]));
    const changed = sig(items) !== sig(runs);
    const previous = current();
    runs = items;
    if (selected && !runs.some((s) => s.id === selected)) {
      selected = null;
    }
    if (changed || !$("history").children.length) {
      rebuildParentOptions();
      characters = characterHistory(runs);
      renderHistory();
      renderQueue();
    }
    const head = pairedRun(current());
    if (previous?.head_pending && head && head.id === previous.head_id && latest &&
        $("refinePanel").hidden && !$("lightbox").open) {
      showProfile(head, { history: true });
    } else {
      render(changed);
    }
  } catch (e) {
    toast(e.message);
  }
}

for (const b of document.querySelectorAll(".target-switch button")) {
  b.onclick = () => {
    if (!cfg || selected || draftScope === b.dataset.target) return;
    draftScope = b.dataset.target;
    setTarget(draftScope);
    showingSample = false;
    resetView();
  };
}

$("checkLink").onclick = async () => {
  if (!cfg) return;
  const loginRequested = !cfg.ready;
  $("checkLink").disabled = true;
  $("link").textContent = "正在检测 Codex…";
  try {
    const fresh = await call("config", { refresh: true });
    applyReadyState(fresh.ready);
    if (!fresh.ready && loginRequested) {
      await call("login");
      toast("请在浏览器中完成 ChatGPT 授权，再返回客户端");
    } else {
      toast(fresh.ready ? "Codex 已就绪，可以开始生成" : "登录已失效，请点击右上角重新登录");
    }
  } catch (e) {
    applyReadyState(cfg.ready);
    toast(e.message);
  } finally {
    $("checkLink").disabled = false;
  }
};

$("demo").onclick = async () => {
  const tName = targetNames[activeTarget];
  const stCount = stagesOf(activeTarget).length;
  if (
    !confirm(
      `即将按当前选中的【${tName}（${stCount} 阶段）】批量生成晴芽、绯夏、霜岚三位角色，会消耗多次生图与审图额度。确定开始吗？`,
    )
  ) {
    return;
  }
  $("demo").disabled = true;
  try {
    const { ids } = await call("demo", { target: activeTarget });
    await refresh();
    select(ids[0]);
    toast(`三位角色的${tName}任务已加入队列`);
    schedulePoll();
  } catch (e) {
    toast(e.message);
  } finally {
    $("demo").disabled = !!agentBlocker(cfg.agentSettings, cfg.ready, "full", false);
  }
};

$("sample").onclick = () => {
  if (selected) select(null);
  else {
    showingSample = !showingSample;
    resetView();
    $("previewTop").scrollIntoView({ block: "start" });
  }
};

$("reuse").onclick = () => {
  const s = current();
  if (!s) return;
  draftScope = s.target;
  showProfile(s, { reset: true });
  $("name").focus();
  toast("已复制设定，生成后会新增一条记录");
};

$("rulerBtn").onclick = () => {
  showRuler = !showRuler;
  render(true);
};
$("dialogRuler").onclick = () => {
  showRuler = !showRuler;
  render(true);
};

$("compareBtn").onclick = () => {
  comparingBase = !comparingBase;
  render(true);
};
$("followDraft").onclick = () => resetView();

$("openRefine").onclick = () => {
  const s = current();
  if (!s) return;
  const panel = $("refinePanel");
  panel.hidden = !panel.hidden;
  if (!panel.hidden) {
    const stageList = stagesOf(s.target || "head");
    const currentFile = fileAt(s, step);
    const lastEv = s.events.find(e => e.file === currentFile);
    $("refineLabel").textContent =
      step === 0 && s.mode === "full"
        ? `重塑阶段【01 ${stageList[0]}】（将完全根据设定与修改指令从零重新生成白模，并更新后续阶段）`
        : `精修阶段【0${step + 1} ${stageList[step]}】（将在该角色前序底图上定向修改，并更新后续阶段）`;
    $("refineInput").value = lastEv?.fix || "";
    $("refineInput").focus();
  }
};

$("cancelRefine").onclick = () => {
  $("refinePanel").hidden = true;
};

$("submitRefine").onclick = async () => {
  const s = current();
  if (!s) return;
  const fix = $("refineInput").value.trim();
  if (!fix) {
    toast("请先填写需要调整的视觉修改意见");
    $("refineInput").focus();
    return;
  }
  $("submitRefine").disabled = true;
  try {
    await call("refine", { id: s.id, stage: step, fix });
    $("refinePanel").hidden = true;
    latest = true;
    version = "";
    await refresh();
    schedulePoll();
    toast("已启动定向精修");
  } catch (e) {
    toast(e.message);
  } finally {
    $("submitRefine").disabled = false;
  }
};

$("removeRun").onclick = async () => {
  const s = current();
  if (!s) return;
  const partner = pairedRun(s);
  const message = partner && s.target === "body"
    ? `确定删除「${s.name}」的全身和所有阶段图稿吗？各版头部将保留全身参考和已有模型，可查看和导出，但无法重新建模。`
    : s.target === "head" && (partner || s.model_ready)
      ? `确定删除「${s.name}」的此版头部吗？该版图稿、3D 模型和动作缓存将一并删除。其他图稿将保留。`
      : `确定删除「${s.name}」的此次生成记录吗？磁盘图稿将一并移除。`;
  if (!confirm(message)) return;
  try {
    await call("delete", { id: s.id });
    await refresh();
    if (partner) select(partner.id);
    else showProfile(lastProfile);
    toast(partner ? "当前图稿已删除" : "记录已删除");
  } catch (e) {
    toast(e.message);
  }
};

$("pauseTask").onclick = $("control").onclick = async (event) => {
  const s = current();
  const button = event.currentTarget;
  if (!s || Boolean(s.busy) !== (button === $("pauseTask"))) return;
  button.disabled = true;
  try {
    await call(s.busy ? "pause" : "resume", { id: s.id });
    latest = true;
    await refresh();
    schedulePoll();
  } catch (e) {
    toast(e.message);
  } finally {
    button.disabled = false;
  }
};

$("styles").onchange = () => { selectStyle($("styles").value); previewPrompt(); };
$("heads").onchange = previewPrompt;
$("mode").onchange = modeChange;
$("gender").onchange = () => renderTraits();
$("form").oninput = (event) => {
  if (event.target.id === "brief") previewPrompt();
  if (autoStyle && event.target.matches("#spName, #spRender, #spFace, #spBody, #spChecks")) {
    autoStyle = false;
    renderStyles();
  }
  if (!event.target.matches("select, #spName")) edit();
};
$("form").onchange = (event) => {
  if (event.target.matches("select:not(#myPresets)")) edit();
};
$("traitsAuto").onclick = () => {
  for (const sel of $("traits").querySelectorAll("select")) {
    if (!sel.parentElement.hidden) sel.value = "auto";
  }
  edit();
};
for (const id of ["spRender", "spFace", "spBody", "spChecks"]) $(id).oninput = syncStyleEdited;
$("spReset").onclick = () => { selectStyle(styleId); edit(); };

$("spSave").onclick = async () => {
  const st = styleOf(styleId);
  const typed = $("spName").value.trim();
  const label = typed || (st.custom ? st.label : "");
  if (!label) {
    toast("请先填写新风格名称");
    $("spName").focus();
    return;
  }
  const cur = styleEdits() || {
    render: st.render,
    face: st.face,
    body: st.body,
    checks: st.checks || [],
  };
  $("spSave").disabled = true;
  try {
    const res = await call("save_style", {
      id: st.custom && !typed ? styleId : "",
      base: st.custom ? "" : styleId,
      label,
      summary: st.summary || "",
      family: st.family,
      ...cur,
    });
    cfg.styles = res.styles;
    selectStyle(res.id);
    edit();
    toast(`已保存风格「${label}」`);
  } catch (err) {
    toast(err.message);
  } finally {
    $("spSave").disabled = false;
  }
};

$("spDelete").onclick = async () => {
  const st = styleOf(styleId);
  if (!st.custom || !confirm(`确定删除自定义风格「${st.label}」吗？已生成的角色不受影响。`)) return;
  try {
    const res = await call("delete_style", { id: styleId });
    cfg.styles = res.styles;
    selectStyle(cfg.defaultStyle);
    edit();
    toast("已删除自定义风格");
  } catch (err) {
    toast(err.message);
  }
};

$("view").onclick = () => {
  delete $("big").dataset.grid;
  updateLightbox();
  $("lightbox").showModal();
};
$("close").onclick = () => $("lightbox").close();
$("lightbox").onclick = (ev) => {
  if (ev.target === $("lightbox")) $("lightbox").close();
};
document.addEventListener("keydown", (ev) => {
  if (!$("lightbox").open) return;
  if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
    if ($("timeline").hidden || $("big").dataset.grid) return;
    const next = step + (ev.key === "ArrowLeft" ? -1 : 1);
    const button = $("timeline").children[next];
    if (button && !button.disabled) {
      button.click();
      updateLightbox();
    }
  }
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && cfg) {
    refresh();
    schedulePoll();
  }
});
document.addEventListener("model-selected", loadRuns);
document.addEventListener("model-started", async () => {
  await refresh();
  schedulePoll();
});

$("form").onsubmit = async (event) => {
  event.preventDefault();
  const paired = draftScope === "pair" && $("mode").value !== "expression";
  if (selected || submitting || !cfg || submissionBlocker(paired)) return;
  submitting = true;
  modeChange();
  try {
    const payload = formData();
    payload.paired = paired;
    if (paired) payload.target = "body";
    payload.body_source = paired ? "" : bodySource();
    payload.name = payload.name.trim();
    payload.brief = payload.brief.trim();
    payload.age = payload.age ? Number(payload.age) : null;
    payload.retries = Number(payload.retries);
    payload.static_rounds = Number(payload.static_rounds);
    payload.threshold = Number(payload.threshold);
    const { id } = await call("start", payload);
    if (paired) {
      try { localStorage.setItem("galatea.drawingRetries", String(payload.retries)); } catch {}
    }
    try { localStorage.setItem("galatea.staticRounds", String(payload.static_rounds)); } catch {}
    await refresh();
    select(id);
    schedulePoll();
    toast(paired ? "已开始成套生成，配对完成后自动静态精修与验收" : "已加入生成队列");
    $("previewTop").scrollIntoView({ block: "start" });
  } catch (e) {
    toast(e.message);
  } finally {
    submitting = false;
    modeChange();
  }
};

(async () => {
  cfg = await call("config");
  $("heads").add(new Option("按描述识别", "auto"));
  for (const h of cfg.headCounts) $("heads").add(new Option(`${h} 头身`, h));
  $("heads").value = "9";
  $("age").min = cfg.ageRange[0];
  $("age").max = cfg.ageRange[1];
  setupWorkflow();
  setupAgents();
  selectStyle(cfg.defaultStyle);
  renderTraits();
  applyReadyState(cfg.ready);

  initPresets();
  await refresh();
  const running = runs.find(s => s.busy || s.model_busy);
  showProfile(cfg.presets[0]);
  if (running) select(running.id);
  schedulePoll();
})().catch((e) => toast(e.message));

// Fetch only on demand. Prompt text and model output always render as plain text.
$("openKnowledge").onclick = () => window.showAgentLog(null, "工坊知识库");
window.showAgentLog = async (id, name, modelOnly = false, initialSearch = "") => {
  const dialog = $("prompts"), list = $("promptsList"), content = $("promptsContent");
  const search = $("promptsSearch"), subjects = $("subjectFilter");
  const tabs = {calls: $("showCalls"), lessons: $("showLessons"), atlas: $("showAtlas")};
  tabs.calls.hidden = !id;
  subjects.hidden = true;
  $("promptsTitle").textContent = id ? name + (modelOnly ? " · 3D Agent 记录" : " · Agent 记录") : name;
  $("promptsClose").onclick = () => dialog.close();
  search.value = initialSearch;
  search.disabled = true;
  for (const tab of Object.values(tabs)) tab.disabled = true;
  list.replaceChildren();
  content.replaceChildren(node("p", "正在读取本地记录…"));
  dialog.showModal();
  const token = Symbol();
  dialog.loadToken = token;
  try {
    const {rows = [], atlas, lessons} = await (id ? call("prompt_history", {id}) : call("knowledge"));
    if (!dialog.open || dialog.loadToken !== token) return;
    const byVersion = new Map([...atlas, ...lessons].map(r => [r.key + "@" + r.version, r]));
    subjects.replaceChildren(new Option("全部学科 · " + lessons.length, ""));
    for (const subject of new Set(lessons.map(r => r.subject))) subjects.add(new Option(subject, subject));
    const studies = new Map(atlas.flatMap(a=>a.studies.map(s=>[s.sha256,s])));
    function showStudies(items, initial) {
      const group=node("section");
      group.className="study-shelf";
      const bar=node("div"), cards=node("div");
      group.append(bar,cards);
      const kinds=[...new Set(items.map(item=>item.kind))];
      for (const kind of kinds) {
        const matches=items.filter(r=>r.kind===kind);
        const tab=node("button",kind+" "+matches.length);
        tab.type="button";
        tab.onclick=()=>{
          for (const b of bar.children) b.setAttribute("aria-pressed",String(b===tab));
          cards.replaceChildren();
          for(const item of matches) {
            const card=node("article"),img=node("img"),zoom=node("button");
            img.loading="lazy";
            img.alt=item.name;
            img.src=pic("study",item.file);
            zoom.type="button";
            zoom.title="点击展开或收起图例";
            zoom.setAttribute("aria-expanded","false");
            zoom.onclick=()=>zoom.setAttribute("aria-expanded",String(card.classList.toggle("large")));
            zoom.append(img);
            const info=node("div"),source=node("details");
            source.append(node("summary","出处与授权"),node("small",[item.credit,item.url].filter(Boolean).join("\n")));
            info.append(node("strong",item.name),node("p",item.caption),source);
            card.append(zoom,info);
            cards.append(card);
          }
        };
        bar.append(tab);
      }
      const chosen=kinds.indexOf(initial);
      bar.children[Math.max(0,chosen)]?.click();
      return group;
    }
    const calls = rows.filter(r => !modelOnly || r.stage.startsWith("3D"));
    const batches=[...new Set(calls.filter(r=>r.stage.startsWith("3D")).map(r=>r.batch))];
    const entries = {calls, atlas, lessons};
    const queries = {calls: initialSearch, atlas: "", lessons: ""};
    let mode = id ? "calls" : "lessons";
    let activeCall = null;
    function selectView(next, focus) {
      queries[mode] = search.value;
      mode = next;
      for (const [key, tab] of Object.entries(tabs)) tab.setAttribute("aria-pressed", String(key === mode));
      subjects.hidden = mode !== "lessons";
      if (focus) {
        subjects.value = "";
        queries[mode] = "";
      }
      search.value = queries[mode];
      search.placeholder = mode === "calls" ? "搜索节点、提示词或回复" : "搜索节点、标题、正文或来源";
      draw(focus || (mode === "calls" && activeCall));
    }
    function draw(focus) {
      const key = search.value.trim().toLowerCase();
      const visible = entries[mode].filter(r =>
        (mode !== "lessons" || !subjects.value || r.subject === subjects.value) &&
        (!key || JSON.stringify(r).toLowerCase().includes(key)));
      list.replaceChildren();
      content.replaceChildren();
      if (!visible.length) {
        content.append(node("p",key ? "没有匹配的条目" : "该版本没有保存调用记录。新生成与重新建模会自动记录。"));
      }
      for (const row of visible) {
        const tab = node("button");
        tab.type = "button";
        tab.append(node("strong", row.name || row.node));
        if (mode === "lessons") tab.append(node("small",row.subject));
        if (mode === "calls") {
          const stamp = row.time ? new Date(row.time * 1000).toLocaleString("zh-CN") : row.status;
          const batch=batches.indexOf(row.batch);
          const label=batch>=0 && batches.length>1 ? (batch===0 ? "最新" : "前 "+batch+" 次")+" · " : "";
          tab.append(node("small",label+row.stage), node("small",stamp));
        }
        list.append(tab);
        tab.onclick = () => {
          for (const b of list.children) b.setAttribute("aria-pressed", String(b === tab));
          content.replaceChildren(node("h3",row.name || row.node));
          content.scrollTop = 0;
          function block(title, text) {
            content.append(node("h4",title),node("pre",text));
          }
          if (mode === "lessons") {
            content.append(node("small",row.subject + " · " + row.key + "@" + row.version));
            block(row.nodes.length ? "节点摘要" : "扩展阅读", row.summary);
            if (row.nodes.length) content.append(node("small","适用节点　" + row.nodes.join("、"),"lesson-nodes"));
            for (const paragraph of row.detail.split(/\n\n+/)) content.append(node("p",paragraph,"lesson-text"));
            content.append(node("h4","资料来源"));
            for (const source of row.sources) {
              content.append(node("p",source.title,"lesson-source"),node("small",source.url,"lesson-url"));
            }
            return;
          }
          if (mode === "atlas") {
            const match=row.studies.find(s=>key && JSON.stringify(s).toLowerCase().includes(key));
            content.append(showStudies(row.studies,match?.kind));
            block("结构",row.note);
            block("造型观察",row.ideal);
            block("检查方法",row.audit);
            block("修形建议",row.repair);
            block("资料来源 · "+row.version,row.sources.join("\n"));
            const gallery = node("details");
            gallery.append(node("summary","工坊白模范例 · 造型师仅使用匹配画风的范例"));
            for (const preset of cfg?.presets || []) {
              gallery.append(node("h4",preset.name+" · "+(cfg.styles[preset.style]?.label || preset.style)));
              for (const target of ["head","body"]) {
                const img = node("img");
                img.alt = preset.name + (target === "head" ? "头部骨相" : "全身白模");
                img.loading = "lazy";
                img.src = pic("preset/" + preset.id + "/" + target,0);
                gallery.append(img);
              }
            }
            content.append(gallery);
            return;
          }
          content.append(node("small",[row.stage,row.status,row.config?.providerName || (row.config && "Codex"),row.config?.model,row.config?.effort].filter(Boolean).join(" · ")));
          activeCall = row;
          if (row.error) block("调用中断",row.error);
          if (row.response) {
            let reply = row.response;
            try { reply = JSON.stringify(JSON.parse(reply),null,2); } catch {}
            block("返回内容",reply);
          }
          const prompt = node("details");
          prompt.open = !row.response && !row.error;
          prompt.append(node("summary","提示词原文"),node("pre",row.prompt));
          content.append(prompt);
          if(row.knowledge?.length) {
            content.append(node("h4","使用的知识条目"));
            for (const ref of row.knowledge) {
              const entry = byVersion.get(ref);
              if (!entry) {
                content.append(node("p",ref + " · 历史版本，详见提示词原文"));
                continue;
              }
              const link = node("button",entry.name + " · " + ref,"lesson-link");
              link.type = "button";
              link.onclick = () => selectView(entry.subject ? "lessons" : "atlas", entry);
              content.append(link);
            }
          }
          if(row.batch) block("图稿或建模批次",row.batch);
          if(row.attachments?.length) {
            const used=row.attachments.map(a=>studies.get(a.sha256)).filter(Boolean);
            if(used.length) content.append(node("h4","本次使用的图例"),showStudies(used));
            const links = node("details");
            links.append(node("summary","附件顺序与 SHA-256 · "+row.attachments.length+" 张"));
            row.attachments.forEach((a,i)=>links.append(node("pre","图 "+(i+1)+"　"+a.name+"\n"+a.sha256)));
            content.append(links);
          }
        };
      }
      const selected = list.children[visible.indexOf(focus)] || list.firstElementChild;
      selected?.click();
      list.scrollTop = 0;
      if (focus && selected) selected.scrollIntoView({block:"nearest"});
    }
    for (const [key, tab] of Object.entries(tabs)) {
      tab.disabled = false;
      tab.onclick = () => selectView(key);
    }
    search.disabled = false;
    subjects.onchange = search.oninput = () => draw();
    selectView(mode);
  } catch (error) {
    if(dialog.loadToken===token) content.textContent = String(error);
  }
};
