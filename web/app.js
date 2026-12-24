const $ = (id) => document.getElementById(id);

let cfg,
  runs = [],
  selected = null,
  activeTarget = "body",
  step = 2,
  version = "",
  latest = true,
  loading = false,
  showRuler = false,
  comparingBase = false,
  pollTimer = null;

const labels = {
  queued: "排队等待",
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
    [16.8, "下巴 · 黄金头肩线"],
    [25.5, "高挺丰胸线"],
    [34.0, "66% 极细高蜂腰"],
    [42.0, "高翘臀峰 · 60%长腿起点"],
    [68.5, "纤细膝关节线"],
    [95.5, "脚底基线"],
  ],
  head: [
    [8, "颅顶基准"],
    [38, "眉弓线"],
    [52, "二次元眼心线"],
    [64, "秀挺小鼻尖"],
    [73, "樱唇线"],
    [86, "精致窄V颏底"],
  ],
};

const ANCHOR_SNIPPETS = {
  body: [
    [
      "+ H2甜美9头身丰胸翘臀",
      "9头身纤细修长比例配 H2 甜美头肩比（肩宽约 1.68 倍头宽），饱满高挺丰胸、极细蜂腰、圆润高翘蜜桃臀与 59% 超长纤细仙女腿，清甜鹅蛋小V脸大圆杏眼。",
    ],
    [
      "+ 明艳S曲线川字马甲线",
      "9头身超模沙漏曲线（WHR≈0.51），丰满挺拔胸型、极细蜂腰带柔美 11 字川字马甲浅沟、高翘饱满蜜桃臀与 60% 流线紧致大长腿（大腿不外翻鼓包），上扬猫系杏眼。",
    ],
    [
      "+ H1冷艳御姐61%仙女长腿",
      "9头身极致高挑比例配 H1 御姐头肩比（肩宽约 1.80 倍头宽），傲人高挺胸线、极细收腰、雕塑感高翘蜜桃臀与 61% 极致修长笔直仙女腿，窄V小脸配冷艳细丹凤眼。",
    ],
    [
      "+ 清隽九头身宽肩少年成男",
      "23 岁清隽二次元青年男性，9头身宽肩窄腰大长腿比例，俊朗窄V少年骨相与狭长瑞凤眼，干净几何平面胸肌下缘与清爽浅层腹肌。",
    ],
  ],
  head: [
    [
      "+ 清甜鹅蛋小V脸大圆杏眼",
      "东亚二次元短巧鹅蛋小 V 脸，浅眼窝零法令纹，极简小翘鼻，宽眼距清透大圆杏眼。",
    ],
    [
      "+ 明艳心形小V脸猫系杏眼",
      "精致立体心形小 V 脸，颊面通透零法令纹，外眼角上扬 10 度猫系杏眼，明媚自信浅笑。",
    ],
    [
      "+ 冷艳瓜子窄V脸细丹凤眼",
      "清冷瓜子窄 V 小脸配耳下流畅成女折线，秀挺窄瑶鼻，狭长半压睑冷艳丹凤眼。",
    ],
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

async function api(path, data) {
  const resp = await fetch(
    "/api/" + path,
    data !== undefined
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "x-galatea": "studio" },
          body: JSON.stringify(data),
        }
      : {},
  );
  const json = await resp.json();
  if (!resp.ok) {
    throw Error(
      typeof json.detail === "string"
        ? json.detail
        : "请检查角色设定和审图参数",
    );
  }
  return json;
}

const stagesOf = (target) => cfg?.pipelines?.[target] || cfg?.stages || [];
const current = () => runs.find((s) => s.id === selected);

function applyReadyState(ready) {
  cfg.ready = ready;
  $("demo").disabled = !ready;
  $("go").disabled = !ready;
  $("link").textContent = ready ? "Codex 已登录 · ACP 就绪" : "Codex 未登录（点击重检）";
  $("checkLink").classList.toggle("on", ready);
  modeChange();
}

function renderAnchors() {
  const box = $("anchors");
  box.replaceChildren();
  for (const [label, snippet] of ANCHOR_SNIPPETS[activeTarget] || []) {
    const b = node("button", label);
    b.type = "button";
    b.onclick = () => {
      const cur = $("brief").value.trim();
      $("brief").value = cur ? cur + " " + snippet : snippet;
      updateCount();
      $("brief").focus();
    };
    box.append(b);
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
  if (!$("parent").options.length) {
    $("parent").add(new Option("需先生成至少一位同类型角色定稿", ""));
  } else if ([...$("parent").options].some((o) => o.value === prior && prior)) {
    $("parent").value = prior;
  }
}

function setTarget(target, switchPreview = true) {
  activeTarget = target === "head" ? "head" : "body";
  $("target").value = activeTarget;
  for (const b of document.querySelectorAll(".target-switch button")) {
    b.classList.toggle("active", b.dataset.target === activeTarget);
  }
  renderAnchors();
  rebuildParentOptions();
  modeChange();
  if (switchPreview) {
    const cur = current();
    if (!cur || (cur.target || "head") !== activeTarget) {
      const match = runs.find(
        (s) =>
          (s.target || "head") === activeTarget &&
          s.brief === $("brief").value &&
          s.status === "done",
      );
      selected = match ? match.id : null;
      step = stagesOf(activeTarget).length - 1;
      version = "";
      latest = true;
    }
    render(true);
  }
}

function select(id) {
  selected = id;
  latest = true;
  version = "";
  comparingBase = false;
  $("refinePanel").hidden = true;
  const s = runs.find((r) => r.id === id);
  if (s) {
    setTarget(s.target || "head", false);
  } else {
    step = stagesOf(activeTarget).length - 1;
  }
  render(true);
}

function preset(p) {
  if (p.target) setTarget(p.target, false);
  $("name").value = p.name || "";
  $("brief").value = p.brief || "";
  $("mode").value = p.mode || "full";
  modeChange();
  rebuildParentOptions();
  $("parent").value = p.parent || "";
  $("threshold").value = Math.min(98, Math.max(75, Number(p.threshold) || 90));
  $("retries").value = Math.min(5, Math.max(0, Number(p.retries ?? 2)));
  updateCount();
}

function updateCount() {
  $("count").textContent = `${$("brief").value.length} / 2200`;
  if (!cfg) return;
  [...$("presets").children].forEach((b, i) =>
    b.classList.toggle("active", cfg.presets[i].brief === $("brief").value),
  );
}

function modeChange() {
  if (!cfg) return;
  const mode = $("mode").value;
  $("source").hidden = mode !== "expression";
  if (mode === "expression") {
    $("brief").placeholder =
      "只描述要调整的新神态、视线与嘴角变化，例如：轻抬一侧眉梢，闭口浅笑，目光微向左看…";
  } else if (activeTarget === "body") {
    $("brief").placeholder =
      "描述头身比（如 6.6~7.8 头身）、头型眼型骨相、肤色瞳色，以及肌肉体态强弱量级…";
  } else {
    $("brief").placeholder =
      "描述颅顶比例、脸型宽长比、眼裂形状、鼻唇结构、肤色瞳色与眉睫神态…";
  }
  if (!cfg.ready) {
    $("hint").textContent = "请先在终端运行 codex login 登录 ChatGPT，完成后点击右上角重检。";
  } else if (mode === "full") {
    $("hint").textContent =
      activeTarget === "body"
        ? "首阶段零底图自由塑形防雷同，依次完成：全身2.5D白模 → 全身肌肤 → 肌肉体态刻画。"
        : "首阶段零底图独立塑造头型与眼型，依次完成：骨相 → 肌肤 → 虹膜 → 眉睫。";
  } else {
    $("hint").textContent = "生成后独立会话审图，未达标按返修预算自动原位修正。";
  }
}

function pic(id, name) {
  return "/image/" + id + "/" + encodeURIComponent(name);
}
function samplePic(target, idx) {
  return `/image/sample/${target}/${idx}`;
}

function fileAt(s, i) {
  return (
    s.accepted[i] ||
    (s.i === i ? s.pending : null) ||
    s.events.filter((e) => e.i === i).at(-1)?.file
  );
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

function render(force = false) {
  if (!cfg) return;
  const s = current();
  const viewTarget = s ? s.target || "head" : activeTarget;
  const stageList = stagesOf(viewTarget);
  const lastIdx = stageList.length - 1;

  for (const b of $("history").querySelectorAll("button")) {
    b.classList.toggle("active", b.dataset.id === selected);
  }

  const key = [
    selected,
    activeTarget,
    step,
    version,
    s?.updated,
    s?.busy,
    latest,
    showRuler,
    comparingBase,
  ].join("/");
  if (!force && render.key === key) return;
  render.key = key;

  if (latest) {
    step = s ? (s.pending ? s.i : (s.events.at(-1)?.i ?? s.i)) : lastIdx;
    version = "";
  }
  step = Math.min(lastIdx, Math.max(0, step));

  $("viewportWrap").dataset.target = viewTarget;
  syncRulers(viewTarget);

  const file = version || (s && fileAt(s, step));
  const primarySrc = file ? pic(s.id, file) : samplePic(viewTarget, step);
  const compareSrc = baseCompareSrc(s, step);
  if (!compareSrc) comparingBase = false;

  const activeSrc = comparingBase && compareSrc ? compareSrc : primarySrc;
  if ($("pic").getAttribute("src") !== activeSrc) $("pic").src = activeSrc;
  const stageTitle = stageList[step] || "";
  $("pic").alt = `${file ? s.name : "阶段样板"} · ${stageTitle}`;
  $("compareTag").hidden = !(comparingBase && compareSrc);
  $("compareBtn").hidden = !compareSrc || !file;
  $("compareBtn").classList.toggle("active", comparingBase);

  $("download").href = primarySrc;
  $("download").download = `${file ? s.name : targetNames[viewTarget]}-${stageTitle}.png`;

  const canSlice = Boolean(s && file);
  $("slices").hidden = !canSlice;
  if (canSlice) {
    $("slices").href = `/api/runs/${s.id}/slices?file=${encodeURIComponent(file)}`;
  }

  $("title").textContent = s ? s.name : `${targetNames[viewTarget]} · 阶段样板`;
  $("badgeTarget").textContent = targetNames[viewTarget];
  $("badgeMode").textContent = s ? modes[s.mode] : `${stageList.length} 阶段流程`;
  $("badgeStatus").textContent = s ? labels[s.status] : "样板预览";
  $("badgeStatus").className =
    "pill status" +
    (s?.status === "needs-review"
      ? " warn"
      : s?.status === "failed"
        ? " err"
        : "");

  $("reuse").hidden = !s;
  $("removeRun").hidden = !s || s.busy;
  $("control").hidden = !s || s.status === "done" || s.external;
  $("control").textContent = s?.busy
    ? "暂停"
    : s?.status === "needs-review"
      ? "按建议再修一轮"
      : "继续运行";

  const canRefine =
    s &&
    !s.busy &&
    !s.external &&
    (Boolean(fileAt(s, step)) || s.status === "needs-review" || s.status === "failed");
  $("openRefine").hidden = !canRefine;

  $("timeline").replaceChildren();
  stageList.forEach((name, i) => {
    if (s && s.mode !== "full" && i !== lastIdx) return;
    const b = node("button", "", i === step ? "active" : "");
    b.type = "button";
    const labelText =
      s?.mode === "direct"
        ? `${targetNames[viewTarget]}成稿`
        : s?.mode === "expression"
          ? "神态变体成稿"
          : name;
    b.append(node("small", `0${i + 1}`), labelText);
    b.disabled = Boolean(s && !fileAt(s, i));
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
    review.textContent =
      viewTarget === "body"
        ? "切换上方三阶段可预览：01 全身2.5D白模 → 02 全身肌肤与五官 → 03 肌肉体态刻画。新建生成时第 1 阶段将脱离样板底图独立塑形，避免角色头型、眼型与头身比雷同。"
        : "切换上方四阶段可预览头部样板。新建生成时第 1 阶段将根据描述独立塑造颅顶比例与专属眼型。";
    return;
  }

  const headRow = node("div", "", "review-head");
  headRow.append(
    node("strong", e ? `${e.score} 分` : labels[s.status]),
    node(
      "span",
      e?.note ||
        (!file ? "正在排队准备生成当前阶段…" : "图像已落盘，正在执行独立会话审图…"),
    ),
  );
  review.append(headRow);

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
      `审图与版本记录 · 已用返修 ${s.used} 次（共 ${s.events.length} 版图稿）`,
    ),
  );
  details.append(node("div", s.brief, "brief-box"));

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
    if (!isAccepted && !s.busy && !s.external && prevReady) {
      const pickBtn = node("button", "采用此稿");
      pickBtn.type = "button";
      pickBtn.onclick = async () => {
        pickBtn.disabled = true;
        try {
          await api(`runs/${s.id}/accept`, { file: item.file });
          latest = true;
          version = "";
          await refresh();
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
    row.append(act, node("div", item.note));
    if (!isAccepted && item.fix) {
      row.append(node("small", `审图修正建议：${item.fix}`));
    }
    details.append(row);
  }
  review.append(details);
}

function schedulePoll() {
  clearTimeout(pollTimer);
  const anyBusy = runs.some((s) => s.busy);
  const delay = document.hidden ? 20000 : anyBusy ? 2500 : 12000;
  pollTimer = setTimeout(async () => {
    if (!document.hidden) {
      if (cfg && !cfg.ready) {
        try {
          const fresh = await api("config?refresh=true");
          if (fresh.ready !== cfg.ready) applyReadyState(fresh.ready);
        } catch {
          // ignore transient check failures
        }
      }
      await refresh();
    }
    schedulePoll();
  }, delay);
}

async function refresh() {
  if (loading || !cfg) return;
  loading = true;
  try {
    const items = await api("runs");
    const sig = (list) =>
      JSON.stringify(list.map((s) => [s.id, s.updated, s.busy, s.status]));
    const changed = sig(items) !== sig(runs);
    runs = items;
    if (selected && !runs.some((s) => s.id === selected)) {
      selected = null;
    }
    if (changed || !$("history").children.length) {
      rebuildParentOptions();
      $("history").replaceChildren();
      for (const s of runs) {
        const t = s.target || "head";
        const b = node("button");
        b.type = "button";
        b.dataset.id = s.id;
        const file = s.pending || s.events.at(-1)?.file;
        const img = node("img");
        img.alt = s.name;
        img.loading = "lazy";
        img.src =
          s.status === "done"
            ? pic(s.id, "final.png")
            : file
              ? pic(s.id, file)
              : samplePic(t, 0);
        b.append(
          img,
          node("b", `${s.name} · ${labels[s.status]}`),
          node("small", `${targetNames[t]} · ${formatTime(s.created)}`),
        );
        b.onclick = () => select(s.id);
        $("history").append(b);
      }
      if (!runs.length) {
        $("history").append(node("small", "生成的全身与头部作品会保存在这里"));
      }
    }
    render();
  } catch {
    toast("连接本机工作台失败，请确认服务正在运行");
  } finally {
    loading = false;
  }
}

for (const b of document.querySelectorAll(".target-switch button")) {
  b.onclick = () => setTarget(b.dataset.target, true);
}

$("checkLink").onclick = async () => {
  $("link").textContent = "正在检测 Codex…";
  try {
    const fresh = await api("config?refresh=true");
    applyReadyState(fresh.ready);
    toast(fresh.ready ? "Codex 已就绪，可以开始生成" : "仍未检测到 ChatGPT 登录，请运行 codex login");
  } catch (e) {
    toast(e.message);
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
    const { ids } = await api("demo", { target: activeTarget });
    await refresh();
    select(ids[0]);
    toast(`三位角色的${tName}任务已加入队列`);
    schedulePoll();
  } catch (e) {
    toast(e.message);
  } finally {
    $("demo").disabled = !cfg.ready;
  }
};

$("sample").onclick = () => select(null);

$("reuse").onclick = () => {
  const s = current();
  if (!s) return;
  preset(s);
  $("name").focus();
  toast("已载入该角色的设定参数");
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

$("openRefine").onclick = () => {
  const s = current();
  if (!s) return;
  const panel = $("refinePanel");
  panel.hidden = !panel.hidden;
  if (!panel.hidden) {
    const stageList = stagesOf(s.target || "head");
    const lastEv = s.events.filter((e) => e.i === step).at(-1);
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
    await api(`runs/${s.id}/refine`, { stage: step, fix });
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
  if (!s || !confirm(`确定删除「${s.name}」的此次生成记录吗？磁盘图稿将一并移除。`)) {
    return;
  }
  try {
    await api(`runs/${s.id}/delete`, {});
    selected = null;
    await refresh();
    toast("记录已删除");
  } catch (e) {
    toast(e.message);
  }
};

$("control").onclick = async () => {
  const s = current();
  if (!s) return;
  $("control").disabled = true;
  try {
    await api(`runs/${s.id}/${s.busy ? "pause" : "resume"}`, {});
    latest = true;
    await refresh();
    schedulePoll();
  } catch (e) {
    toast(e.message);
  } finally {
    $("control").disabled = false;
  }
};

$("brief").oninput = updateCount;
$("mode").onchange = modeChange;

$("view").onclick = () => {
  $("big").src = $("pic").src;
  $("dialogCaption").textContent = $("pic").alt;
  $("lightbox").showModal();
};
$("close").onclick = () => $("lightbox").close();
$("lightbox").onclick = (ev) => {
  if (ev.target === $("lightbox")) $("lightbox").close();
};
document.addEventListener("keydown", (ev) => {
  if (!$("lightbox").open) return;
  if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
    const s = current();
    const viewTarget = s ? s.target || "head" : activeTarget;
    const maxIdx = stagesOf(viewTarget).length - 1;
    const next = ev.key === "ArrowLeft" ? step - 1 : step + 1;
    if (next >= 0 && next <= maxIdx && (!s || fileAt(s, next))) {
      step = next;
      latest = false;
      version = "";
      render(true);
      $("big").src = $("pic").src;
      $("dialogCaption").textContent = $("pic").alt;
    }
  }
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && cfg) {
    refresh();
    schedulePoll();
  }
});

$("form").onsubmit = async (event) => {
  event.preventDefault();
  $("go").disabled = true;
  try {
    const payload = {
      name: $("name").value.trim(),
      brief: $("brief").value.trim(),
      target: activeTarget,
      mode: $("mode").value,
      parent: $("mode").value === "expression" ? $("parent").value : "",
      threshold: Number($("threshold").value) || 90,
      retries: Number($("retries").value ?? 2),
    };
    const { id } = await api("runs", payload);
    await refresh();
    select(id);
    schedulePoll();
    toast("已加入生成队列");
    $("title").scrollIntoView({ block: "nearest" });
  } catch (e) {
    toast(e.message);
  } finally {
    $("go").disabled = !cfg.ready;
  }
};

(async () => {
  cfg = await api("config");
  applyReadyState(cfg.ready);

  cfg.presets.forEach((p) => {
    const b = node("button");
    b.type = "button";
    b.append(
      node("b", `${p.age} 岁 · ${p.name}`),
      node("span", p.tag || ""),
    );
    b.onclick = () => {
      const keepTarget = activeTarget;
      preset({ ...p, target: keepTarget });
      const savedSameTarget = runs.find(
        (s) =>
          (s.target || "head") === keepTarget &&
          s.name === p.name &&
          s.mode === "full" &&
          s.status === "done",
      );
      select(savedSameTarget ? savedSameTarget.id : null);
    };
    $("presets").append(b);
  });

  setTarget(cfg.defaultTarget || "body", false);
  await refresh();

  const running = runs.find((s) => s.busy);
  const bodyDone = runs.find((s) => s.target === "body" && s.status === "done");
  const initial = running ?? bodyDone ?? null;
  if (initial) {
    preset(initial);
    select(initial.id);
  } else {
    preset({ ...cfg.presets[0], target: "body" });
    select(null);
  }
  schedulePoll();
})().catch((e) => toast(e.message));
