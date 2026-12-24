# Galatea Studio · 伽拉忒亚

> **From Ivory Clay to Living Form.**  
> 渐进式 2.5D / 3D 二次元角色正交三视图创世工坊 —— **白模塑骨 → 肌肤赋色 → 流线肌理**。

[![License: MIT](https://img.shields.io/badge/License-MIT-2b5b48.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Workflow: LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1d3630.svg)](engine.py)
[![Agent Skill: SKILL.md](https://img.shields.io/badge/Agent_Skill-Standardized-5a8f73.svg)](SKILL.md)

**Galatea Studio（伽拉忒亚）** 取名自古希腊神话中皮格马利翁精雕细琢并赋予鲜活血肉的白玉雕像 *Galatea*。它通过 **LangGraph 状态机 + 独立会话视觉审校（VLM Judge）+ 解耦九头身几何校准引擎**，将一段角色文字设定渐进式锻造为可直接导入 Blender / Maya / ZBrush / Image-to-3D 管线的**高清正交三视图（正面 A-Pose、40° 斜侧 2.5D 主视角、90° 严格正侧面）及等高对齐切片包**。

![三阶渐进演化：01 全身2.5D白模 -> 02 全身肌肤与五官 -> 03 流线肌肉与体态张力](docs/showcase/progression.jpg)

---

## 核心特性 · Highlights

1. **三阶渐进塑形（Clay → Skin → Muscle）+ 头部四阶精修双管线**
   - **全身素体三阶段（默认）**：`01 全身 2.5D 白模`（确立专属骨相、头肩比与九头身骨架）→ `02 全身肌肤与五官`（无黑线 3D 次表面散射 SSS 柔光肤色与东亚二次元五官）→ `03 肌肉体态刻画`（锁骨窝、肋弓微影、柔美 11 字川字马甲浅沟与流线长腿张力）。
   - **头部特写四阶段（一键切换）**：`01 骨相与五官` → `02 肌肤与唇色` → `03 虹膜与视线` → `04 眉睫与神态`。
2. **零底图自由建型，彻底根治“素体娃娃脸同质化”**
   - 第 1 阶段白模强制采用**零底图纯提示词新建**，拒绝在固定 BJD 娃娃头/素体模板上做局部涂改，让每个角色的颅面比例、眼裂宽厚比与体型剪影彻底放开；第 2、3 阶段再严格原位锁定该角色自身的白模，实现**既有高度辨识度又零换脸漂移**。
3. **解耦九头身美学矩阵 + PCHIP 几何样条校准（`aesthetics.json` + `proportion.py`）**
   - 提炼主流次世代二游与手办原型的东亚二次元美学法则（浅眼窝、零法令纹、减法小瑶鼻、窄 V 尖颏、肌肉平面流线化而非欧美写实块状肌）。
   - **身体与头肩比解耦**：身体锁定 9 头身纤细高腰长腿 S 曲线（约 60% 仙女漫画腿、丰满高挺胸线、极细蜂腰、高翘蜜桃臀），同时针对无发裸颅引入 **H1/H2（`+16%~+24%`）黄金头肩比补偿**，配合单调三次样条（PCHIP）自动校准，解决扩散模型默认 7.3 头身矮粗均值偏置与裸颅“针尖小头”问题。
4. **独立会话五维严审 + 美术人工介入（Human-in-the-Loop）**
   - 每次生图与审图均在隔离的临时 ACP 会话中执行；首阶段对「美型骨相辨识度」设单项硬门槛。
   - 本地 Web 工作台内置**正交水平对齐标尺**、**上一阶底图对比**、**五维细分评分芯片**、**任意阶段手写意见定向精修**、**历史候选稿一键采纳**，以及**背景波谷智能避手三视图等高切片 ZIP 导出**。
5. **原生兼容 Agent Skills（`SKILL.md`）标准规范**
   - 内置 [`SKILL.md`](SKILL.md) 与 `cli.py --check / --json / --slices` 结构化机器契约，可被 Codex、Claude Code、Cursor、Antigravity 等 Agent 直接发现并串联下游 Blender 3D 建模工作流。

---

## 实机生成展示 · Showcase

以下三组角色均由 Galatea Studio **零人工修图、从零按文字提示词自动走完三阶段生成**：

| 晴芽 · 18 岁（H2 甜美头肩比 · 清透圆杏眼） | 绯夏 · 25 岁（明艳猫系杏眼 · 川字马甲浅沟） | 霜岚 · 30 岁（H1 御姐头肩比 · 冷艳细丹凤眼） |
| :---: | :---: | :---: |
| ![晴芽](docs/showcase/qingya.jpg) | ![绯夏](docs/showcase/feixia.jpg) | ![霜岚](docs/showcase/shuanglan.jpg) |

---

## 快速开始 · Quick Start

### 环境要求

- **Python 3.11 ~ 3.13**（推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理依赖）
- **Node.js 18+ & npm**（用于安装 `@agentclientprotocol/codex-acp` 本地协议桥接器）
- **Codex CLI 登录态**：使用 ChatGPT 账号执行 `codex login` 登录（程序仅监听本机 `127.0.0.1`，会自动清除环境变量中的 API Key 以确保走安全的本地会话授权）。

### 方式一：macOS 双击一键启动工作台

双击运行根目录下的 **`启动角色工坊.command`**，脚本会自动校验/安装依赖并在浏览器打开本地工作台 `http://127.0.0.1:8749/`（可通过环境变量 `GALATEA_PORT` 自定义端口）。

### 方式二：命令行启动与批量生成

```bash
# 1. 安装锁定依赖
npm ci --ignore-scripts --no-audit --no-fund
uv sync --frozen

# 2. 检查本机 Codex 登录与 ACP 就绪状态
.venv/bin/python cli.py --check --json

# 3. 启动本地 Web 可视化工作台
.venv/bin/python server.py --open

# 4. 命令行直接生成全身三阶段角色并自动导出 Blender 等高三视切片
.venv/bin/python cli.py \
  --name "星汐" \
  --target body \
  --slices \
  --prompt "24 岁星海领航员女性，9头身纤细修长沙漏曲线，丰满高挺胸线、极细蜂腰、高翘蜜桃臀与60%修长仙女腿；精致瓜子小V脸，冰蓝色上扬猫系杏眼，清透冷白玉肌，柔美川字马甲浅影"

# 5. 对任意已完成/待复核任务的指定阶段附加意见定向精修
.venv/bin/python cli.py --resume <RUN_ID> --stage 2 --fix "加深锁骨窝与极细腰部的柔美11字马甲浅沟" --slices
```

---

## 目录结构 · Project Structure

```text
galatea-studio/
├── server.py               # 本地安全隔离的 FastAPI 工作台服务（Loopback + CSRF Header + CSP）
├── engine.py               # LangGraph 持久化状态机（生成 -> 独立审图 -> 择优/返修 -> 正交切片导出）
├── artist.py               # 多管线零底图建型提示词组装与五维视觉审校器
├── proportion.py           # 多维二次元美学特征向量解析器 & PCHIP 九头身几何样条校准器
├── bridge.py               # 轻量 ACP v1 JSON-RPC 本地子进程通信客户端
├── cli.py                  # 支持 --json / --slices / --check 的命令行与 Agent 调用入口
├── aesthetics.json         # 可扩展的东亚二次元减法五官与解耦九头身美学参数矩阵
├── stages.json             # 全身三阶段与头部四阶段的渐进式雕刻与验收规范
├── presets.json            # 三组差异化年龄与体态预设角色
├── web/                    # 零前端框架的原生可视化工作台（标尺、底图对比、五维评分、定向精修）
├── references/             # 仅用于前端空状态阶段样板展示的参考图（绝不作为生图涂改底图）
├── SKILL.md                # 标准 Agent Skills 规范清单（支持 AI Agent 自动发现与编排）
└── tests/test_flow.py      # 全流程模拟自动化单元测试（零额度消耗）
```

运行单元测试（使用 Mock 响应，不消耗任何生图额度）：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## English Summary

**Galatea Studio** is an open-source, local-first progressive **2.5D/3D Anime Character Turnaround Studio** powered by **LangGraph** and **Codex ACP**. Instead of one-shot generation or inpainting over a single baby-doll template (which causes severe facial and body homogenization), Galatea sculpts characters in progressive stages (**`01 Prompt-Only 2.5D White Clay` → `02 Lineless 3D SSS Skin & Subtractive Anime Features` → `03 Streamlined Planar Muscle & S-Curve Tension`**), backed by a **Decoupled 9-Head Glamour Aesthetic Engine + PCHIP Geometric Spline Calibrator**, an isolated **5-Dimension VLM Art Director**, an interactive local Web Studio with orthographic alignment rulers, and automatic **Blender-ready height-registered `front / 40° / side` PNG slicing**.

## License

Released under the [MIT License](LICENSE).
