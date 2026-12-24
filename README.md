# Galatea Studio · 伽拉忒亚

> **From Ivory Clay to Living Form.**  
> 渐进式 2.5D / 3D 二次元角色正交三视图创世工坊 —— **白模塑骨 → 肌肤赋色 → 流线肌理**。

[![License: MIT](https://img.shields.io/badge/License-MIT-2b5b48.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Workflow: LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1d3630.svg)](engine.py)
[![Agent Skill: SKILL.md](https://img.shields.io/badge/Agent_Skill-Standardized-5a8f73.svg)](SKILL.md)

**Galatea Studio（伽拉忒亚）** 取名自古希腊神话中皮格马利翁精雕细琢并赋予鲜活血肉的白玉雕像 *Galatea*。它通过 **LangGraph 多角色工作流（设定解析、画师、测量、审图、盲审、差异审查）+ 可选风格库与角色特征 + 九头身几何校准**，将一段角色文字设定渐进式锻造为可直接导入 Blender / Maya / ZBrush / Image-to-3D 管线的**高清正交三视图（正面 A-Pose、40° 斜侧 2.5D 主视角、90° 严格正侧面）及等高对齐切片包**。

![三阶渐进演化：01 全身2.5D白模 -> 02 全身肌肤与五官 -> 03 流线肌肉与体态张力](docs/showcase/progression.jpg)

---

## 核心特性 · Highlights

1. **三阶渐进塑形（白模 → 肌肤 → 肌肉）+ 头部四阶精修双管线**
   - **全身素体三阶段（默认）**：`01 全身 2.5D 白模`（按规格确立骨相、头身比与体型）→ `02 全身肌肤与五官`（按所选风格渲染肤色、眼睛与眉唇）→ `03 肌肉体态刻画`（按体型量级叠加锁骨、腹部浅沟与腿部转折）。
   - **头部特写四阶段（一键切换）**：`01 骨相与五官` → `02 肌肤与唇色` → `03 虹膜与视线` → `04 眉睫与神态`。
2. **风格可选、可微调，角色特征防雷同**
   - 内置 4 种风格：`2.5D 手办柔光`、`日系动画三渲二`、`韩系半写实`、`国风二游卡通渲染`。每种风格包含渲染、五官画法、身体画法与审图要点四段提示词，可在工作台里逐段微调，或另存为自己的风格。
   - 每个角色单独指定 7 项特征：脸型、眼型（含垂眼 / 吊梢眼）、卧蚕、眉型、鼻型、唇型、体型，以及头身比。留“自动”的特征按风格偏好随机抽取，并避开同批次与同风格近期角色已用过的组合。
   - 第 1 阶段白模始终从零按提示词生成，绝不在模板图上涂改；后续阶段只在该角色自己的白模上叠加。
3. **多角色审校：每个角色只拿自己需要的工具**

   | 节点 | 角色 | 工具 / 职责 |
   | --- | --- | --- |
   | `parse` | 设定解析员 | 无工具；把文字设定里明确提到的性别、年龄、特征解析成结构化字段 |
   | `draw` | 画师 | 只有 `image_gen`；按规格生成或在底图上修改 |
   | `measure` | 测量工具（代码） | 测三视图头顶 / 脚底是否对齐、是否贴边，并绘制百分比测量网格 |
   | `review` | 审图总监 + 盲审员 | 无工具；总监按规格打分，盲审员**看不到设定**，只描述眼型、脸型、年龄、渲染大类，并从网格上读出下巴和胯底位置 |
   | `diversity` | 差异审查员 | 无工具；把白模和同批次、同风格的角色比骨相，太像就打回重做 |
   | `decide` | 调度（代码） | 分数门槛、单项硬门槛、返修预算与择优 |

   测量、盲审和差异审查发现的问题是硬门槛，不会被高分平均掉。各角色可以分别用 `GALATEA_ARTIST_MODEL` / `GALATEA_JUDGE_MODEL` / `GALATEA_PLANNER_MODEL` 指定不同模型。
4. **九头身几何校准 + 美术人工介入**
   - 白模阶段按头身比、年龄和体型推算裸颅占比与腿长，用单调三次样条（PCHIP）校准扩散模型偏矮的默认比例；无发裸颅会做 10%~20% 的头部补偿，避免“针尖小头”。
   - 本地工作台提供正交对齐标尺、上一阶段底图对比、五维评分、测量网格查看、任意阶段手写意见精修、历史候选一键采纳，以及三视图等高切片 ZIP 导出。
5. **原生兼容 Agent Skills（`SKILL.md`）标准规范**
   - 内置 [`SKILL.md`](SKILL.md) 与 `cli.py --check / --json / --slices` 结构化机器契约，可被 Codex、Claude Code、Cursor、Antigravity 等 Agent 直接发现并串联下游 Blender 3D 建模工作流。

---

## 实机生成展示 · Showcase

以下三组角色均由 Galatea Studio **零人工修图、从零按设定与三种不同画风自动走完三阶段（白模 → 肌肤与五官 → 肌肉体态）生成**：

| 晴芽 · 18 岁（日系动画三渲二 · 圆脸垂眼 · 纤细） | 绯夏 · 25 岁（国风二游卡通渲染 · 心形吊梢眼 · 健美） | 霜岚 · 30 岁（韩系半写实 · 修长半压睑 · 丰满曲线） |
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

# 4. 查看可选风格与特征
.venv/bin/python cli.py --list-styles

# 5. 命令行生成全身三阶段角色并导出 Blender 等高三视切片（未指定的特征自动防雷同）
.venv/bin/python cli.py \
  --name "星汐" --target body --style kr_semireal \
  --gender female --age 24 --heads 9 \
  --trait eye_shape=tareme --trait brow=flat --trait body_type=balanced \
  --slices \
  --prompt "24 岁星海领航员，冷静寡言。冰蓝色眼睛，冷白肤色，浅灰粉嘴唇。"

# 6. 对任意已完成/待复核任务的指定阶段附加意见定向精修
.venv/bin/python cli.py --resume <RUN_ID> --stage 2 --fix "加深锁骨窝与腹部浅沟" --slices
```

---

## 目录结构 · Project Structure

```text
galatea-studio/
├── server.py               # 本地安全隔离的 FastAPI 工作台服务（Loopback + CSRF Header + CSP）
├── engine.py               # LangGraph 持久化状态机（解析 -> 生成 -> 测量 -> 审图 -> 差异审查 -> 择优/返修）
├── artist.py               # 画师与审图总监：按角色规格组装提示词并五维打分
├── agents.py               # 设定解析员、盲审员、差异审查员
├── spec.py                 # 风格库、角色特征抽取与防雷同、比例推算与提示词拼装
├── proportion.py           # 轮廓测量、测量网格与 PCHIP 九头身比例校准
├── bridge.py               # 轻量 ACP v1 JSON-RPC 本地子进程通信客户端
├── cli.py                  # 支持 --json / --slices / --check 的命令行与 Agent 调用入口
├── styles.json             # 内置风格（渲染 / 五官 / 身体 / 审图要点）与 7 项角色特征选项
├── stages.json             # 全身三阶段与头部四阶段的渐进式雕刻与验收规范（与风格无关）
├── presets.json            # 三位使用不同风格与特征的预设角色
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

**Galatea Studio** is an open-source, local-first progressive **anime character turnaround studio** powered by **LangGraph** and **Codex ACP**. Characters are sculpted in stages (**prompt-only white clay → skin & features → muscle tone**) in a selectable, user-tunable style (2.5D figure, Japanese anime toon, Korean semi-real, Chinese gacha toon, or your own), with seven per-character traits that are randomized against recent characters to avoid lookalikes. A multi-role workflow — spec parser, artist, code measurement, art director, a **blind observer that never sees the brief**, and a **diversity reviewer** — gates every candidate, and finished sheets export as Blender-ready, height-registered `front / 40° / side` PNG slices.

## License

Released under the [MIT License](LICENSE).
