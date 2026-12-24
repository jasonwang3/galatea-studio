---
name: galatea-character-studio
description: >-
  Generate anime character orthographic 3-view turnarounds (front A-pose,
  40-degree three-quarter, 90-degree right profile) in a selectable style
  (2.5D figure, Japanese anime toon, Korean semi-real, Chinese gacha toon, or a
  user-saved custom style) with per-character face/eye/brow/nose/lip/body
  traits, progressive white clay -> skin -> muscle stages, measured and blind
  multi-agent review, anti-lookalike checks across characters, and
  height-aligned front/3-4/side PNG slices for Blender or 3D modeling. Use when
  the user asks to design or generate a character turnaround sheet, 2.5D
  white/clay base model, full-body skin/muscle reference, head 3-view, or
  orthographic blueprints for 3D character modeling.
---

# Galatea Studio (`galatea-character-studio`)

## Overview

A LangGraph workflow in which each role runs in its own isolated Codex session with only the tools it needs:

| Node | Role | Tools |
| --- | --- | --- |
| `parse` | 设定解析员: reads the brief into gender / age / traits the user left on `auto` | none |
| `draw` | 画师: generates or edits the sheet | `image_gen` only |
| `measure` | 测量工具 (code): three-view alignment, edge contact, percent-height grid | — |
| `review` | 审图总监 scores against the spec + 盲审员 describes the image without seeing the brief | none |
| `diversity` | 差异审查员: compares bone structure with same-batch / same-style characters | none |
| `decide` | 调度 (code): gates, retries, best-candidate selection | — |

Pipelines: `--target body` (default) `白模 → 肌肤与五官 → 肌肉体态`; `--target head` `骨相 → 肌肤 → 虹膜 → 眉睫`.
Stage 1 is always generated from the prompt alone (never edits a template image).

## Preflight & Agent CLI Execution

1. **Check environment, Codex login and per-role models**:
   ```bash
   .venv/bin/python cli.py --check --json
   ```
2. **List styles and trait options**:
   ```bash
   .venv/bin/python cli.py --list-styles
   ```
3. **Generate a character + Blender slices** (unspecified traits are drawn randomly while avoiding recent characters):
   ```bash
   .venv/bin/python cli.py \
     --name "星汐" --target body --style kr_semireal \
     --gender female --age 24 --heads 9 \
     --trait eye_shape=tareme --trait brow=flat --trait body_type=balanced \
     --slices --json \
     --prompt "24 岁星海领航员，冷静寡言。冰蓝色眼睛，冷白肤色，浅灰粉嘴唇。"
   ```
4. **Refine a specific stage in place**:
   ```bash
   .venv/bin/python cli.py --resume <RUN_ID> --stage 2 --fix "加深锁骨窝与腹部浅沟" --slices --json
   ```

Optional: point roles at different models with `GALATEA_JUDGE_MODEL`, `GALATEA_ARTIST_MODEL`, `GALATEA_PLANNER_MODEL` (and `*_EFFORT`).

## Additional References

- Styles, trait options and body types: [styles.json](../../../styles.json)
- Stage prompts & acceptance gates: [stages.json](../../../stages.json)
- Studio & CLI overview: [README.md](../../../README.md)
