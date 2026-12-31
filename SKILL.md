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
Custom sheets start from the brief. For `--demo --target head`, each stage uses the corresponding full-body final as an identity reference for an independently drawn head sheet.

## Studio knowledge

See [the studio library](knowledge/README.md) for anatomy, bones, muscles, facial actions, stylization, animation, sculpture and texturing. Select the relevant notes by stage and region using `node_knowledge.py`. Keep blind review limited to general structural facts. Verify actual section versions in the Agent log.

## Sculta model handoff

The desktop queues a 3D job when a paired head and body are accepted. To explicitly rebuild a matching pair use `GALATEA_DATA_DIR="$HOME/Library/Application Support/studio.galatea.desktop" .venv/bin/python cli.py --model BODY_ID HEAD_ID --json`. Standard studio A-pose body and head sheets are registered automatically. Sculta creates a static textured GLB with an inferred back. Local checks include manifold geometry, component contact, self-intersections, garment coverage and three silhouette projections. The online judge reviews rendered GLB views against both source sheets. Static model review automatically requests up to five repairs by default. The 3D repair limit can be set from zero to eight, independently of the sheet budget. Stop when no new safe adjustment is available. On a matching pair, v10 can reuse the last locally verified fit, then runs all checks again. Check the final review before reporting success. Failed attempts do not replace an approved model. Older v1 exports have local checks only.

For v11 the independent 角色还原度 reviewer can veto the overall judge. Compare the current colour sheet, its own approved bone stage when available, the actual head render, enlarged eyes and aligned front, oblique and profile pairs. Inspect all five identity criteria and each view's evidence. Require the same 85 average, 75 minimum per item, confirmed identity and no blocking finding. A new mesh must pass both 抬膝 and 半蹲, including their visual rounds. Reuse verified numeric parameters only. Keep previous accepted files intact and report a refusal or interruption accurately.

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

- Styles, trait options and body types: [styles.json](styles.json)
- Stage prompts & acceptance gates: [stages.json](stages.json)
- Studio & CLI overview: [README.md](README.md)
