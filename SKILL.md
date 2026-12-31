---
name: galatea-character-studio
description: >-
  Generate anime character orthographic 3-view turnarounds (front A-pose,
  40-degree three-quarter, 90-degree right profile) AND textured 17-bone rigged
  3D `.glb` models via a 3D-first parametric pipeline (Blender 5.3 + Sculta
  unified 3D clay base -> AI style painting -> orthographic multi-view texture
  baking & Y-up skeleton binding) in selectable styles (2.5D figure, Japanese
  anime toon, Korean semi-real, Chinese gacha toon, or custom). Use when the
  user asks to design or generate a character turnaround sheet, 2.5D/3D white
  clay base model, full-body + head reference sheets, or a textured & rigged 3D
  `.glb` character model.
---

# Galatea Studio (`galatea-character-studio`)

## Overview (v12 · 3D-First Parametric Clay + AI Automated Workflow)

Galatea Studio builds characters from **one unified 3D parametric human mesh** first (`blender_rig.py`), eliminating 2D parallax drift and multi-view anatomical contradictions before AI painting begins:

| Stage / Node | Role | Mechanism |
| --- | --- | --- |
| `parse` | 设定解析员 | Extracts explicit gender, age, and facial/body traits from free-text brief; resolves anti-lookalike parametric spec (`spec.py`) |
| `draw` (Stage 0) | Blender 5.3 同源 3D 素体引擎 | Generates one watertight 3D character mesh (`rig_base.glb`) and renders pixel-aligned `0° / 40° / 90°` orthographic white clay sheets for both `body` (`1536×1024`) and `head` (`1536×768`) |
| `draw` (Stages ≥ 1) | AI 画师 + 正交配准 | Paints style, skin, iris, brows/lashes, and muscle shading onto the locked 3D clay silhouette (`image_gen`), then registers panels back onto exact 3D orthographic camera coordinates (`register_to_rig`) |
| `measure` & `review` | 测量工具 + 审图总监 + 盲审员 | Verifies 3-view alignment, style rendering family (`soft3d` / `cel` / `semireal`), and paired body-head colour/style coherence |
| `model3d` | 正交贴图烘焙与 17 骨骼绑定 | Projects finished `body` + `head` sheets onto `rig_base.glb`, reconstructs quad topology, and binds 17 Y-up identity-quaternion joints (`galatea-v12.glb`) with live posing & `.obj` quad export |

Pipelines:
- `--paired`: End-to-end automated `全身三阶段 → 头部四阶段 → 贴图烘焙与 17 骨骼绑定 galatea-v12.glb`
- `--target body`: `全身2.5D白模 → 全身肌肤与五官 → 肌肉体态刻画`
- `--target head`: `骨相与五官 → 肌肤与唇色 → 虹膜与视线 → 眉睫与神态`

## Preflight & Agent CLI Execution

1. **Check environment (Codex login, ACP, Blender 5.3 & Sculta)**:
   ```bash
   .venv/bin/python cli.py --check --json
   ```
2. **List styles and trait options**:
   ```bash
   .venv/bin/python cli.py --list-styles
   ```
3. **Full End-to-End Automated Character + 17-Bone Rigged 3D `.glb` (`--paired`)**:
   ```bash
   .venv/bin/python cli.py \
     --paired --slices --json \
     --name "星汐" --style kr_semireal \
     --gender female --age 24 --heads 9 \
     --trait eye_shape=tareme --trait brow=flat --trait body_type=balanced \
     --prompt "24 岁星海领航员，冷静寡言。冰蓝色眼睛，冷白肤色，浅灰粉嘴唇。"
   ```
4. **Rebuild 3D `.glb` from an existing completed body + head pair**:
   ```bash
   .venv/bin/python cli.py --model <BODY_ID> <HEAD_ID>
   ```
5. **Refine a specific stage in place**:
   ```bash
   .venv/bin/python cli.py --resume <RUN_ID> --stage 2 --fix "加深锁骨窝与腹部浅沟" --slices --json
   ```

## Additional References

- Styles, trait options and body types: [styles.json](styles.json)
- Stage prompts & acceptance gates: [stages.json](stages.json)
- Studio & CLI overview: [README.md](README.md)
