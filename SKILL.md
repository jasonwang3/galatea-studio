---
name: galatea-character-studio
description: >-
  Generate high-appeal 2.5D/3D East Asian anime character orthographic 3-view
  turnarounds (front A-pose, 40-degree 2.5D three-quarter, and 90-degree right
  profile) with decoupled 9-head slender curvy proportions, progressive white
  clay -> SSS skin -> streamlined muscle stages, independent VLM quality review,
  and height-aligned front/3-4/side PNG slices for Blender or 3D modeling. Use
  when the user asks to design or generate a character turnaround sheet, 2.5D
  white/clay base model, full-body skin/muscle reference, head 3-view, or
  orthographic blueprints for 3D character modeling.
---

# Galatea Studio (`galatea-character-studio`)

## Overview

Orchestrates a durable LangGraph multi-stage character generation & independent visual review pipeline:

- **Full-Body Pipeline (`--target body`, default, 3 stages)**:
  1. `01 全身2.5D白模` (`clay`): Prompt-only zero-mask white clay sculpt + PCHIP decoupled 9-head proportion calibration (`~60%` slender legs, full uplifted bust, cinched wasp waist, lifted peach glutes S-curve, and H1/H2 `+16%~+24%` golden head-to-shoulder ratio).
  2. `02 全身肌肤与五官` (`skin`): Locks onto Stage 1 white model; applies lineless 2.5D/3D SSS skin, subtractive anime nose/lips (zero nasolabial folds), and expressive anime eyes/brows/lashes.
  3. `03 肌肉体态刻画` (`muscle`): Locks onto Stage 2; adds graceful planar/streamlined anatomical tension (collarbone hollows, ribcage hint, soft `11-line`川字马甲浅沟, toned slender limb planes).
- **Head Pipeline (`--target head`, 4 stages)**: `骨相与五官` → `肌肤与唇色` → `虹膜与视线` → `眉睫与神态`.

## Preflight & Agent CLI Execution

1. **Check environment & Codex login**:
   ```bash
   .venv/bin/python cli.py --check --json
   ```
2. **Generate character + Blender orthographic slices**:
   ```bash
   .venv/bin/python cli.py \
     --name "星汐" \
     --target body \
     --mode full \
     --slices \
     --json \
     --prompt "24 岁星海领航员女性，9头身纤细修长沙漏比例，丰满高挺胸线、极细蜂腰、高翘蜜桃臀与修长仙女腿；精致瓜子小V脸，冰蓝色上扬猫系杏眼，清透冷白玉肌，柔美川字马甲浅影"
   ```
3. **Refine a specific stage in-place**:
   ```bash
   .venv/bin/python cli.py --resume <RUN_ID> --stage 2 --fix "加强锁骨窝与柔美11字马甲浅沟" --slices --json
   ```

## Additional References

- Aesthetic laws & archetype matrix: [aesthetics.json](aesthetics.json)
- Stage prompts & acceptance gates: [stages.json](stages.json)
- Studio & CLI overview: [README.md](README.md)
