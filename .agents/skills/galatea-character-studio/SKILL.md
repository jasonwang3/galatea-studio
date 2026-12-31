---
name: galatea-character-studio
description: >-
  Generate anime character orthographic 3-view turnarounds (front A-pose,
  40-degree three-quarter, 90-degree right profile) in a selectable style
  (2.5D figure, Japanese anime toon, Korean semi-real, Chinese gacha toon, or a
  user-saved custom style) with per-character face/eye/brow/nose/lip/body
  traits, progressive clay, skin and muscle stages, measured and blind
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
| `diversity` | 身份审核 checks a recreation against its own approved identity. Only new characters enter cross-character review. | none |
| `decide` | 调度 (code): gates, retries, best-candidate selection | — |

Pipelines: `--target body` (default) `白模 → 肌肤与五官 → 肌肉体态`; `--target head` `骨相 → 肌肤 → 虹膜 → 眉睫`.
Custom sheets start from the brief. For `--demo --target head`, each stage uses the corresponding full-body final as an identity reference for an independently drawn head sheet.

## Studio knowledge and anatomy references

Use `knowledge/disciplines/` for the eight subjects and `node_knowledge.py` for the stage, region and motion assignments. Each section opens with a short paragraph for prompts. Keep extended examples and named sources in the library. Separate static expressions from temporal evidence. Respect the current stage and the approved identity. The desktop library shows planned uses. Check the actual versions in the Agent log.

Maintain the eight source notes in `knowledge/anatomy/` using `knowledge/README.md`. Check source links before revising them. Keep structural observations distinct from studio preferences. The build compiles notes into a read-only SQLite catalogue. Python selects the sections for each node. The blind reviewer must only receive generic structure. Match style studies by style identifier and preserve the identity of the approved pair. Use the Agent log to verify actual inputs, article versions, evidence and replies. Do not infer unrecorded historical prompts.

## Paired drawing revisions

For new desktop pairs, share the drawing allowance across the body and head stages (default four redraws, configurable from zero to five). Preserve the separate static allowance, including its initial round. Resume legacy jobs with their recorded combined cap.

For a localized correction, verify the prior draft digest, register each view separately, and check the exterior pixels and boundary before scoring. Record view-specific differences for blind surface findings. An unchanged region with a new veto requires an independent reading of both drafts before a redraw. Stop on disagreement or an unverified fix. Preserve every score and veto.

Combine the art director's actionable fixes with hard facial grades, blind defects and registration findings. Preserve upstream references and the last valid same-stage sheet. Independent cheek, jaw-angle and chin controls use the registered per-view frames. Use only explicitly directed movements. Verify untouched pixels, per-region support and seam alignment before grading. On regression retain a verified earlier reference for the affected parts. Do not substitute scores or copy approval from a different file.

For a historical identity check, distinguish permitted local contour detail from identity-defining proportions. Keep every identity veto and grade. Arbitrate competing directions against the actual candidate and verified references before the next repair. Never give contradictory raw instructions to the artist. A numeric drop calls for independent image comparison. Record the registered per-view differences, location and visible cause. Stop if the evidence is inconclusive.

Separate instructions to preserve geometry from requested movements, including view-qualified wording. Keep the first verified clay sheet and its hash across head edits. A coordinated edit still needs registered masks, measured profile and lower-face locks, and a cumulative transverse budget. If the approved historical sheet already has a verified chin width, do not expand it again just because the same brief is used. A failed lock or unresolved diagnosis stops automatic drawing.

For explicitly wider chin bases, verify the approved same-design reference before localized clay generation. Record the near-tip cross-section, lower-face fraction and profile nose-to-chin offset before and after the transverse correction. Compare all protected profile pixels. Treat the values as image measurements only. Keep the original visual and identity checks.

For a paired head clay repair, return typed per-view operations, amounts and locks. Validate the measured budget, eligible regions and source digest before reserving a redraw. Recheck the plan at generation and compare actual per-view support and width displacement afterward. Never infer success from a plan alone.

For an authorized eyelid or ear surface edit on paired head clay, use the current registered image to localize the upper rim tip, lid meeting, inner helix, concha and tragus. Treat the fork as a target area rather than an observed branch. Verify every targeted sample against the editable core after silhouette protection. Check the same coordinates again on the returned image. Insufficient contrast, missing views or unsupported sites stop the repair. Pixel changes do not replace visual review.

On an unchanged eyelid dispute, use the same claim and named views in two independent readings before freezing a disproved finding. Keep the old veto. Only independently supported other defects can justify a redraw, and every new file still requires full review. Incomplete, conflicting or uncertain evidence stops work.

For registered clay repairs, compare the unmarked detail board with the complete original. Review contour.shape_metrics for tip separation, rim contrast, shadow on the unsupported side, both antihelix branches, tragus and authorized cheek and jaw transitions. A shorter wing can be caused by a blurred rim. Treat image-space contrast as a diagnostic only. Keep original head shape limits, independent age reading, original hard vetoes and the shared redraw budget. Consult the recorded images when determining whether another localized operation has a visible cause.

For a registered angular adult head, check the profile from the forehead to the nasal root against that character's own approved clay. A new first sheet can carry a bounded brow correction only when the sagittal edge, both frontal arcs and the oblique arc agree. Preserve the registered eye positions, the entire upper rim and the previous eyelid and ear work. A missing reference or a conflicting view leaves that operation unapplied. Never estimate age from these distances. The independent blind review remains mandatory.

On new paired head sheets, measure eye height and eye-to-mouth spacing from the same visible crown and chin. Confirm the bilateral eye position again at body resolution. Keep the artist's placement if the independent measurements disagree, are missing, or support no common improvement. Preserve the raster measurements for geometric locks and old journals. An age-report heading alone supplies no evidence for learning a construction change. Require descriptions of the same regions across the verified sheets and retain every independent veto.

For paired jobs with face_frame_version 1, use a single visible span for eye, subnasal and lip-to-chin proportions. Verify the lip seam on both sides and keep a missing mark unknown. Preserve the original mouth row and mask-based shape locks separately. The artist may see the three native crops from this character's current body clay. The director and arbiter compare the same numbered originals and the same digest-bound two-row board. Fit the three lower views with a single scale, remeasure both poles and check the lip seam again after reduction. Judge fine detail from the original image. A blind reading may only see the candidate and its own detail sheet. Neither the comparison board nor its measured intervals may determine age or replace a veto.

For inner-ear repairs, preserve every continuous antihelix section already present. If the original conchal lip cannot be registered at fixed columns, follow one uninterrupted crest from the original anchor and remeasure that same path after editing. A shoulder correction needs a supported inner wall and repeated loss of the outer flank. Where donor shading damages a verified fork, recover only that ear from the bound preview, with no overlap into adjacent operations. Keep the six-arc, lip, feature contrast and exterior checks independent of the visual review.

## Sculta model handoff

The desktop queues a 3D job when a paired head and body are accepted. To explicitly rebuild a matching pair use `GALATEA_DATA_DIR="$HOME/Library/Application Support/studio.galatea.desktop" .venv/bin/python cli.py --model BODY_ID HEAD_ID --json`. Standard studio A-pose body and head sheets are registered automatically. Sculta creates a static textured GLB with an inferred back. Local checks include manifold geometry, component contact, self-intersections, garment coverage and three silhouette projections. The overall judge compares rendered GLB views against both source sheets. In v7, a sculptor proposes the initial fit and eight independent reviewers inspect eyes, ears, nose, lips, cheek and jaw, hands, feet and trunk using multi-angle views in clay and with materials. Use the regional plates, sculpture photos and failure examples in `knowledge/studies.json` only as teaching references. Keep them separate from the character and current mesh evidence. An independent repairer handles visual failures. Local failures use deterministic corrections. Inspect the evidence, correction advice and five marks per region. Each region must average at least 85 with every item at least 75 and no blocking findings. These are studio thresholds. Bounded procedural repairs regenerate the geometry before all checks run again. Static model review automatically requests up to five repairs by default. The 3D repair limit can be set from zero to eight, independently of the sheet budget. Stop when no new safe adjustment is available. On a matching pair, v10 can reuse the last locally verified fit, then runs all checks again. Check the final review before reporting success. Failed attempts do not replace an approved model. Older v1 exports have local checks only.

For v11 the independent 角色还原度 reviewer can veto the overall judge. Compare the current colour sheet, its own approved bone stage when available, the actual head render, enlarged eyes and aligned front, oblique and profile pairs. Inspect all five identity criteria and each view's evidence. Require the same 85 average, 75 minimum per item, confirmed identity and no blocking finding. A new mesh must pass both 抬膝 and 半蹲, including their visual rounds. Reuse verified numeric parameters only. Keep previous accepted files intact and report a refusal or interruption accurately.

## Desktop static regression review

For neutral-only runs keep motion disabled and count all attempts, including geometry rejections, against the configured cap of at most four. Compare the last three scored attempts per category and across all ten numeric votes. Two consecutive strict declines suspend ordinary repair. Keep the overall veto separate. Review the stored evidence and the versioned local knowledge listed in the reflection record. Treat identical inputs with conflicting votes as a review issue. Do not change anatomy on the strength of a material-only artifact or unverified score movement.

Use only a supported new local method with a stated cause, an observable prediction and a protected boundary. Verify the next candidate under the same checks and remaining budget. If evidence or a suitable method is missing, record the specific gap. For algorithm changes, consult primary references, update the relevant knowledge note and implementation, and replay a regression fixture before using the method. Never reset a spent budget or promote a failed candidate.

Check each changed subscore in the three reviews before attributing a decline. Distinguish the permitted repair menu from the underlying model controls. Never initiate research from an unverified cause. For a confirmed far-lash cutoff, measure both frontal strokes and the oblique tip, verify both roots and isolate short-range occlusion. Keep the registration, the independent vetoes and the total attempt cap intact.

### Conflict review and surface evidence

Read each attempt’s evidence_log in review.json. Compare local panel hashes, changed pixels and section coordinates across rounds. Treat the first report as a possible earlier miss. Absence in a later report does not prove repair. Keep original vetoes. A separate arbiter must localize a disagreement in the source and render before editing the disputed region. Freeze uncertain edits. Trace lower-lid occlusion and cheek curvature independently on fixed lateral cuts. Recheck the signed fairing correction against unchanged clay lighting and all silhouette limits.

### Research during static repair

When an identified algorithm or knowledge gap blocks repair, inspect the evidence in `review.json`. Keep disputed grades out of the causal evidence. The static worker uses read-only Codex web research and composes bounded operators in `static_research.py`. For a material-only diagonal pattern on the thighs and knees, mark `研发缺口[leg]`. For an infraorbital trough visible in clay, mark `研发缺口[orbit]`. Each method must pass replay against the source-locked samples before installation under the head run’s `static-skills` directory. Inspect the saved program, source, protected boundaries and local measurements. Repeat the full independent check under the existing round cap. Stop on uncertain causes, unsupported operators, unverified sources or failed replay. Never use a local measurement to override a visual veto. For unsupported projection, line rendering, topology or shape operators, keep source-backed drafts in `research_notes` apart from active methods. Such notes cannot initiate a new round. Independently diagnosed edits may proceed only within their own bounds.

### Versioned projection changes

Use `static_kernel.py` for diagnosed profile projection errors on calibrated static characters. Codex can author the numerical mapping as an arithmetic expression. Compile it to a monotone lookup table without executing Python or shell commands from a proposal. Compare the same mesh with and without that table against the source profile. Reject frontal or clay changes and any worsening of core width. A trial stays in the batch until every formal vote passes. Never replace a published mesh on failure. Keep the full body in the overall review. For static hands and feet, use the fixed upper-chest-to-sole view plus the full-resolution regional view and the complete source sheet. Reuse only exact, authenticated review inputs.

### Joint static fitting

For calibrated static heads, inspect geometry.surface_fit for the preauricular normal profiles, under-eye and mouth bends and three-view silhouette limits. Check the exported model again. Retain all earlier accepted face limits within a batch. If a local reversal is possible, keep only independently diagnosed edits. Count rejected candidates in the same budget. For revision 3 compare real 83° iris taper, 90° colour width, both 40° and 47° far-eye visibility and the original frontal and clay images on the same mesh. A measurement cannot override the independent reviewers.

For registered profiles, compare the visible sclera arc to both the oblique and side artwork. Check the independent clay and the coloured surface in the exported GLB. Confirm both lips survive fusion, inspect the welded mouth section and verify each sole against the source height. Preserve the original clay, manifold and review limits.

For joint colour and volume registration, check geometry.landmarks and projection.joint_errors on each exported plate. Record both jaw-light boundaries, the projected eye centres, iris dimensions and lip section. Preserve prior view minima to within raster sampling precision. Reuse a local control only with the matching source, mesh, panel hashes and a verified transition. Never inherit an earlier score from different evidence.

Inspect geometry.brow_registration and projection.brow_profile on static models with a supported clay and colour profile. The eight depth samples refer to the nasal root. Compare the actual exported GLB against both drawings and check the lit and clay views for a shelf above the eye. A missing or inconsistent profile cannot provide a depth target. Keep the original facial grades and vetoes.

## Preflight & Agent CLI Execution

For a new brief, leave style and head count on auto unless the user supplied explicit choices. Preview with the desktop prompt_defaults action. Freeze the resolved style, proportion and trait choices in the paired job before rendering. An existing character keeps its stored settings.

During body colour registration, distinguish the discrete apex row from the continuous chin section. If the integer locks hold but the apex and shelf controls cannot reach the measured target within budget, try a bounded rotation around the unique measured row. Always remeasure from the original colour source, retain the same candidate limit and reject any protected-area change. Multiple candidate rows require disambiguation first.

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

Optional: point roles at different models with `GALATEA_JUDGE_MODEL`, `GALATEA_ARTIST_MODEL`, `GALATEA_PLANNER_MODEL`, `GALATEA_SCULPTOR_MODEL`, `GALATEA_REPAIR_MODEL` (and `*_EFFORT`).

## Additional References

- Styles, trait options and body types: [styles.json](../../../styles.json)
- Stage prompts & acceptance gates: [stages.json](../../../stages.json)
- Studio & CLI overview: [README.md](../../../README.md)

## Cross-view evidence

Keep each original finding and camera together through comparison, adjudication and repair. Read the full sheets and paired same-camera crops, then check the reported location against the unchanged core and actual edited pixels. An overlapping window alone cannot identify the cause. Require a unique repair target and actual coverage before spending a redraw. Conflicting or missing evidence leaves the original veto in force. Never transfer a confirmation between cameras.

## Full-body colour

For a failed front-height lock, compare the signed crown and chin errors independently. If the crown accounts for the height discrepancy, solve its row before moving an aligned chin. Keep all original height, width, lip, profile and lower-face tolerances. Remeasure the full sheet from the original donor.

For static registration of low-saturation eyes, isolate the lid band in the same coordinates on the artwork and the render. Exclude a disconnected fleck only when the main lid has strong support, the fleck is tiny and there is a clear vertical and horizontal gap. Retain real short wings and stronger competing components. For ear seams keep every collision seed and use a complete smaller neighbourhood only when it fits the physical limits. Recheck contact, area, winding, spacing and intersections before export.

For paired full-body skin work, authenticate the current accepted clay and inspect skin_evidence. Register each camera separately. Fit the head and lower-body alignment from separate measurements. Apply a skin-only palette change to the registered layer, never import donor geometry for a tint. Retain the geometry tolerances and all independent votes. Distinguish measured failures from unmeasurable input and never spend another redraw on a failed lock without a diagnosed repair.

## Identity and comparison

Determine identity from the complete resolved design independently of task status. A recreation uses only its own completed and verified historical sheet. For the first head of a recreated body, verify the approved body identity vote, final digest, and head review against that final. A missing or changed pinned reference blocks review. Never send a recreation to cross-character review, even on a veto. Only new designs enter that review. Exclude interrupted versions of the same design and never exempt an unrelated namesake. Verify identities and file hashes against the actual attachments in identity_audit.

For tied chin-to-neck turns record the measured subpixel drops and keep the original integer lock. A one-row mismatch can require a bounded vertical correction even when the continuous height is within tolerance. Resample the original layer, remeasure the chin band and recheck all locks and exterior pixels before accepting.

## Visible limb registration

For static paired colouring and muscle stages inspect skin_evidence.limbs. Match the original camera and screen side. Use visible silhouettes and separate segment errors, including finger and sole reach. Occluded tracks cannot authorize a repair. Reject an unverified side, displaced protected regions or a repair without measured improvement. Count geometry-only correction against the shared redraw budget. Preserve the clay and accepted skin references and retain independent grading.

## Coordinated head repairs

Read repair_check.width_solution and deferred separately from the original arbitration. Project the preferred width change onto the feasible interval under the measured reference, cumulative limit and authorized strength. Keep flattening independent of transverse displacement. Send the artist only the revalidated operations and original verified attachments. Keep deferred findings available to the next review. Stop for an empty or repeated subset, unresolved evidence, a missing required site or a failed post-edit lock. Require fresh image review under the original gates.

## Defect attribution and local relief

Keep independent defects, directional landmarks and shared seams separate. Check attribution against the quoted observation for each camera. For registered repairs compare owned_changed with total pixel changes before crediting a region. For an outer-only eyelid operation preserve the opening and medial canthus. Compare the junction, contrast and residual shadow with the original, and review both ear branches and their intervening recess on the image. No measurement substitutes for independent visual review.

## Geometry arbitration

Use the operation's part, axis, direction and views together. A mandibular contour running toward the chin does not request chin narrowing. Interpret width, bottom curvature, projection, contour direction and surface turns separately. When opposing directions are localized to structured operations, allow one focused reading of the same verified images. Carry forward unaffected operations and every lock. Reject missing slots, changed cameras, larger amplitudes, changed sources and unresolved directions. Revalidate the merged plan before spending a redraw. Preserve original evidence and every veto.

For head clay, trace the continuous frontal jaw against oblique and profile silhouettes. Keep competing lip and chin edges unresolved if both have support. For an isolated frontal localization failure, allow only separately evidenced eyelid or ear relief in confirmed views when the original and current lower-face pixel hashes and camera frames match. Recheck the protected area after editing. Record deferred controls and retain every review gate and the shared repair budget. Treat the cheek as a landmark when describing a fused tragus ridge. Keep a shared seam or a distinct cheek defect in scope.

For the full-body skin stage, inspect skin_evidence.steps for joint profile correction. Require the original zero tolerance for both profile height and nose-to-chin projection. Check the source hash, the best retained residual, substeps and outside-patch pixel count. Never substitute an intermediate candidate for the final remeasurement, limb checks or independent votes. These bounded samples use a single donor. Count any new drawing against the shared repair allowance.

For typed head repairs inspect local_edit.effects and reconstruction. Authenticate the per-operation masks against the exact source, plan, output and counts. Each mask requires both a final pixel change and a change when that operation is omitted under the same registration. Keep multiple owners ambiguous. After two consecutive declines, allow one residual solver only with repeated same-view structural evidence, verified prior contributions and resolved arbitration. Retain every veto and the shared drawing allowance. Treat fixed-location brightness and landmark distances as diagnostics.

For full-body profile registration inspect skin_reference.arc and skin_evidence.steps. Compare the subpixel vertical crossings and projected nose-to-chin measurements to the matching clay stations. Require the original integer locks as well as the additional continuous checks. Never select a tied row by proximity to the desired score or target. Reject separated bends or missing support and keep the prior verdict. Count new artwork against the shared budget.

For eyelid retraction check site_checks.runs and rim_runs against the measured lid and shadow paths, the original sample count, central coverage and fixed protections. Verify the same footprint after editing. When lid_hold is present, verify held pixels are identical and retained operations have independent evidence. Keep deferred findings open for review. Replanning uses the original input and grants no additional drawing rounds.

For eyelid tracking compare raw landmarks with track.anchor and lower-arc drift against the authenticated first draft. Inspect the actual image even when the height-field fit reduces seam contrast. For a three-draft plateau check switch_reason, both operation records and repeated findings in each camera. Allow a single alternative reconstruction with confirmed support. In a uniquely contradicted adjacent attribution inspect region_audit, region_second and region_second_audit. Require the same defect and unique support in the overlapping box. Do not promote an operation from a count alone.

For globe-based draft repair inspect landmarks.orbit, the common 3-D contact arc and all requested camera projections. Check each per-operation contacts record against its ablation mask. Require independent evidence for the upper arch and respect frozen canthi. A local sphere fit provides draft evidence only. It cannot certify the eventual mesh or bypass a visual veto.

Read repair_check.orbit_preview separately from local_edit.effects. The former uses only the authenticated source and no donor. Demand at least three supported changes at the projected junction and any authorised central arch in both checks. Keep the post-edit contour and blind-review gates.

For weak lower rims inspect repair_check.lid_tracks on both drafts. A normal projection must agree with the original peak, connect to strong observations and meet the same contrast, count and span gates. Never interpolate missing samples. For lid_hold or ear_hold verify retained evidence, preserved detector windows or measured envelopes, and zero change inside every frozen region. Permit one independent replan on the same verified source. Keep the deferred finding open. A drift, missing lock, repeated subset or second collision ends the attempt.

For typed eye repairs inspect lid.corner and lid.arch_views against the actionable clauses, original finding, inherited geometry locks and lid_plan. Distinguish a long overhang from a short residual fold at the measured junction. Do not infer retraction from a shadow or a preservation instruction. Limit a semantic conflict to one independent rereading of the affected operations on identical images. Keep every other operation and all vetoes. Require the same view set, no arch expansion and no increased amplitude. Stop on unresolved evidence. A short contact reconstruction still needs a measured effect at every site, unchanged protected pixels and independent review.

## Cross-round evidence

For a retained solver, verify inherited_solver against the two adjacent drafts and the original operation contribution. Preserve all independent verdicts. Compare each eyelid projection on the real output and the preflight. Check both the remeasured junction distance and the original shadow site. A smaller gap alone cannot approve a sheet.

Keep neck-base and forehead evidence separate from authorized editing masks. Finish same-view review of a newly reported unchanged area even on the last attempt. Compare the submitted image digests and crop with the record. Check age_audit when an estimate crosses the existing age gate or changes by at least three years. Require independent blind readings and same-view evidence for any claimed change. Never average away a veto, add a redraw or promote a rejected sheet.

For a registered clay reconstruction, verify the exact input PNG, current identity, arbitration inputs, camera coverage, orbit preview and operation list against the plan fingerprint. A local veto is still a rejection. Nonfatal corner work requires same-view evidence from the blind review. Check that every requested operation has its own measurable contribution in each requested view, including separate width and flattening changes to the chin. Keep the artist donor requirement for edits needing new material. Stop on a missing contribution. A successful replay is a geometry check only and must never enter the approved library.

Review medial and lateral canthi separately. Compare the same nasal landmarks on authenticated adjacent drafts even if the temporal wing changed. Require explicit same-view confirmation for a new veto in an unchanged nasal crop. Keep uncertain evidence unresolved. Check the measured anchor, its fixed neighborhood and the separate central arch permission before and after a medial repair. Never treat a medial complaint as evidence that the temporal repair failed.

## Paired clay registration and central lid checks

For a first independent head, compare body_clay against the accepted clay of the paired body and its final identity digest. Read head_assembly for the archived artist PNG, the submitted PNG, each measured section and any deferred axis. Check both digests. The raw artist output, rejected historical material and geometry receipts must stay out of blind review. Revisions and completed identity references retain their own geometry locks.

For an independently authorized central arch adjustment, distinguish the frontal opening floor from a lateral freeze. Verify the measured margin, arch_reference samples and the combined output against the isolated upper lid. Compare the lower rim samples after cheek work. If a visible defect recurs across cameras, check the per-operation contributions in the same cameras. A first switch to a fillet and reuse of an effective solver have separate evidence requirements. Neither permits an extra round. Report geometry replays separately from formal grades, approvals and saved models.

### Auditing a paired head after a repair

For head registration version 3, verify the candidate, identity, and accepted body clay digests against shape_comparison. The director and arbiter see the paired clay. Keep all identity references, numeric targets, and design ages out of blind review. Locate the eye centre independently on both sides of the paired body. If that measurement is missing, leave the vertical position alone. Trace any vertical change to the accepted clay and recheck both canthi, aperture, lower face and projection. Compare all five mandibular widths and the curve between them. A fixed_jaw_rim operation preserves the outline during interior modelling.

When checking a lateral eyelid repair, inspect the actual lower-margin tangent, temporal shadow, rim brightness, and contact on the final pixels for each view. Inspect the preview separately. A small tip-to-meeting distance alone cannot clear a visible hook. For age_audit.current_veto, both readings rejected the current image. Retain the veto, exclude the disputed previous age from learning and keep the visual regression review independent.

For full-body colour, a vertical compensation requires consistent signs in both continuous residuals, a single stable turn, and the original colour layer. Verify both integer locks, continuous errors, other cameras and limb coverage after sampling. The bounded numerical trials count separately from drawing requests. Record any failed trial and preserve the previous final.

For paired head drafts with finding_scope 2, trace the anatomical subject and the named cameras through assessment, arbitration, planning, comparison and evidence. Show the brow and superior orbit when a nasal endpoint only locates a brow defect. Require separate coverage for a distinct nose or eyelid finding. Keep inspection context out of the edit mask. Replay older records under their original scope.

For plane_registration 1, keep nose-base to chin separate from lip to chin. Require independent landmarks and paired clay in the same cameras. Do not infer a design age from either ratio. A cheek or jaw adjustment needs corroboration across views and a new measurement after composition. Record withdrawn cameras and leave unobserved regions alone.

On a static export, compare the projected cheek and mandibular sections to the source clay. Recompute the response on the corrected surface after any under-eye repair and compare every residual, mouth fold, orbital transition and silhouette to the original. Check the exported temple separately. Route raw mesh failures before export-only checks. An offline mesh check supplies no visual approval or final.

For contact_registration 1, compare the translated canthus neighbourhood and all paired aperture samples with the original. Keep the ear-side stop fixed. Inspect the measured approach of the upper lid to the junction in each requested view, including the final composited pixels. Inherit this alignment only when the same camera, side, upper ray and measured error recur on the authenticated input.

For ear repairs, distinguish the upper helix from the antihelix. Check the helix arc at its three sampled sections for an isolated rim operation. For internal relief compare original and observed landmarks, patch correlations and crown protection. A relocated concha needs a separate supported edge. Preserve unrelated operations when a match is weak.

For construction_registration 1, a sole first draft after redraw exhaustion can confirm a verified earlier pair once. Require the same identity, distinct image hashes, matching views and repeated independent observations. Never chain confirmations. Recheck all four outer lid contacts and each ear crest, flank and notch after compositing. Roll back an unsupported part independently. Record initial construction separately from repairs and keep all formal review gates.

Use the saved style family for static materials. Keep the original geometric registration, face-count budget and independent outline checks. Use golden iris correspondence only with consistent bilateral and profile observations. Check both the source and the rendered profile width, the intermediate view near 68 degrees, the far eye, eyebrow, ear attachment and return to neutral. A material correction must not change the underlying clay. Never spend another round on an inactive eye control or repeat an unchanged, authenticated rejection.

When a static portrait records temple_trace, compare the left and right 40°, 68° and 90° projections to the original lash, the colored render and the same clay view. Inspect the texture mapping first if a second stroke separates from the lid only during rotation. A connected lash tip can legitimately reach the temple. Missing visibility or a missing eyelid anchor gives no verdict. Keep the face shape and identity reviews independent. Do not carry evidence across different mapping versions.

For cartilage_registration 1, inspect the inner ear at the requested cameras. Locate the original conchal lip before fitting the inferior crus. Compare the same six radial sections on the source and pinned result, following the two crests and the intervening fossa. Require at least four consecutive sections, preserve existing continuity, and check for an extra parallel rim. Verify the pixel evidence again before inheriting a fork repair. Defer an unregistered ear independently and preserve the other verified operations. A local section count cannot substitute for blind or static review.

For canthus_registration 1, check the upper and lower margins independently in the original camera. Measure both gradients against the fixed native curves after silhouette pinning. A small tip gap alone cannot show that the commissure is continuous. Keep an earlier fit on ambiguous sections, weaker contrast, loss of landing support or regressed fixed-site shadow. Record each hold separately. Carry verified per-eye error bounds into a subsequent repair only when the adjacent image hash, camera, side, landmarks and measured pixels agree. Never repeat the earlier displacement or count this geometric evidence as a visual approval.

For jaw_registration 1, use the paired white-clay sheets and check the same five mandibular stations at native and matched sampling densities. Keep the original silhouette widths, check both visible edges and both pole estimates, and distinguish size from the angle of the jaw. A disagreement between scales cannot justify widening the face. Preserve a supported earlier fit if either measurement would regress. When the ear overlaps the upper jaw, report only independently visible lower stations and never extrapolate a repair. Require both flanks and an optical boundary for oblique chin recovery. A lip shadow alone is insufficient evidence of head height.

For paired full-body clay with face_screen 1, keep the original whole-figure reading and the native head crop reading distinct. The same blind request sees both. Check crop pixels, camera boxes and source hashes before using a result. Missing facial evidence cannot reverse a veto. Only an explicit, recurring appearance in two cameras and an authorized angular design permit the single local cheek or mandibular repair. Charge one shared redraw, recheck every protected contour, and require a separate blind comparison on a threshold crossing. Never copy estimates or approval into the next stage.

For plane_feedback 1, use an overshooting measured section to bound that camera's light response once, retaining the shared volume. Keep the other projections fixed. Recompose on the untouched input and remeasure all original sites against the same acceptance criteria. Keep a failed feedback attempt separate from visual approval.
