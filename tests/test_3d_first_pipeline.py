import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import blender_rig
import desktop
import engine
import model3d
import proportion
import rigging
import spec as specmod
from tests.test_refinement import png, rating


class Test3DFirstPipeline(unittest.IsolatedAsyncioTestCase):
    def test_blender_rig_and_clay_sheets_pass_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp = specmod.build(
                {"style": "figure_25d", "age": 26, "head_count": "9"},
                "26岁御姐剑士，修长鹅蛋脸，高鼻梁，上挑凤眼，9头身流线体态。",
                seed=77,
            )
            meta = blender_rig.ensure_shared_rig(root / "body", sp)
            self.assertTrue((root / "body" / "rig3d" / "rig_base.glb").is_file())
            body_clay = (root / "body" / "rig3d" / "rig_body_clay.png").read_bytes()
            head_clay = (root / "body" / "rig3d" / "rig_head_clay.png").read_bytes()

            m_body = proportion.measure_sheet(body_clay)
            m_head = proportion.measure_sheet(head_clay)
            self.assertEqual(proportion.layout_issues(m_body), [])
            self.assertEqual(proportion.layout_issues(m_head), [])

            reg_body = proportion.register_to_rig(
                Path("preset_art/winter-30/body/muscle.png").read_bytes(),
                meta["cameras"]["body"],
            )
            self.assertEqual(proportion.layout_issues(proportion.measure_sheet(reg_body)), [])

            shutil.copy2("preset_art/winter-30/body/muscle.png", root / "body" / "final.png")
            (root / "head").mkdir()
            shutil.copy2("preset_art/winter-30/head/finish.png", root / "head" / "final.png")
            out_glb = root / "head" / model3d.MODEL_NAME
            audit = asyncio.run(
                model3d.build(
                    root / "body" / "final.png",
                    root / "head" / "final.png",
                    out_glb,
                    character_spec=sp,
                    name="测试角色",
                    run_ai_review=False,
                )
            )
            self.assertTrue(out_glb.is_file())
            self.assertEqual(audit["rig"]["bones"], 17)
            self.assertGreater(audit["rig"]["quads"], 50000)

            raw = out_glb.read_bytes()
            doc, _ = rigging.unpack(raw)
            self.assertIn("samplers", doc)
            self.assertTrue(rigging.quad_obj(raw).startswith(b"#"))

    async def test_paired_workflow_shares_rig3d_and_completes_without_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = 0

            async def fake_draw(s):
                nonlocal counter
                counter += 1
                # Write dummy rig3d folder on body Stage 0 to verify prepare_paired_head copies it
                rig_dir = Path(s["dir"]) / "rig3d"
                rig_dir.mkdir(parents=True, exist_ok=True)
                (rig_dir / "rig_meta.json").write_text('{"ok": true}')
                (rig_dir / "rig_base.glb").write_bytes(b"glTFmock")
                return png(counter)

            with (
                patch.object(engine, "RUNS", root),
                patch.object(desktop, "RUNS", root),
                patch.multiple(
                    engine,
                    generate=fake_draw,
                    evaluate=AsyncMock(return_value=rating(93)),
                    parse_brief=AsyncMock(return_value={"gender": "female", "age": 24}),
                    blind_review=AsyncMock(return_value={"note": "风格一致"}),
                ),
            ):
                body_id = engine.create(
                    "24岁冷冽领航员，修长脸型，冰蓝眼眸",
                    name="星汐",
                    paired=True,
                )
                body_res = await engine.run(body_id)
                self.assertEqual(body_res["status"], "done")
                head_id = engine.prepare_paired_head(body_res)
                self.assertTrue((root / head_id / "rig3d" / "rig_base.glb").is_file())
                self.assertTrue((root / head_id / "identity.png").is_file())

                head_res = await engine.run(head_id)
                self.assertEqual(head_res["status"], "done")
                self.assertTrue((root / head_id / "final.png").is_file())

                slices_zip = engine.slice_turnaround(head_id)
                self.assertGreater(len(slices_zip), 100)

    async def test_desktop_config_prompt_defaults_and_knowledge_rpc(self):
        cfg = desktop.config()
        self.assertIn("body", cfg["pipelines"])
        self.assertIn("head", cfg["pipelines"])
        lib = desktop.knowledge_library()
        self.assertEqual(len(lib["atlas"]), 8)
        hint = await desktop.dispatch(
            "prompt_defaults", {"brief": "27岁成年女性，日系动画三渲二，八头身"}
        )
        self.assertEqual(hint["style"], "jp_anime")
        self.assertEqual(hint["head_count"], "8")


if __name__ == "__main__":
    unittest.main()
