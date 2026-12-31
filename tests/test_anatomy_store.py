import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anatomy_atlas as atlas
import anatomy_review as review
import anatomy_store as store
import model_flow
import prompt_archive
import sculpt_agents


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_portable_copy_matches_sources(self):
        path = self.root / "local atlas.db"
        store.build(path)
        self.assertEqual(store.retrieve(store.REGIONS, path), atlas.CARDS)
        self.assertEqual(store.catalogue(path), atlas.STUDIES)
        self.assertEqual(list(store.retrieve(["hands", "eyes"], path)), ["hands", "eyes"])
        with self.assertRaises(ValueError):
            store.retrieve(["other"], path)
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA user_version=99")
        db.close()
        with self.assertRaises(ValueError):
            store.retrieve(["hands"], path)

    def test_incomplete_card_is_rejected(self):
        card = self.root / "eyes.md"
        text = (store.ROOT / "knowledge/anatomy/eyes.md").read_text()
        for modified in [text.replace("https://", "http://"), text.replace("## 造型", "## 结构")]:
            card.write_text(modified)
            with self.assertRaises(ValueError):
                store.read_card(card)

    def test_role_filters_and_recorded_version(self):
        eye = atlas.CARDS["eyes"]
        blind = atlas.study(["eyes"], "blind")
        self.assertIn(eye["structure"], blind)
        for field in ["ideal", "audit", "repair"]:
            self.assertNotIn(eye[field], blind)
        self.assertNotIn(eye["structure"], atlas.study(["eyes"], "repair"))
        self.assertNotIn("atlas/eyes", atlas.study(["hands"], "specialist"))
        with (
            prompt_archive.recording(self.root, "盲审"),
            prompt_archive.request("judge", "盲审", blind, [], {}),
        ):
            pass
        self.assertEqual(prompt_archive.records(self.root)[0]["knowledge"], ["eyes@" + eye["digest"][:12]])

    def test_repair_has_only_rejected_regions(self):
        job = {
            "specialists": {key: {"approved": key != "ears"} for key in atlas.ATLAS},
            "vision": {"approved": True},
            "panels": atlas.PANELS,
            "fit": {},
            "attempts": [{"fit": {}}],
            "geometry": {},
            "body": "reference body",
            "head": "reference head",
        }
        with patch.object(sculpt_agents, "propose", return_value={}) as proposer:
            asyncio.run(sculpt_agents.repair(job))
        role, prompt, images, keys, _ = proposer.await_args.args
        self.assertEqual(role, "repair")
        self.assertEqual(keys, set(review.CONTROLS["ears"]))
        self.assertIn(atlas.CARDS["ears"]["repair"], prompt)
        self.assertNotIn("atlas/eyes@", prompt)
        self.assertNotIn("iris_height", prompt)
        self.assertNotIn("palm_turn", prompt)
        self.assertEqual(images[:-1], ["reference body", "reference head", "body", "head", "ears"])
        self.assertEqual(images[-1].name, "fault-ears.png")

        job["vision"] = {"approved": False, "adjustments": {"chin": 0.95, "lips": 1.04}}
        with patch.object(sculpt_agents, "propose", return_value={}) as proposer:
            asyncio.run(sculpt_agents.repair(job))
        _, prompt, images, keys, _ = proposer.await_args.args
        self.assertIn("atlas/contour@", prompt)
        self.assertIn('"disputed": {"mouth"', prompt)
        self.assertIn("lower", images)
        self.assertTrue({"shoulder", "seam", "lip_pad", "lip_cleft"} <= keys)
        self.assertIn("trunk", images)
        self.assertIn("chin", keys)
        self.assertNotIn("brow", keys)
        self.assertNotIn("palm_turn", keys)

        # When the general reviewer sees a defect that a specialist missed,
        # include the corresponding close-up and controls without opening all regions.
        job["specialists"]["ears"]["approved"] = True
        for issue, region, key, unrelated in (
            ("拇指方向与原稿相反", "hands", "palm_turn", "eyes"),
            ("虹膜下缘变形", "eyes", "iris_height", "hands"),
        ):
            job["vision"] = {"approved": False, "issues": [issue], "adjustments": {}}
            with self.subTest(issue=issue), patch.object(sculpt_agents, "propose", return_value={}) as proposer:
                asyncio.run(sculpt_agents.repair(job))
                _, _, images, keys, _ = proposer.await_args.args
                self.assertIn(key, keys)
                self.assertIn(region, images)
                self.assertTrue(keys.isdisjoint(review.CONTROLS[unrelated]))
                self.assertNotIn(unrelated, images)

    def test_specialist_and_repair_share_discrete_modes_only_in_their_region(self):
        for region, key, factor, other in (
            ("hands", "palm_turn", "thumb", "strap_mode"),
            ("trunk", "strap_mode", "hem_back", "palm_turn"),
        ):
            controls = review.CONTROLS[region]
            data = dict(scores=dict.fromkeys(review.RUBRICS[region], 80), blocking=False,
                        evidence="正面与定稿不同", advice="核对方向")
            plan = dict(design="调整方向", preserve="保留原比例")
            for value in (0.7, 1, 1.3):
                edits = {key: value, factor: 0.95}
                self.assertEqual(review.grade(region, dict(data, adjustments=edits))["adjustments"], edits)
                sculpt_agents.validate(dict(plan, adjustments=edits), controls, 0.3)
            for edits in ({key: True}, {key: 0.85}, {key: 1.25}, {key: "1"}, {other: 0.7}):
                with self.subTest(region=region, edits=edits):
                    with self.assertRaises(ValueError):
                        review.grade(region, dict(data, adjustments=edits))
                    with self.assertRaises(ValueError):
                        sculpt_agents.validate(dict(plan, adjustments=edits), controls, 0.3)
            # An illegal mode should trigger a corrected proposal, never a silent reset.
            for owner, record, request in (
                (review, data, review.specialist(region, "reference", "panel", "detail", {}, {})),
                (sculpt_agents, plan, sculpt_agents.propose("repair", "", [], controls, 0.3)),
            ):
                replies = [(json.dumps(dict(record, adjustments={key: v})), None) for v in (0.85, 0.7)]
                with patch.object(owner.Client, "call", side_effect=replies) as call:
                    self.assertEqual(asyncio.run(request)["adjustments"], {key: 0.7})
                    self.assertEqual(call.await_count, 2)
                    prompt = call.await_args.args[0]
                    self.assertIn(key, prompt)
                    self.assertIn("1 表示恢复自动识别", prompt)
                    self.assertNotIn(other, prompt)

    def test_visual_reference_routing(self):
        from PIL import Image

        import desktop

        self.assertGreaterEqual(len(atlas.STUDIES), 24)
        for region in atlas.ATLAS:
            images = ["target.png"]
            prompt = atlas.examples([region], images, "specialist")
            self.assertEqual(images[0], "target.png")
            self.assertEqual(len(images), 4)
            for index, kind in enumerate(["艺术解剖", "雕塑案例", "错误案例"], 1):
                path = images[index]
                self.assertIn(f"图{index + 1} [{kind} · {path.name}]", prompt)
                self.assertEqual(desktop.image_path("study/" + path.name), path)
                self.assertTrue(
                    any(region in row["regions"] and path.name == row["file"] for row in atlas.STUDIES)
                )
                with Image.open(path) as img:
                    img.verify()
        with self.assertRaises(ValueError):
            desktop.image_path("study/../presets.json")

    def test_bad_image_is_rejected(self):
        row = atlas.STUDIES[0]
        (self.root / "studies").mkdir()
        (self.root / "studies" / row["file"]).write_bytes(b"broken")
        (self.root / "studies.json").write_text(json.dumps([row]))
        with self.assertRaisesRegex(ValueError, "图例文件"):
            store.read_studies(self.root)

    def test_style_match_and_parameters(self):
        self.assertEqual(atlas.reference("figure_25d"), ("", []))
        name, images = atlas.reference("jp_anime")
        self.assertEqual(name, "晴芽")
        self.assertTrue(all(p.is_file() for p in images))
        self.assertEqual(set(model_flow.BOUNDS), set(sculpt_agents.CONTROL_MAP))
