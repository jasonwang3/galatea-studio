"""Exercise the same versioned readings in Markdown, the bundle, prompts and logs."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import agents
import anatomy_atlas
import anatomy_review
import anatomy_store
import artist
import bridge
import desktop
import limb_director
import model_flow
import motion_vision
import node_knowledge as knowledge
import prompt_archive
import sculpt_agents


class NodeKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_catalogue_is_independent_of_source_files_and_runs(self):
        path = self.folder / "知识 库.db"
        anatomy_store.build(path)
        with patch.object(anatomy_store, "ROOT", self.folder):
            self.assertEqual(anatomy_store.lessons(path), knowledge.LESSONS)
        library = asyncio.run(desktop.dispatch("knowledge", {}))
        self.assertEqual(set(library), {"lessons", "atlas"})
        entries = {r["key"]: r for r in library["lessons"]}
        self.assertEqual(list(entries), list(knowledge.LESSONS))
        self.assertEqual({k.split(".")[0] for k in entries}, set(anatomy_store.SUBJECTS))
        self.assertEqual(len({r["subject"] for r in entries.values()}), 8)
        self.assertIn("动作审核 · 膝窝", entries["muscles.knee"]["nodes"])
        self.assertIn("整体造型审核", entries["texturing.projection"]["nodes"])
        self.assertTrue(all(r["sources"] and r["summary"] and r["detail"] for r in entries.values()))

    def test_version_covers_the_local_bibliography_and_validation_rejects_partial_notes(self):
        page = self.folder / "topic.md"
        first = "## one 甲\n\n摘要\n\n原理和应用\n\n### 来源\n\n- [教材](https://example.org/1)"
        source = "# 学科\n\n" + first + "\n\n" + first.replace("one", "two")
        page.write_text(source)
        original = anatomy_store.read_subject(page)
        page.write_text(source.replace(".org/1", ".org/2", 1))
        updated = anatomy_store.read_subject(page)
        self.assertNotEqual(original["topic.one"]["version"], updated["topic.one"]["version"])
        self.assertEqual(original["topic.two"], updated["topic.two"])
        for malformed in (
            source.replace("two", "one"),
            source.replace("原理和应用", ""),
            source.replace("https:", "http:"),
            source.replace("摘要", "甲\n乙"),
            source.replace("### 来源", "### 书目"),
        ):
            page.write_text(malformed)
            with self.assertRaises(ValueError):
                anatomy_store.read_subject(page)

    def test_all_stages_are_scoped_for_both_artist_and_director(self):
        for target, stages in artist.PIPELINES.items():
            for mode in ("full", "direct", "expression"):
                for i, stage in enumerate(stages):
                    for purpose in ("draw", "review"):
                        s = {"target": target, "mode": mode, "i": i}
                        text = artist.structure_reference(s, purpose)
                        self.assertIn("[study/", text)
                        self.assertNotIn("https://", text)
                        if mode == "expression":
                            self.assertIn("expression.coding@", text)
                            self.assertIn("expression.limits@", text)
                            self.assertNotIn("muscles.trunk@", text)
                        elif mode == "full" and not stage["render"]:
                            self.assertIn("[atlas/", text)
                            for forbidden in (
                                "[study/muscles.",
                                "anime.color@",
                                "expression.gaze@",
                                "texturing.",
                            ):
                                self.assertNotIn(forbidden, text)
                        elif target == "body":
                            self.assertEqual(
                                "muscles.trunk@" in text, mode == "direct" or stage["id"] == "muscle"
                            )
                        elif mode == "full" and stage["id"] == "skin":
                            self.assertNotIn("expression.gaze@", text)
                        elif mode == "full" and stage["id"] == "eyes":
                            self.assertIn("expression.gaze@", text)
                            self.assertNotIn("anime.ink@", text)

    def test_blind_inputs_only_contain_general_structure_and_log_versions(self):
        image = self.folder / "candidate"
        image.write_bytes(b"test")
        reply = ('{"note":"观察","surface_issues":[]}', None)
        with (
            prompt_archive.recording(self.folder, "盲审"),
            patch.object(bridge.Client, "_send_request", return_value=reply),
        ):
            for target in artist.PIPELINES:
                for kind in ("shape", "render", "both"):
                    s = {"target": target, "brief": "保密设定", "spec": {"style": "保密画风"}}
                    asyncio.run(agents.blind_review(s, image, None, kind))
                    row = prompt_archive.records(self.folder)[0]
                    prompt = row["prompt"]
                    self.assertNotIn("保密", prompt)
                    self.assertNotIn("https://", prompt)
                    self.assertNotIn("工坊复核", prompt)
                    keys = knowledge.BLIND["render" if kind == "render" else target]
                    expected = [key + "@" + knowledge.LESSONS[key]["version"] for key in keys]
                    self.assertEqual([ref for ref in row["knowledge"] if "." in ref], expected)
                    self.assertTrue(all(k.startswith(("skeleton.", "anatomy.")) for k in keys))
                    for key in keys:
                        self.assertIn(knowledge.LESSONS[key]["summary"], prompt)
                        self.assertNotIn(knowledge.LESSONS[key]["detail"], prompt)
                    if kind != "render":
                        self.assertTrue(
                            any(
                                ref.startswith("eyes@" if target == "head" else "feet@")
                                for ref in row["knowledge"]
                            )
                        )

    def test_regional_repair_and_motion_routing(self):
        self.assertEqual(set(knowledge.REGIONAL), set(anatomy_atlas.ATLAS))
        self.assertEqual(set(knowledge.MOTION), set(limb_director.TITLES))
        for region in anatomy_atlas.ATLAS:
            self.assertTrue(knowledge.reading(knowledge.REGIONAL[region]))
        for region in limb_director.TITLES:
            self.assertTrue(knowledge.motion([region]))
        local = knowledge.repair(["ears"], False)
        self.assertIn("sculpture.repair@", local)
        self.assertIn("texturing.baking@", local)
        self.assertNotIn("expression.gaze@", local)
        self.assertNotIn("texturing.uv@", local)
        self.assertIn("texturing.uv@", knowledge.repair([], True))
        self.assertEqual(knowledge.motion(["knee", "patella"]).count("muscles.knee@"), 1)

    def test_planning_diversity_and_3d_calls_include_their_readings(self):
        job = {"style": "figure_25d", "guide": SimpleNamespace(summary={}), "body": "b", "head": "h"}
        with patch.object(bridge.Client, "call", side_effect=TimeoutError) as call:

            def check(coro, readings):
                with self.assertRaises(TimeoutError):
                    asyncio.run(coro)
                self.assertIn(knowledge.reading(readings), call.await_args.args[0])

            check(agents.parse_brief({"brief": "练习"}), knowledge.PLANNER)
            check(agents.diversity_review({}, "a", [("对照", "b")]), knowledge.DIVERSITY)
            check(sculpt_agents.design(job), knowledge.SCULPT)
            check(model_flow.review("b", "h", [], None), knowledge.OVERALL)
            for region, topics in knowledge.REGIONAL.items():
                check(anatomy_review.specialist(region, "reference", "panel", "detail", {}, None), topics)

    def test_legacy_calls_remain_historical_when_opening_the_new_library(self):
        data = {"dir": self.folder, "events": [{"file": "old.png", "prompt": "当年的原文"}]}
        with patch.object(desktop, "get", return_value=data):
            history = asyncio.run(desktop.dispatch("prompt_history", {"id": "old"}))
        self.assertTrue(history["lessons"])
        self.assertEqual(history["rows"][0]["prompt"], "当年的原文")
        self.assertNotIn("knowledge", history["rows"][0])

    def test_motion_judge_and_repair_requests_use_real_task_keys(self):
        from PIL import Image
        image = self.folder / "knee.png"
        Image.new("RGB",(1417,3192),"white").save(image)
        vote = {"score": 80, "observations": ["一", "二", "三", "四"], "issue": "折痕", "strokes": {}}
        plan = {"knee": {"reason": "保留", "edits": {}}}
        with patch.object(
            bridge.Client, "call", side_effect=[(json.dumps(vote), None), (json.dumps(plan), None)]
        ) as call:
            report = asyncio.run(motion_vision.judge("knee", "抬膝", image))
            self.assertEqual(len(call.await_args.args[1]),4)
            self.assertEqual(call.await_args.args[1][0],image)
            asyncio.run(
                motion_vision.plan_repairs(
                    self.folder, "抬膝", "复核", {"knee": report}, {"knee": {"allowed": {}}}, [], {}, [], {}
                )
            )
        for request in call.await_args_list:
            self.assertIn("muscles.knee@", request.args[0])
            self.assertNotIn("muscles.shoulder@", request.args[0])
