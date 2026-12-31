import asyncio
import base64
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

import artist
import bridge
import cli
import engine
import agents
import proportion
import desktop
import spec as specmod


def png(n=0, wh=(180, 120)):
    stream = io.BytesIO()
    im = Image.new("RGB", wh, (220, 222, 220))
    # Draw 3 distinct vertical columns so valley-based slicer can verify non-trivial figures
    for col_x in (30, 82, 134):
        if col_x + 16 < wh[0] and wh[1] > 30:
            for x in range(col_x, col_x + 14):
                for y in range(15, wh[1] - 15):
                    im.putpixel((x, y), (40 + (n * 9) % 180, 95, 120))
    im.save(stream, format="PNG")
    return stream.getvalue()


def rating(score, fatal=False, scores=None):
    return {
        "score": score,
        "scores": scores if scores is not None else [score] * 5,
        "note": "审图依据",
        "fix": "加强三角肌外缘与腹外斜肌马甲线转折",
        "fatal": ["裁切"] if fatal else [],
    }


class Workflow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        for module in [engine, desktop]:
            p = patch.object(module, "RUNS", self.d)
            p.start()
            self.addCleanup(p.stop)
        styles_file = patch.object(specmod, "USER_STYLES", self.d / "user_styles.json")
        styles_file.start()
        self.addCleanup(styles_file.stop)
        # Flow fixtures are 180x120 colour bars, not three-view character sheets.
        register = patch.object(desktop.static_review, "preflight", return_value={"views": 3})
        self.register = register.start()
        self.addCleanup(register.stop)
        static = patch.object(desktop.static_review,"run", new_callable=AsyncMock)
        self.static = static.start()
        self.static.return_value = ("failed","找不到明确修法")
        self.addCleanup(static.stop)
        self.draw = AsyncMock(side_effect=[png(i) for i in range(20)])
        self.judge = AsyncMock(return_value=rating(95))
        self.parser = AsyncMock(return_value={})
        self.blind = AsyncMock(return_value={"note": "无明显偏差"})

        async def no_overlap(s, cand, peers):
            return {"similarity": [30] * len(peers), "closest": ""}

        self.diverse = AsyncMock(side_effect=no_overlap)
        stubs = patch.multiple(
            engine,
            generate=self.draw,
            evaluate=self.judge,
            parse_brief=self.parser,
            blind_review=self.blind,
            diversity_review=self.diverse,
        )
        stubs.start()
        self.addCleanup(stubs.stop)

    async def test_prompt_routing_matches_preview_and_freezes_both_fields(self):
        for brief,style,ratio in [
            ("27岁成年女性，日系动画三渲二，八头身","jp_anime","8"),
            ("不要日漫，改用韩系半写实，８．５头身","kr_semireal","8.5"),
            ("国风二游卡通渲染，七点五头身","cn_toon3d","7.5"),
            ("2.5D 手办柔光，九头身","figure_25d","9"),
            ("冷静的成年女性，没有道具","figure_25d","9"),
        ]:
            hint=await desktop.dispatch("prompt_defaults",dict(brief=brief))
            self.assertEqual((hint["style"],hint["head_count"]),(style,ratio))
            request=desktop.Spec(name="画风测试",brief=brief)
            with patch.object(engine,"related_runs",return_value=[]) as peers:
                job=engine.create(brief,spec=request.character())
                peers.assert_called_once_with("body",style,None)
            saved=engine.load(job)["spec"]
            self.assertEqual((saved["style"]["id"],saved["head_count"]),(style,ratio))
        brief="韩系半写实，八头身"
        for raw,pair in [(dict(style="jp_anime"),("jp_anime","8")),
                        (dict(head_count="7.5"),("kr_semireal","7.5"))]:
            spec=specmod.build(raw,brief,1)
            self.assertEqual((spec["style"]["id"],spec["head_count"]),pair)
        with patch.object(specmod,"user_styles",return_value={"local":{"label":"绘本淡彩"}}):
            self.assertEqual(specmod.prompt_defaults("绘本淡彩，不要半写实")["style"],"local")

    async def test_body_three_stages_zero_mask_and_candidate_refinement(self):
        j = engine.create("全身三阶段：25岁健美运动女性，心形脸，上扬杏眼，马甲线")
        self.assertEqual(engine.load(j)["target"], "body")
        calls = []

        async def produce(s):
            imgs = artist.input_images(s)
            # Guarantee ZERO reference/prototype images are ever sent to image_gen
            self.assertFalse(set(imgs) & set(artist.ALL_REFS))
            calls.append((imgs, artist.instructions(s)))
            return png(len(calls), (300, 200))

        self.draw.side_effect = produce
        # 1st attempt gets weighted 93.4 (>=90) BUT bone/body distinctiveness scores[1]=88 (<90 hard gate!)
        # 2nd attempt passes Stage 0; 3rd fails Stage 1 non-fatally (86); 4th passes Stage 1; 5th passes Stage 2
        self.judge.side_effect = [
            rating(93.4, False, [98, 88, 94, 94, 98]),
            rating(93, False, [95, 92, 92, 92, 94]),
            rating(86, False, [92, 88, 84, 82, 80]),
            rating(94),
            rating(95),
        ]
        s = await engine.run(j)
        self.assertEqual(s["status"], "done")
        self.assertEqual(len(s["accepted"]), 3)
        # ALL Stage 0 white-model attempts (initial AND retry) regenerate 100% fresh from prompt ([])!
        self.assertEqual(calls[0][0], [])
        self.assertEqual(calls[1][0], [])
        self.assertIn("【角色规格】", calls[0][1])
        self.assertIn("本阶段不使用风格渲染", calls[0][1])
        self.assertNotIn("本阶段不使用风格渲染", calls[2][1])
        self.assertIn("比例与体型 88 分", calls[1][1])
        self.assertNotIn("加强三角肌外缘", calls[1][1])
        self.assertNotIn("加强三角肌外缘", calls[3][1])
        # Stage 1 (skin) initial locks onto character's own accepted white model (02-clay.png)
        self.assertEqual([p.name for p in calls[2][0]], ["02-clay.png"])
        # Stage 1 non-fatal retry sees both locked white model (02-clay.png) and draft (03-skin.png)
        self.assertEqual([p.name for p in calls[3][0]], ["02-clay.png", "03-skin.png"])
        # Stage 2 (muscle) locks onto accepted Stage 1 (04-skin.png)
        self.assertEqual([p.name for p in calls[4][0]], ["04-skin.png"])
        self.assertTrue((self.d / j / "final.png").is_file())
        on_disk = json.loads((self.d / j / "run.json").read_text())
        self.assertNotIn("dir", on_disk)

    async def test_clay_fold_blocks_even_high_score_and_guides_redraw(self):
        for target in ("body", "head"):
            job = engine.create("白模测试", target=target, retries=1)
            state = engine.load(job)
            self.assertIn("折痕", artist.instructions(state))
            finding = {"surface_issues": ["斜侧面下唇至下巴出现横向硬线"], "note": "折痕"}
            with patch.object(agents.Client, "call", AsyncMock(return_value=(json.dumps(finding), None))):
                reading = await agents.blind_review(state, Path("draft.png"), None, "shape")
            self.blind.return_value = reading
            result = await engine.run(job)
            self.assertEqual(result["status"], "needs-review")
            self.assertEqual(result["accepted"], {})
            self.assertIn("斜侧面下唇", result["events"][1]["prompt"])
            self.assertEqual(result["events"][0]["score"], 95)
            with patch.object(agents.Client, "call", AsyncMock(return_value=('{"note":"ok"}', None))):
                with self.assertRaisesRegex(ValueError, "曲面盲审"):
                    await agents.blind_review(state, Path("draft.png"), None, "shape")

    async def test_artist_and_judge_share_body_stage_requirements(self):
        for gender in ("female", "male"):
            j = engine.create("帆板领航员", spec={
                "style": "cn_toon3d", "gender": gender,
                "traits": {"body_type": "athletic", "brow": "raised"},
                "style_prompt": {"checks": ["保持细描边", "强调腹肌"]},
            })
            s = engine.load(j)
            s.update(pending="draft.png", accepted={"0": "clay.png", "1": "skin.png"})
            for mode, i in (("full", 0), ("full", 1), ("full", 2), ("direct", 2)):
                s.update(mode=mode, i=i, fix="对齐脚底，补画马甲线")
                prompt = artist.instructions(s)
                with patch.object(artist.Client, "call", AsyncMock(return_value=(json.dumps(rating(95)), None))) as call:
                    await artist.evaluate(s)
                judge_prompt = call.await_args.args[0]
                for text in (prompt, judge_prompt):
                    self.assertIn(artist.stage_requirements(s), text)
                    self.assertIn("健美型", text)
                    if i < 2:
                        self.assertIn("禁止因缺少", text)
                        self.assertNotIn("【肌理量级】", text)
                        self.assertNotIn("马甲线", text)
                        self.assertNotIn("腹肌", text)
                    else:
                        self.assertIn(specmod.muscle_text(s["spec"]), text)
                    if i == 0:
                        self.assertNotIn("上挑眉", text)
                    else:
                        self.assertIn("保持细描边", text)
                self.assertIn("对齐脚底", prompt)

    async def test_head_four_stages_and_legacy_compat(self):
        j = engine.create("头部四阶段", target="head")
        prompts = []

        async def produce(s):
            prompts.append((artist.input_images(s), artist.instructions(s)))
            return png(len(prompts), (200, 100))

        self.draw.side_effect = produce
        self.judge.side_effect = [rating(89, True)] + [rating(93)] * 4
        s = await engine.run(j)
        self.assertEqual(s["status"], "done")
        self.assertEqual(len(s["accepted"]), 4)
        # Fatal error on 01-shape.png discards tainted draft and retries clean ([])
        self.assertEqual(prompts[0][0], [])
        self.assertEqual(prompts[1][0], [])
        self.assertEqual([p.name for p in prompts[2][0]], ["02-shape.png"])

        # Simulate legacy run.json without 'target'
        raw = json.loads((self.d / j / "run.json").read_text())
        raw.pop("target", None)
        (self.d / j / "run.json").write_text(json.dumps(raw))
        self.assertEqual(engine.load(j)["target"], "head")

    async def test_manual_refine_accept_and_slices(self):
        j = engine.create("人工介入与切片", target="body")
        s = await engine.run(j)
        self.assertEqual(s["status"], "done")
        self.assertEqual(self.draw.await_count, 3)

        # Manually refine Stage 2 (muscle) with custom artist note without regenerating Stages 0 & 1
        engine.prepare_refine(j, stage=2, fix="加深锁骨窝与小腿腓肠肌外侧阴影")
        s2 = await engine.run(j)
        self.assertEqual(s2["status"], "done")
        self.assertEqual(self.draw.await_count, 4)
        self.assertEqual(s2["accepted"]["2"], "04-muscle.png")

        # Export 3-view slices ZIP
        archive = engine.slice_turnaround(j)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            names = set(zf.namelist())
            self.assertEqual(
                names,
                {
                    "00-turnaround-full.png",
                    "01-front.png",
                    "02-quarter-40deg.png",
                    "03-side-90deg.png",
                },
            )
            with Image.open(io.BytesIO(zf.read("01-front.png"))) as front_im:
                self.assertEqual(front_im.size[1], 120)

        # Manual candidate acceptance on a needs-review run
        k = engine.create("手动采纳", "direct", retries=0, target="body")
        self.judge.return_value = rating(82, True)
        sk = await engine.run(k)
        self.assertEqual(sk["status"], "needs-review")
        accepted = engine.accept_candidate(k, "01-muscle.png")
        self.assertEqual(accepted["status"], "done")
        self.assertTrue((self.d / k / "final.png").is_file())

    async def test_best_earlier_candidate(self):
        j = engine.create("择优", "direct", retries=2)
        self.judge.side_effect = [rating(88), rating(74), rating(98, True)]
        s = await engine.run(j)
        self.assertEqual(s["status"], "done")
        self.assertTrue(s["warnings"])
        self.assertEqual((self.d / j / "final.png").read_bytes(), png(0))

    async def test_cli_scores_follow_accepted_image_on_fallback_and_manual_selection(self):
        async def result(*args):
            with (
                patch("sys.argv", ["cli.py", "--json", *args]),
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
                patch("sys.stderr", new_callable=io.StringIO),
                patch.dict(os.environ),
            ):
                self.assertEqual(await cli.main(), 0)
                return json.loads(stdout.getvalue())["runs"][0]

        marks = [88, 89, 87, 88, 87]
        self.judge.side_effect = [rating(88, scores=marks), rating(87), rating(98, fatal=True)]
        auto = await result("--prompt", "命令行择优", "--mode", "direct", "--target", "head")
        self.assertEqual(Path(auto["final_png"]).read_bytes(), png(0))
        self.assertEqual((auto["score"], auto["scores"]), (88, marks))

        engine.accept_candidate(auto["id"], engine.load(auto["id"])["events"][1]["file"])
        manual = await result("--resume", auto["id"])
        self.assertEqual(Path(manual["final_png"]).read_bytes(), png(1))
        self.assertEqual((manual["score"], manual["scores"]), (87, [87] * 5))

    async def test_hard_failures_never_fall_back_to_high_score(self):
        for mode, scores, reason in (
            ("full", [99, 89, 98, 98, 98], "比例与体型"),
            ("direct", [99, 99, 99, 85, 99], "本阶段完成度"),
            ("direct", [99, 99, 99, 99, 67], "渲染质量"),
        ):
            j = engine.create("单项不足", mode, retries=0)
            self.judge.return_value = rating(96, scores=scores)
            s = await engine.run(j)
            self.assertEqual(s["status"], "needs-review")
            self.assertIn(reason, s["error"])
            self.assertEqual(s["accepted"], {})
            self.assertFalse((self.d / j / "final.png").exists())

    async def test_blocked_drafts_need_review_and_resume_with_issues(self):
        j = engine.create("健美", retries=1, spec={"traits": {"body_type": "athletic"}})
        self.blind.side_effect = [{"hip_pct": 52}, {"body_type": "curvy"}]
        s = await engine.run(j)
        self.assertEqual(s["status"], "needs-review")
        self.assertEqual(s["accepted"], {})
        self.assertEqual(len(s["events"]), 2)
        self.assertIn("腿偏短", s["events"][1]["prompt"])
        self.assertIn("盲审", s["error"])
        with patch.object(desktop, "enqueue"):
            await desktop.control(j, "resume")
        self.assertIn("盲审", engine.load(j)["fix"])
        self.assertNotIn("马甲线", engine.load(j)["fix"])
        self.blind.side_effect = None
        self.assertEqual((await engine.run(j))["status"], "done")

    async def test_only_clean_draft_can_fall_back_and_still_gets_diversity_check(self):
        await engine.run(engine.create("甲", "direct", batch="batch"))
        self.judge.side_effect = [rating(88), rating(98), rating(89)]
        self.diverse.side_effect = [
            {"similarity": [30], "closest": ""},
            {"similarity": [92], "closest": "过于相似"},
            {"similarity": [96, 94], "closest": "过于相似"},
        ]
        j = engine.create("乙", "direct", retries=1, batch="batch")
        s = await engine.run(j)
        self.assertEqual(s["accepted"]["2"], "01-muscle.png")
        self.assertTrue(s["warnings"])
        self.assertIn("差异审查", s["events"][1]["issues"][0])
        k = engine.create("丙", "direct", retries=0, batch="batch")
        blocked = await engine.run(k)
        self.assertEqual(blocked["status"], "needs-review")
        self.assertIn("差异审查", blocked["error"])
        self.assertEqual(engine.accept_candidate(k, "01-muscle.png")["status"], "done")

    async def test_bad_results_stop(self):
        j = engine.create("禁止把原图当成品", "direct", retries=1, target="head")
        self.draw.side_effect = [artist.REFS[-1].read_bytes(), png(2, (100, 100))]
        s = await engine.run(j)
        self.assertEqual(s["status"], "needs-review")
        self.assertFalse((self.d / j / "final.png").exists())
        self.judge.assert_not_awaited()

    async def test_resume_review_no_regeneration(self):
        j = engine.create("断点", "direct")
        self.judge.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await engine.run(j)
        self.assertEqual(engine.load(j)["status"], "paused")
        self.judge.side_effect = None
        self.assertEqual((await engine.run(j))["status"], "done")
        self.draw.assert_awaited_once()

    async def test_review_outage_resumes_without_redrawing_or_skipping_checks(self):
        await engine.run(engine.create("甲", "direct", batch="b"))
        j = engine.create("乙", "direct", retries=0, batch="b")
        self.blind.side_effect = RuntimeError("quota: 盲审")
        with self.assertRaisesRegex(RuntimeError, "盲审"):
            await engine.run(j)
        self.assertEqual(engine.load(j)["pending"], "01-muscle.png")
        self.blind.side_effect = None
        self.diverse.side_effect = RuntimeError("quota: 差异审查")
        with self.assertRaisesRegex(RuntimeError, "差异审查"):
            await engine.run(j)
        s = engine.load(j)
        self.assertEqual(s["checkpoint"], "diversity")
        self.assertEqual(s["accepted"], {})
        self.assertFalse((self.d / j / "final.png").exists())
        self.diverse.side_effect = None
        self.diverse.return_value = {"similarity": [30], "closest": ""}
        self.assertEqual((await engine.run(j))["status"], "done")
        self.assertEqual(self.draw.await_count, 2)
        self.assertEqual(self.blind.await_count, 3)

    async def test_parent_and_lock(self):
        p = engine.create("原图", "direct", target="body")
        with engine.lock(p), self.assertRaises(RuntimeError):
            await engine.run(p)
        await engine.run(p)
        j = (
            await desktop.start(
                desktop.Spec(
                    name="微笑",
                    brief="轻笑",
                    target="body",
                    mode="expression",
                    parent=p,
                )
            )
        )["id"]
        await desktop.jobs[j]
        s = engine.load(j)
        self.assertEqual(s["status"], "done")
        self.assertEqual(artist.source(s).read_bytes(), png(0))
        self.assertNotEqual((self.d / j / "final.png").read_bytes(), png(0))

    async def test_acp_contract(self):
        with patch.dict(
            os.environ, {"OPENAI_API_KEY": "test", "CODEX_API_KEY": "test"}
        ):
            self.assertFalse(set(bridge.env()) & {"OPENAI_API_KEY", "CODEX_API_KEY"})
        client = bridge.Client()
        client.update(
            {
                "sessionUpdate": "tool_call",
                "title": "Image generation",
                "toolCallId": "g",
            }
        )
        client.update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "g",
                "rawOutput": {"result": base64.b64encode(png()).decode()},
            }
        )
        self.assertEqual(client.image, png())

    async def test_no_session_no_api_fallback(self):
        with (
            patch.object(bridge, "logged_in", return_value=False),
            patch.object(asyncio, "create_subprocess_exec") as spawn,
        ):
            with self.assertRaises(PermissionError):
                await bridge.Client().call("render")
            spawn.assert_not_called()

    async def drain_jobs(self):
        while desktop.jobs or desktop.model_jobs or desktop.static_jobs:
            await asyncio.gather(*list(desktop.jobs.values()),*list(desktop.model_jobs.values()),*list(desktop.static_jobs.values()))

    async def test_one_submission_reuses_resolved_character_and_accepted_body(self):
        p = desktop.PRESETS[1]
        self.parser.return_value = {"traits": {"nose": "dot"}}
        result = await desktop.dispatch("start", {
            **desktop.preset_spec(p), "name": "改过的绯夏", "brief": p["brief"],
            "target": "head", "paired": True, "retries": 1, "threshold": 92,
            "style_prompt": {"render": "自定义明暗"},
            "traits": {**p["traits"], "nose": "auto", "bone": "deep"},
        })
        await self.drain_jobs()
        body = engine.load(result["id"])
        head = engine.load(body["head_id"])
        self.assertEqual([body["status"], head["status"]], ["done", "done"])
        self.assertEqual(head["body_id"], body["id"])
        self.assertEqual(head["spec"], body["spec"])
        self.assertEqual(head["spec"]["style"]["render"], "自定义明暗")
        self.assertEqual(head["spec"]["traits"]["nose"], "dot")
        self.assertEqual(head["spec"]["traits"]["bone"], "deep")
        self.assertEqual((head["threshold"], head["retries"]), (92, 1))
        self.parser.assert_awaited_once()
        self.assertEqual(self.draw.await_count, 7)
        self.assertEqual(artist.identity_image(head).read_bytes(), (self.d / body["id"] / "final.png").read_bytes())
        self.assertFalse(body["head_pending"])
        self.assertEqual(desktop.public(body)["body_identity"], head["body_identity"])

    async def test_automatic_model_uses_only_locked_final_pair(self):
        with patch.object(desktop.model_flow,"build",new_callable=AsyncMock) as build:
            job=await desktop.dispatch("start",dict(name="配套",brief="预设",mode="direct",paired=True,
                                                    retries=1, static_rounds=3))
            await self.drain_jobs()
            body=engine.load(job["id"])
            head=engine.load(body["head_id"])
            build.assert_not_awaited()
            self.static.assert_awaited_once()
            args=self.static.await_args
            self.assertEqual(args.args[1:3],tuple(self.d/s["id"]/"final.png" for s in [body,head]))
            self.assertEqual(args.args[3],(head["body_identity"],desktop.accepted_hash(head)))
            self.assertEqual(args.kwargs["limit"], 3)
            self.assertEqual(head["static_rounds"], 3)
            self.assertEqual(head["model_status"], "failed")
            self.assertEqual(head["model_note"], "找不到明确修法")
            self.assertFalse(desktop.public(head)["model_busy"])
            self.assertNotIn("motion",head["model_workflow"]["nodes"])
            desktop.auto_model(head)
            self.assertFalse(desktop.static_jobs)
            self.static.assert_awaited_once()
            self.assertEqual(head["retries"], 1)
            self.assertEqual(head["status"],"done")
            bad=engine.create("另一个角色","direct")
            with self.assertRaises(ValueError):
                await desktop.dispatch("model_start",{"body":bad,"head":head["id"]})
            build.assert_not_awaited()

    async def test_identity_vote_strict_axes_and_negative_evidence(self):
        labels = ["颅顶与脸型","颧颌与颏部","眼型与眼距","鼻唇及侧貌","三视图中的比例和一致性"]
        data = dict(same_identity=True, blocking=False, note="比较",fix="",scores=dict.fromkeys(labels,90))
        self.assertTrue(agents.version_grade(json.dumps(data))["approved"])
        for patch_vote in (dict(scores=[100,100,100,100,74]),dict(same_identity=False),dict(blocking=True)):
            self.assertFalse(agents.version_grade(json.dumps({**data,**patch_vote}))["approved"])
        with self.assertRaises(ValueError):
            agents.version_grade(json.dumps(dict(data,scores={"错误":99})))

    async def test_recovery_cannot_repeat_or_overdraw(self):
        s=dict(retries=2,used=2,creation_rounds=4)
        events=[dict(misrouted={"issues":["差异"]},version_review={"approved":False,"fix":"还原轮廓"})]
        self.assertTrue(engine._can_retry(s, events))
        self.assertFalse(engine._can_retry(dict(s,used=3), events))
        self.assertFalse(engine._can_retry(dict(s,design_reference={"source":"ref"}), events))
        self.assertFalse(engine._can_retry(dict(s,retries=0), events))

    async def test_version_is_positive_identity_gate_without_other_designs(self):
        p=desktop.PRESETS[0]
        spec=dict(desktop.preset_spec(p),name="重绘",brief=p['brief'],paired=True,mode="full",retries=0)
        # Freeze all resolved traits, never the random seed.
        first = await desktop.dispatch("start",spec)
        await self.drain_jobs()
        old=engine.load(first["id"])
        signed = dict(approved=True,scores=[90]*5,fix="",note="同一人")
        with patch.object(engine, "version_review", AsyncMock(return_value=signed)) as check, \
                patch.object(engine, "_diversity_peers",side_effect=AssertionError("重创不应选取其他角色")):
            repeated = await desktop.dispatch("start",spec)
            await self.drain_jobs()
            latest=engine.load(repeated["id"])
            self.assertEqual(latest["status"],"done")
            self.assertEqual(check.await_count,2)
            for job in (latest,engine.load(latest["head_id"])):
                ev=job["events"][0]
                self.assertEqual(ev["identity_audit"]["mode"],"self")
                self.assertEqual(ev["identity_audit"]["selected"],[])
                self.assertNotIn("similar",ev)
            self.assertEqual(latest["events"][0]["version_review"]["source"], old["id"])
            self.assertFalse(engine._same_design(dict(latest,brief="不同设定"),old))
            self.assertFalse(engine._same_design(dict(latest,name="另一个人"),old))
            check.return_value=dict(approved=False,scores=[72]*5,fix="",note="身份不符")
            other = await desktop.dispatch("start",spec)
            await self.drain_jobs()
            self.assertEqual(engine.load(other["id"])["status"],"needs-review")
            self.diverse.assert_not_awaited()

    async def test_first_head_inherits_verified_body_recreation_only(self):
        preset=desktop.PRESETS[0]
        spec=dict(desktop.preset_spec(preset),name="首次配头",brief=preset['brief'],paired=True,mode="full",retries=0)
        first=await desktop.dispatch("start",spec)
        await self.drain_jobs()
        old=engine.load(first["id"])
        engine.persist(engine.load(old["head_id"]),status="needs-review")
        self.judge.return_value=dict(rating(95),same_identity=True)
        signed=dict(approved=True,scores=[92]*5,fix="",note="同一人")
        with patch.object(engine,"version_review",AsyncMock(return_value=signed)) as check, \
                patch.object(engine,"_diversity_peers",side_effect=AssertionError("重创不应选取其他角色")):
            again=await desktop.dispatch("start",spec)
            await self.drain_jobs()
            body=engine.load(again["id"])
            head=engine.load(body["head_id"])
            self.assertEqual(head["status"],"done",head["error"])
            check.assert_awaited_once()
            ev=head["events"][0]
            self.assertEqual(ev["identity_audit"],dict(mode="self",selected=[],excluded=[],
                reference=body["id"],body=dict(source=body["id"],sha256=head["body_identity"],historical=old["id"])))
            with self.assertRaises(ValueError):
                engine._body_version(head,dict(ev,same_identity=False))
            (Path(head["dir"])/"identity.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                engine._body_version(head,ev)

    async def test_misrouted_duplicate_can_be_reaudited_without_reset(self):
        p=desktop.PRESETS[0]
        spec=dict(desktop.preset_spec(p),name="同角色",brief=p['brief'],paired=True,mode="full",retries=0)
        first = await desktop.dispatch("start",spec)
        await self.drain_jobs()
        with patch.object(engine, "_same_design", return_value=False):
            self.diverse.side_effect = None
            self.diverse.return_value = {"similarity":[93],"closest":"脸型接近"}
            repeat = await desktop.dispatch("start",spec)
            await self.drain_jobs()
        a=engine.load(repeat["id"])
        self.assertTrue(engine.version_conflict(a))
        signed = dict(approved=True,scores=[90]*5,fix="",note="同一人")
        with patch.object(engine, "version_review", AsyncMock(return_value=signed)):
            await desktop.control(a["id"],"resume")
            await self.drain_jobs()
        b=engine.load(a["id"])
        self.assertEqual(b["status"],"done")
        self.assertEqual(len(b["events"]),3)
        self.assertEqual(b["used"],a["used"])
        self.assertEqual(b["events"][0]["misrouted"]["similar"]["similarity"],[93])
        self.assertEqual(b["events"][0]["version_review"]["source"],first["id"])

    async def test_registration_rejection_preserves_static_budget(self):
        from recognition import SheetIssue
        self.register.side_effect = [{"views":3}, SheetIssue("颏线断开"), {"views":3}]
        job = await desktop.dispatch("start", dict(name="新角色",brief="配套",paired=True,mode="direct"))
        await self.drain_jobs()
        body = engine.load(job["id"])
        head = engine.load(body["head_id"])
        self.assertEqual(head["used"], 1)
        self.assertFalse(head["events"][0]["preflight"]["passed"])
        self.assertIn("颏线断开",head["events"][1]["prompt"])
        self.assertTrue(head["events"][1]["preflight"]["passed"])
        self.assertEqual(self.static.await_args.kwargs["limit"], 4)
        self.assertEqual(self.draw.await_count, 3)

    async def test_pair_never_repeats_same_diagnosis_or_accepts_low_score(self):
        from recognition import SheetIssue
        self.register.side_effect = SheetIssue("颏线断开")
        job = await desktop.dispatch("start", dict(name="测试",brief="配套",paired=True,mode="direct",retries=5))
        await self.drain_jobs()
        body = engine.load(job["id"])
        self.assertEqual(body["status"], "needs-review")
        self.assertIn("重复", body["error"])
        self.assertEqual(body["used"], 1)
        self.register.side_effect = None
        self.judge.return_value = dict(rating(89),fix="无")
        job = await desktop.dispatch("start", dict(name="测试",brief="配套",paired=True,mode="direct",retries=5))
        await self.drain_jobs()
        body = engine.load(job["id"])
        self.assertEqual(body["status"], "needs-review")
        self.assertEqual(body["used"], 0)
        self.static.assert_not_awaited()

    async def test_custom_pair_drawing_cap(self):
        from recognition import SheetIssue
        self.register.side_effect = [SheetIssue("全身1"),SheetIssue("全身2"),{},SheetIssue("头部1"),{}]
        job = await desktop.dispatch("start", dict(name="测试",brief="配套",paired=True,mode="direct",retries=3))
        await self.drain_jobs()
        body = engine.load(job["id"])
        head = engine.load(body["head_id"])
        self.assertEqual((body["used"], head["used"]), (2, 1))
        self.assertEqual(self.static.await_args.kwargs["limit"], 4)
        self.assertFalse(engine._can_retry(head, []))

    async def test_local_eye_then_new_ear_veto_requires_a_second_reading(self):
        def observe(job, *args):
            if job["target"] != "head" or job["i"]:
                return {"note": "正常"}
            issues = [["正面下睑台阶"], ["斜侧耳屏结构模糊"], []]
            return {"surface_issues": issues[job["used"]], "note": "白模曲面"}

        self.blind.side_effect = observe
        self.judge.return_value = dict(rating(95), fix="无")
        verdict = {"耳廓": dict(both=True, view="斜侧", evidence="耳屏与耳甲前缘融合")}
        frames = [(36, 18, 56), (93, 18, 56), (140, 18, 56)]
        with patch.object(engine.sheet_guard, "frames", return_value=frames), \
             patch.object(engine, "verify_regions", AsyncMock(return_value={"R1":dict(status="both",view="斜侧",owner="耳廓",landmark="耳屏",box=[580,400,730,600],evidence=verdict["耳廓"]["evidence"])})) as verify:
            job = await desktop.dispatch("start", dict(name="测试", brief="配套", paired=True))
            await self.drain_jobs()
        body = engine.load(job["id"])
        head = engine.load(body["head_id"])
        self.assertEqual(head["status"], "done", head.get("error"))
        verify.assert_awaited_once()
        first, second, third = head["events"][:3]
        self.assertEqual(second["local_edit"]["sha256"], first["hash"])
        self.assertEqual(second["local_edit"]["zones"], ["眼睑"])
        self.assertEqual(second["region_verification"], verdict)
        self.assertEqual(third["local_edit"]["sha256"], second["hash"])
        self.assertEqual(third["local_edit"]["zones"], ["耳廓"])
        self.assertIn("耳屏与耳甲前缘融合", third["prompt"])
        self.assertNotIn("独立重绘高清头部", third["prompt"])
        self.assertEqual(head["used"], 2)
        self.assertEqual(self.static.await_args.kwargs["limit"], 4)

    async def test_default_pair_spends_four_redraws_then_starts_all_static_rounds(self):
        from recognition import SheetIssue
        self.register.side_effect = [SheetIssue("全身1"), SheetIssue("全身2"), {},
                                     SheetIssue("头部1"), SheetIssue("头部2"), {}]
        job = await desktop.dispatch("start", dict(name="测试", brief="配套", paired=True, mode="direct"))
        await self.drain_jobs()
        body = engine.load(job["id"])
        head = engine.load(body["head_id"])
        self.assertEqual((body["used"], head["body_repairs"], head["used"]), (2, 2, 2))
        self.assertNotIn("creation_rounds", head)
        self.assertEqual(head["drawing_limit"], 4)
        self.assertEqual(engine.drawing_left(head), 0)
        self.assertEqual(self.static.await_args.kwargs["limit"], 4)

    async def test_body_can_exhaust_drawing_limit_and_legacy_reserves_first_build(self):
        from recognition import SheetIssue
        self.register.side_effect = [SheetIssue("全身1"), {}, SheetIssue("头部1")]
        job = await desktop.dispatch("start", dict(name="测试", brief="配套", paired=True, mode="direct", retries=1))
        await self.drain_jobs()
        body = engine.load(job["id"])
        head = engine.load(body["head_id"])
        self.assertEqual(head["status"], "needs-review")
        self.assertEqual(engine.drawing_left(head), 0)
        self.static.assert_not_awaited()
        with self.assertRaisesRegex(ValueError, "无剩余"):
            await desktop.dispatch("resume", {"id": head["id"]})
        legacy = dict(creation_rounds=4, body_repairs=2, used=1, retries=5)
        self.assertEqual(engine.drawing_left(legacy), 0)
        self.assertFalse(engine._can_retry(legacy, []))

    async def test_static_limits_default_and_validation(self):
        self.assertEqual(desktop.Spec(name="n",brief="b").static_rounds, 4)
        for bad in (True, 0, 1.5, 5):
            with self.assertRaises(ValueError):
                desktop.Spec(name="n",brief="b",static_rounds=bad)

    async def test_paired_waits_for_manual_selection_and_checks_identity(self):
        self.judge.side_effect = [rating(96, fatal=True), rating(95)]
        job = await desktop.dispatch("start", dict(name="甲", brief="设定", mode="direct", retries=0, paired=True))
        await self.drain_jobs()
        body = engine.load(job["id"])
        self.assertEqual(body["status"], "needs-review")
        self.assertFalse((self.d / body["head_id"]).exists())
        await desktop.accept_file(body["id"], desktop.AcceptSpec(file=body["events"][0]["file"]))
        await self.drain_jobs()
        head = engine.load(body["head_id"])
        self.assertEqual(head["status"], "done")
        self.assertEqual(self.draw.await_count, 2)
        head["pending"] = head["events"][0]["file"]
        for same in (True, False, None):
            result = dict(rating(99), same_identity=same)
            with patch.object(artist.Client, "call", AsyncMock(return_value=(json.dumps(result), None))) as call:
                if same is None:
                    with self.assertRaises(ValueError):
                        await artist.evaluate(head)
                    continue
                report = await artist.evaluate(head)
                self.assertEqual(call.await_args.args[1][-1], artist.identity_image(head))
                self.assertEqual(bool(engine.hard_failures(head, report)), not same)

    async def test_handoff_recovery_and_head_pause_do_not_redraw_body(self):
        body_id = engine.create("断点", "direct", paired=True)
        body = await engine.run(body_id)
        self.assertEqual(desktop.public(body)["status"], "paused")
        started = asyncio.Event()

        async def wait_for_pause(job):
            self.assertEqual(job["target"], "head")
            started.set()
            await asyncio.Event().wait()

        self.draw.side_effect = wait_for_pause
        await desktop.control(body_id, "resume")
        await asyncio.wait_for(started.wait(), 3)
        await desktop.control(body["head_id"], "pause")
        self.assertEqual(engine.load(body["head_id"])["status"], "paused")
        self.draw.side_effect = [png(10)]
        await desktop.control(body["head_id"], "resume")
        await self.drain_jobs()
        self.assertEqual(engine.load(body["head_id"])["status"], "done")
        self.assertEqual([c.args[0]["target"] for c in self.draw.await_args_list], ["body", "head", "head"])
        self.assertEqual(len(await desktop.listing()), 2)

    async def test_desktop_batch_images_and_exports(self):
        call = desktop.dispatch
        ids = (await call("demo", {"target": "body"}))["ids"]
        self.assertEqual(len(ids), 3)
        await asyncio.gather(*list(desktop.jobs.values()))
        runs = await call("list", {})
        self.assertEqual(len(runs), 3)
        for s in runs:
            self.assertEqual(s["target"], "body")
            self.assertEqual(s["status"], "done")
            self.assertEqual(len(s["accepted"]), 3)
            self.assertNotIn("dir", s)
            key = f"{s['id']}/final.png"
            path = Path(await call("image", {"key": key}))
            self.assertEqual(path, self.d / s["id"] / "final.png")
            with self.assertRaises(ValueError):
                await call("image", {"key": f"{s['id']}/run.json"})
        self.assertTrue(Path(await call("image", {"key": "sample/body/2"})).is_file())
        with patch.object(Path, "home", return_value=self.d):
            payload = {"key": key, "title": "../角色"}
            image = await call("export", payload)
            repeat = await call("export", payload)
            self.assertNotEqual(image, repeat)
            self.assertEqual((self.d / "Downloads" / image).read_bytes(), path.read_bytes())
            archive = await call("export", dict(payload, slices=True))
            with zipfile.ZipFile(self.d / "Downloads" / archive) as zf:
                self.assertIn("01-front.png", zf.namelist())
        await call("delete", {"id": runs[0]["id"]})
        self.assertEqual(len(await call("list", {})), 2)

    async def test_desktop_pipe_handles_errors_and_pauses_on_eof(self):
        started = asyncio.Event()

        async def block(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        self.draw.side_effect = block
        job = await desktop.dispatch("start", {"name": "本地", "brief": "测试"})
        await asyncio.wait_for(started.wait(), 5)
        reader = io.StringIO('{"action":"image","data":{"key":"../secret.png"}}\n{"action":"list"}\n')
        writer = io.StringIO()
        await desktop.serve(reader, writer)
        error, listing = map(json.loads, writer.getvalue().splitlines())
        self.assertIn("error", error)
        self.assertEqual(listing["result"][0]["id"], job["id"])
        self.assertFalse(desktop.jobs)
        self.assertEqual(engine.load(job["id"])["status"], "paused")

    async def test_preset_faces_and_bones_in_both_workflows(self):
        presets = desktop.PRESETS
        for key in ("bone", "face_shape", "eye_shape"):
            self.assertEqual(len({p["traits"][key] for p in presets}), len(presets))
        artwork = set()
        for p in presets:
            spec = specmod.build(desktop.preset_spec(p), p["brief"], 42)
            self.assertEqual(spec["traits"], p["traits"])
            for target in ("head", "body"):
                for i in range(len(artist.PIPELINES[target])):
                    path = desktop.image_path(f"preset/{p['id']}/{target}/{i}")
                    with Image.open(path) as im:
                        self.assertEqual(im.format, "PNG")
                        im.verify()
                    artwork.add(engine.sha256(path.read_bytes()).hexdigest())
                for render in (False, True):
                    prompt = specmod.directive(spec, target, render=render)
                    for key in ("bone", "face_shape", "eye_shape"):
                        self.assertIn(specmod.trait_text(spec, key), prompt)
            del spec["traits"]["bone"]
            self.assertTrue(specmod.summary(spec))
            self.assertNotIn("【骨相】", specmod.directive(spec, "head"))
        self.assertEqual(len(artwork), len(presets) * 7)
        for key in ("preset/progression.jpg", "preset/../head/3", "preset/spring-18/head/4"):
            with self.assertRaises(ValueError):
                desktop.image_path(key)

    async def test_preset_identity_links_every_head_stage_and_direct_mode(self):
        with patch.object(desktop, "enqueue", side_effect=lambda job_id: job_id):
            ids = (await desktop.demo("head"))["ids"]
            for job_id, p in zip(ids, desktop.PRESETS, strict=True):
                job = engine.load(job_id)
                identity = Path(job["dir"]) / "identity.png"
                self.assertEqual(identity.read_bytes(), artist.preset_body(p["id"]).read_bytes())
                self.assertEqual(artist.input_images(job), [identity])
                for i in range(4):
                    job.update(i=i, pending=f"{i}.png")
                    self.assertEqual(artist.input_images(job)[-1], identity)
                    self.assertIn("全身定稿", artist.instructions(job))
                    if i:
                        self.assertEqual(artist.input_images(job)[0].name, f"{i-1}.png")
                    with patch.object(artist.Client, "call", AsyncMock(return_value=(json.dumps(rating(95)), None))) as call:
                        await artist.evaluate(job)
                    self.assertEqual(call.await_args.args[1][-1], identity)
                    job["accepted"][str(i)] = job["pending"]
                self.assertEqual(desktop.resolve_body_source(job_id), identity)
                identity.write_bytes(png(42))
                with self.assertRaises(ValueError):
                    artist.input_images(job)
            result = await desktop.dispatch("start", dict(
                name="晴芽", brief="轻轻微笑", target="head", mode="direct", body_source="spring-18",
            ))
            job = engine.load(result["id"])
            self.assertEqual(artist.input_images(job)[0].read_bytes(), artist.preset_body("spring-18").read_bytes())
            self.assertIn("独立绘制", artist.instructions(job))

    async def test_head_job_keeps_its_own_copy_of_the_finished_body(self):
        body = await engine.run(engine.create("定稿", target="body"))
        with patch.object(desktop, "enqueue", side_effect=lambda job_id: job_id):
            result = await desktop.dispatch("start", dict(
                name="定稿", brief="头部", target="head", body_source=body["id"],
            ))
        job = engine.load(result["id"])
        self.assertEqual(job["body_identity"], desktop.public(body)["body_identity"])
        await desktop.dispatch("delete", {"id": body["id"]})
        self.assertTrue(artist.identity_image(job).is_file())
        with self.assertRaises(ValueError):
            desktop.resolve_body_source("../missing")

    async def test_spec_build_guess_and_anti_repetition(self):
        # Keyword fallback: "男友" must not flip gender, years are not ages, ages clamp to adults
        g = specmod.guess("她和男友在 2019 年相识，16岁的回忆")
        self.assertEqual(g["gender"], "female")
        self.assertEqual(g["age"], 18)
        self.assertEqual(specmod.guess("23岁清隽青年男剑士")["gender"], "male")
        with self.assertRaises(ValueError):
            specmod.build({"style": "nope"}, "x", 1)
        with self.assertRaises(ValueError):
            specmod.build({"traits": {"eye_shape": "square"}}, "x", 1)
        with self.assertRaises(ValueError):
            specmod.build({"age": 15}, "x", 1)
        # Male characters never receive female-only options
        male = specmod.build({"gender": "male"}, "x", 7)
        self.assertNotIn(male["traits"]["body_type"], ("curvy",))
        self.assertNotIn(male["traits"]["lips"], ("cherry", "pouty"))
        # Auto traits avoid what peers already use
        ids = [engine.create("同风格少女", spec={"style": "jp_anime", "gender": "female", "age": 20}) for _ in range(4)]
        eyes = [engine.load(i)["spec"]["traits"]["eye_shape"] for i in ids]
        self.assertEqual(len(set(eyes)), 4)  # 6 eye shapes available, so 4 peers never repeat
        # Explicit choices always win; the parser is skipped when nothing is left on auto
        full = {k: list(v["options"])[0] for k, v in specmod.LIB["traits"].items()}
        j = engine.create("全部指定", spec={"style": "kr_semireal", "gender": "female", "age": 26, "traits": full})
        s = await engine.run(j)
        self.assertEqual(s["spec"]["traits"], full)
        self.parser.assert_not_awaited()

    async def test_parser_fills_auto_fields_and_style_override(self):
        self.parser.return_value = {"age": 31, "traits": {"eye_shape": "phoenix", "brow": "sword"}}
        override = {"render": "厚涂油画质感，笔触明显", "checks": "笔触清晰可见"}
        j = engine.create(
            "三十出头的丹凤眼剑眉御姐",
            "direct",
            spec={"style": "figure_25d", "traits": {"brow": "flat"}, "style_prompt": override},
        )
        prompts = []

        async def produce(s):
            prompts.append(artist.instructions(s))
            return png(1)

        self.draw.side_effect = produce
        s = await engine.run(j)
        self.parser.assert_awaited_once()
        self.assertEqual(s["spec"]["age"], 31)
        self.assertEqual(s["spec"]["traits"]["eye_shape"], "phoenix")
        self.assertEqual(s["spec"]["traits"]["brow"], "flat")  # user's explicit choice beats the parser
        self.assertTrue(s["spec"]["style"]["edited"])
        self.assertIn("厚涂油画质感", prompts[0])
        self.assertIn("已微调", specmod.summary(s["spec"]))

    async def test_blind_mismatch_and_measurement_block_candidate(self):
        j = engine.create("垂眼少女", spec={"traits": {"eye_shape": "tareme"}, "gender": "female", "age": 19})
        self.blind.side_effect = [
            {"gender": "female", "age": 19, "eye_shape": "tsurime", "note": "上挑眼"},
            {"gender": "female", "age": 19, "eye_shape": "tareme", "note": "垂眼"},
            {"gender": "female", "age": 20, "family": "soft3d", "note": "柔光"},
        ]
        s = await engine.run(j)
        self.assertEqual(s["status"], "done")
        first = s["events"][0]
        self.assertTrue(any("盲审" in x for x in first["issues"]))
        self.assertNotEqual(s["accepted"]["0"], first["file"])
        self.assertEqual(self.blind.await_count, 3)  # clay x2 (shape) + skin (render); muscle has no blind step

        # Proportion readings: code-measured head_pct + grid-read hip_pct
        sp = engine.load(j)["spec"]
        self.assertTrue(any("头部偏大" in x for x in agents.head_issues(sp, {"head_pct": 30.0})))
        self.assertTrue(any("头部偏小" in x for x in agents.head_issues(sp, {"head_pct": 9.0})))
        self.assertEqual(agents.head_issues(sp, {"head_pct": 13.2}), [])
        self.assertTrue(any("腿偏短" in x for x in agents.compare_blind(sp, {"hip_pct": 47.1}, "shape", "body")))
        for reading in ({"hip_pct": 47}, {"hip_pct": None}, {"crotch_pct": 60}):
            self.assertEqual(agents.compare_blind(sp, reading, "shape", "body"), [])

        # Code measurement of a real-size sheet: aligned passes, shifted view is flagged
        def sheet(shift=0):
            im = Image.new("RGB", (1536, 1024), (226, 228, 227))
            for k, cx in enumerate((256, 768, 1280)):
                dy = shift if k == 2 else 0
                for y in range(80 + dy, 960 + dy):
                    for x in range(cx - 50, cx + 50):
                        im.putpixel((x, y), (236, 214, 200))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()

        ok = proportion.measure_sheet(sheet())
        self.assertEqual(proportion.layout_issues(ok), [])
        bad = proportion.measure_sheet(sheet(60))
        self.assertTrue(proportion.layout_issues(bad))
        self.assertGreater(len(proportion.draw_grid(sheet(), ok)), 1000)

    async def test_hip_grid_matches_prompt_without_leaking_target_to_observer(self):
        j = engine.create("测试比例", spec={"gender": "male", "head_count": "7.5"})
        s = engine.load(j)
        # 7.5 heads, male: leg length 53.5%, hip row 46.5%.
        prompt = artist.instructions(s)
        self.assertIn("53.5%", prompt)
        self.assertIn("46.5%", prompt)
        self.assertIn(specmod.HIP_LANDMARK, prompt)
        with patch.object(agents.Client, "call", AsyncMock(return_value=('{"hip_pct":53.6,"note":"测试","surface_issues":[]}', None))) as call:
            reading = await agents.blind_review(s, Path("draft.png"), Path("grid.jpg"), "shape")
        blind_prompt = call.await_args.args[0]
        self.assertIn('"hip_pct"', blind_prompt)
        self.assertIn(specmod.HIP_LANDMARK, blind_prompt)
        self.assertNotIn("46.5%", blind_prompt)
        self.assertNotIn("crotch_pct", blind_prompt)
        self.assertIn("46.5%", agents.compare_blind(s["spec"], reading, "both", "body")[0])
        self.assertEqual(agents.compare_blind(s["spec"], reading, "render", "body"), [])
        self.assertEqual(agents.compare_blind(s["spec"], reading, "shape", "head"), [])

        # Moving only the other views' extremes must not move the front-view ruler.
        raw = png(1, (720, 480))
        m = {"views": [{"top": 40, "bottom": 440}], "top": 30, "bottom": 450}
        self.assertEqual(proportion.draw_grid(raw, m), proportion.draw_grid(raw, dict(m, top=40, bottom=440)))
        # The desktop preview must open the same registered JPEG the observer saw.
        self.draw.side_effect = [raw]
        with patch.object(engine, "measure_sheet", return_value=m), patch.object(engine, "layout_issues", return_value=[]):
            s = await engine.run(engine.create("测量网格", "direct", retries=0))
        key = f"{s['id']}/{s['events'][0]['grid']}"
        with Image.open(await desktop.dispatch("image", {"key": key})) as grid:
            self.assertEqual(grid.format, "JPEG")
        with self.assertRaises(ValueError):
            await desktop.dispatch("image", {"key": f"{s['id']}/unregistered-grid.jpg"})

    async def test_layout_failure_cannot_advance_after_last_retry(self):
        j = engine.create("贴边", "direct", retries=0)
        with patch.object(engine, "layout_issues", return_value=["测量工具：人物贴边"]):
            s = await engine.run(j)
        self.assertEqual(s["status"], "needs-review")
        self.assertIn("人物贴边", s["error"])
        self.assertIn("人物贴边", engine.prepare_refine(j)["fix"])

    async def test_diversity_reviewer_blocks_lookalike(self):
        a = engine.create("甲", "direct", name="甲", batch="b1")
        await engine.run(a)
        b = engine.create("乙", "direct", name="乙", batch="b1")
        self.diverse.side_effect = [
            {"similarity": [91], "closest": "脸型和眼型几乎一样"},
            {"similarity": [40], "closest": ""},
        ]
        s = await engine.run(b)
        self.assertEqual(s["status"], "done")
        self.assertTrue(any("差异审查" in x for x in s["events"][0]["issues"]))
        self.assertEqual(s["events"][1]["similar"]["peers"], ["甲"])
        self.assertEqual(self.diverse.await_count, 2)

    async def test_roles_styles_api_and_skill_cli_json(self):
        # Least privilege & per-role model selection
        with patch.dict(os.environ, {"GALATEA_JUDGE_MODEL": "judge-x"}):
            judge_cfg = json.loads(bridge.env("judge")["CODEX_CONFIG"])
            artist_cfg = json.loads(bridge.env("artist")["CODEX_CONFIG"])
        self.assertFalse(judge_cfg["features"]["image_generation"])
        self.assertEqual(judge_cfg["model"], "judge-x")
        self.assertTrue(artist_cfg["features"]["image_generation"])
        self.assertNotIn("model", artist_cfg)

        call = desktop.dispatch
        with patch.object(desktop, "logged_in", return_value=True):
            cfg = await call("config", {})
        self.assertIn("jp_anime", cfg["styles"])
        self.assertIn("tareme", cfg["traits"]["eye_shape"]["options"])
        saved = await call("save_style", {
            "label": "我的厚涂", "base": "kr_semireal", "family": "semireal",
            "render": "厚涂", "face": "五官", "body": "身体", "checks": "笔触\n光影",
        })
        sid = saved["id"]
        self.assertEqual(saved["styles"][sid]["checks"], ["笔触", "光影"])
        with self.assertRaises(ValueError):
            await call("start", {"name": "x", "brief": "y", "traits": {"eye_shape": "bad"}})
        result = await call("start", {
            "name": "星汐", "brief": "冷静的领航员", "style": sid, "gender": "female",
            "age": 24, "mode": "direct", "traits": {"eye_shape": "phoenix"},
        })
        await asyncio.gather(*list(desktop.jobs.values()))
        run = next(x for x in await call("list", {}) if x["id"] == result["id"])
        self.assertIn("我的厚涂", run["spec_summary"])
        self.assertIn("丹凤眼", run["spec_summary"])
        gone = await call("delete_style", {"id": sid})
        self.assertNotIn(sid, gone["styles"])
        with self.assertRaises(ValueError):
            await call("delete_style", {"id": "jp_anime"})

        # PCHIP calibrator still accepts a proportion profile
        big = Image.new("RGB", (1536, 1024), (226, 228, 227))
        for cx in (256, 768, 1280):
            for y in range(80, 210):
                for x in range(cx - 48, cx + 48):
                    big.putpixel((x, y), (185, 185, 185))
            for y in range(210, 240):
                for x in range(cx - 18, cx + 18):
                    big.putpixel((x, y), (185, 185, 185))
            for y in range(240, 960):
                for x in range(cx - 58, cx + 58):
                    big.putpixel((x, y), (185, 185, 185))
        buf = io.BytesIO()
        big.save(buf, format="PNG")
        prof = specmod.profile(specmod.build({"age": 30}, "x", 3))
        with Image.open(io.BytesIO(proportion.calibrate_body_clay(buf.getvalue(), prof))) as cim:
            self.assertEqual(cim.size, (1536, 1024))

        # Agent Skill CLI JSON + slices export contract
        j = engine.create("技能JSON切片契约", "direct", name="星汐", target="body")
        await engine.run(j)
        exported = cli.export_slices_to_disk(j)
        self.assertTrue(Path(exported["slices_zip"]).is_file())
        self.assertIn("01-front.png", exported["slices"])
        self.assertIn("03-side-90deg.png", exported["slices"])
