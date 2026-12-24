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
import server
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
        for module in [engine, server]:
            p = patch.object(module, "RUNS", self.d)
            p.start()
            self.addCleanup(p.stop)
        styles_file = patch.object(specmod, "USER_STYLES", self.d / "user_styles.json")
        styles_file.start()
        self.addCleanup(styles_file.stop)
        self.draw = AsyncMock(side_effect=[png(i) for i in range(20)])
        self.judge = AsyncMock(return_value=rating(95))
        self.parser = AsyncMock(return_value={})
        self.blind = AsyncMock(return_value=None)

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
        self.assertIn("加强三角肌外缘", calls[1][1])
        # Stage 1 (skin) initial locks onto character's own accepted white model (02-clay.png)
        self.assertEqual([p.name for p in calls[2][0]], ["02-clay.png"])
        # Stage 1 non-fatal retry sees both locked white model (02-clay.png) and draft (03-skin.png)
        self.assertEqual([p.name for p in calls[3][0]], ["02-clay.png", "03-skin.png"])
        # Stage 2 (muscle) locks onto accepted Stage 1 (04-skin.png)
        self.assertEqual([p.name for p in calls[4][0]], ["04-skin.png"])
        self.assertTrue((self.d / j / "final.png").is_file())
        on_disk = json.loads((self.d / j / "run.json").read_text())
        self.assertNotIn("dir", on_disk)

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

    async def test_parent_and_lock(self):
        p = engine.create("原图", "direct", target="body")
        with engine.lock(p), self.assertRaises(RuntimeError):
            await engine.run(p)
        await engine.run(p)
        j = (
            await server.start(
                server.Spec(
                    name="微笑",
                    brief="轻笑",
                    target="body",
                    mode="expression",
                    parent=p,
                )
            )
        )["id"]
        await server.jobs[j]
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

    async def test_web_batch_and_studio_endpoints(self):
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://127.0.0.1:8749",
        ) as http:
            self.assertEqual((await http.get("/api/health")).json(), {"ok": True})
            self.assertEqual((await http.post("/api/demo")).status_code, 403)
            response = await http.post("/api/demo", headers={"x-galatea": "studio"})
            self.assertEqual(response.status_code, 200)
            ids = response.json()["ids"]
            self.assertEqual(len(ids), 3)
            await asyncio.gather(*list(server.jobs.values()))
            runs = (await http.get("/api/runs")).json()
            self.assertEqual(len(runs), 3)
            for s in runs:
                self.assertEqual(s["target"], "body")
                self.assertEqual(s["status"], "done")
                self.assertEqual(len(s["accepted"]), 3)
                self.assertNotIn("dir", s)
                pic = await http.get(f"/image/{s['id']}/final.png")
                self.assertEqual(
                    pic.content, (self.d / s["id"] / "final.png").read_bytes()
                )
                slices_resp = await http.get(f"/api/runs/{s['id']}/slices")
                self.assertEqual(slices_resp.status_code, 200)
                self.assertEqual(slices_resp.headers["content-type"], "application/zip")
                self.assertEqual(
                    (await http.get(f"/image/{s['id']}/run.json")).status_code, 404
                )
            sample_body = await http.get("/image/sample/body/2")
            self.assertEqual(sample_body.status_code, 200)
            del_resp = await http.post(
                f"/api/runs/{runs[0]['id']}/delete", headers={"x-galatea": "studio"}
            )
            self.assertEqual(del_resp.status_code, 200)
            self.assertEqual(len((await http.get("/api/runs")).json()), 2)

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

        # Proportion readings: code-measured head_pct + grid-read crotch_pct
        sp = engine.load(j)["spec"]
        self.assertTrue(any("头部偏大" in x for x in agents.head_issues(sp, {"head_pct": 30.0})))
        self.assertTrue(any("头部偏小" in x for x in agents.head_issues(sp, {"head_pct": 9.0})))
        self.assertEqual(agents.head_issues(sp, {"head_pct": 13.2}), [])
        self.assertTrue(any("腿偏短" in x for x in agents.compare_blind(sp, {"crotch_pct": 60}, "shape", "body")))
        self.assertEqual(agents.compare_blind(sp, {"crotch_pct": 40}, "shape", "body"), [])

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

        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1:8749"
        ) as http:
            h = {"x-galatea": "studio"}
            cfg = (await http.get("/api/config")).json()
            self.assertIn("jp_anime", cfg["styles"])
            self.assertIn("tareme", cfg["traits"]["eye_shape"]["options"])
            saved = await http.post(
                "/api/styles",
                headers=h,
                json={"label": "我的厚涂", "base": "kr_semireal", "family": "semireal", "render": "厚涂", "face": "五官", "body": "身体", "checks": "笔触\n光影"},
            )
            self.assertEqual(saved.status_code, 200)
            sid = saved.json()["id"]
            self.assertEqual(saved.json()["styles"][sid]["checks"], ["笔触", "光影"])
            bad = await http.post("/api/runs", headers=h, json={"name": "x", "brief": "y", "traits": {"eye_shape": "bad"}})
            self.assertEqual(bad.status_code, 400)
            r = await http.post(
                "/api/runs",
                headers=h,
                json={"name": "星汐", "brief": "冷静的领航员", "style": sid, "gender": "female", "age": 24, "mode": "direct", "traits": {"eye_shape": "phoenix"}},
            )
            self.assertEqual(r.status_code, 200)
            await asyncio.gather(*list(server.jobs.values()))
            run = next(x for x in (await http.get("/api/runs")).json() if x["id"] == r.json()["id"])
            self.assertIn("我的厚涂", run["spec_summary"])
            self.assertIn("丹凤眼", run["spec_summary"])
            gone = await http.post(f"/api/styles/{sid}/delete", headers=h)
            self.assertNotIn(sid, gone.json()["styles"])
            self.assertEqual((await http.post("/api/styles/jp_anime/delete", headers=h)).status_code, 400)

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
