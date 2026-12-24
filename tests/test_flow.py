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
import proportion
import server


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
        self.draw = AsyncMock(side_effect=[png(i) for i in range(20)])
        self.judge = AsyncMock(return_value=rating(95))
        stubs = patch.multiple(engine, generate=self.draw, evaluate=self.judge)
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
        self.assertIn("解耦九头身纤细丰胸翘臀美学向量", calls[0][1])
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

    async def test_decoupled_9head_aesthetics_and_skill_cli_json(self):
        # 1. Verify multi-dimensional decoupled 9-head archetype mapping
        p_youth = proportion.analyze_aesthetics(artist.PRESETS[0]["brief"])
        p_ath = proportion.analyze_aesthetics(artist.PRESETS[1]["brief"])
        p_mat = proportion.analyze_aesthetics(artist.PRESETS[2]["brief"])
        p_male = proportion.analyze_aesthetics("23岁清隽青年男剑士，宽肩窄腰")
        self.assertEqual(p_youth["key"], "youth_glamour")
        self.assertEqual(p_ath["key"], "athletic_glamour")
        self.assertEqual(p_mat["key"], "mature_glamour")
        self.assertTrue(p_male["is_male"])
        self.assertGreater(p_youth["bare_head_frac"], p_mat["bare_head_frac"])
        self.assertLess(p_youth["head_to_shoulder"], p_mat["head_to_shoulder"])

        # 2. Verify PCHIP 1536x1024 full-body clay proportion calibrator
        big = Image.new("RGB", (1536, 1024), (226, 228, 227))
        for cx in (256, 768, 1280):
            # Head (y=80..210), neck (y=210..240), torso+legs (y=240..960)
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
        calibrated = proportion.calibrate_body_clay(buf.getvalue(), artist.PRESETS[2]["brief"])
        with Image.open(io.BytesIO(calibrated)) as cim:
            self.assertEqual(cim.size, (1536, 1024))
            self.assertEqual(cim.format, "PNG")

        # 3. Verify Agent Skill CLI JSON + slices export contract
        j = engine.create("技能JSON切片契约", "direct", name="星汐", target="body")
        await engine.run(j)
        exported = cli.export_slices_to_disk(j)
        self.assertTrue(Path(exported["slices_zip"]).is_file())
        self.assertIn("01-front.png", exported["slices"])
        self.assertIn("03-side-90deg.png", exported["slices"])
