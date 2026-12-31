import asyncio
import io
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import desktop
import engine
import rigging


class ActionQueue(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.head = "20261201-000000-aabbccdd"
        self.folder = self.root / self.head
        self.folder.mkdir()
        self.path = self.folder / "model.glb"
        self.path.write_bytes(b"mesh")
        self.source = sha256(b"mesh").hexdigest()
        self.request = dict(body="", head=self.head, source=self.source, label="抬膝")
        self.enterContext(patch.object(engine, "RUNS", self.root))
        self.enterContext(patch.multiple(
            desktop, RUNS=self.root, action_slot=asyncio.Semaphore(1), action_jobs={}, preview_token=None,
        ))
        self.addAsyncCleanup(desktop.serve, io.StringIO(), io.StringIO())

    async def test_slow_action_does_not_block_pipe_and_shutdown_stops_it(self):
        # A real sleeping process stands in for the solver. Dispatch through
        # the same line-oriented pipe used by the desktop.
        spawned = asyncio.Event()
        create = asyncio.create_subprocess_exec
        children = []

        async def slow(*args, **kwargs):
            child = await create(
                sys.executable, "-c", "import time; time.sleep(60)",
                stderr=asyncio.subprocess.DEVNULL, **kwargs,
            )
            children.append(child)
            spawned.set()
            return child

        with patch.object(asyncio, "create_subprocess_exec", slow):
            ticket = await desktop.dispatch("action_start", self.request)
            await asyncio.wait_for(spawned.wait(), 3)
            duplicate = await desktop.dispatch("action_start", self.request)
            self.assertEqual(ticket, duplicate)
            changed = await desktop.dispatch("action_start", dict(self.request, pattern={"pieces": []}))
            self.assertNotEqual(ticket, changed)
            reader = io.StringIO(
                json.dumps(dict(action="action_state", data=ticket)) + "\n" +
                '{"action":"list"}\n' +
                '{"action":"image","data":{"key":"sample/body/0"}}\n'
            )
            writer = io.StringIO()
            await asyncio.wait_for(desktop.serve(reader, writer), 4)
        busy, records, image = [json.loads(row)["result"] for row in writer.getvalue().splitlines()]
        self.assertTrue(busy["busy"])
        self.assertEqual(records, [])
        self.assertTrue(Path(image).is_file())
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].returncode)
        self.assertFalse(desktop.action_jobs)

    async def test_failed_action_can_be_retried_and_bad_tokens_are_rejected(self):
        with patch.object(desktop, "action_worker", side_effect=[{"error": "模拟失败"}, {}]):
            ticket = await desktop.dispatch("action_start", self.request)
            await desktop.action_jobs[ticket["token"]][1]
            with self.assertRaisesRegex(ValueError, "模拟失败"):
                await desktop.dispatch("action_state", ticket)
            retry = await desktop.dispatch("action_start", self.request)
            self.assertNotEqual(retry, ticket)
            await desktop.action_jobs[retry["token"]][1]
            self.assertFalse((await desktop.dispatch("action_state", retry))["busy"])
        with self.assertRaisesRegex(ValueError, "失效"):
            await desktop.dispatch("action_state", {"token": "/etc/passwd"})

    async def test_export_uses_the_loaded_track_even_if_calibration_changes(self):
        clip = self.folder / "visual" / "selected.bin"
        clip.parent.mkdir()
        clip.write_bytes(b"frames")
        report = dict(digest=sha256(b"frames").hexdigest(), last=90)
        audit = dict(sha256=self.source, rig={"bones": 17})
        self.enterContext(patch.object(desktop, "get", return_value={"name": "归档角色"}))
        self.enterContext(patch.object(desktop, "model_for", return_value=(self.path, audit)))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        review = self.enterContext(patch.object(rigging, "reviewed_action", return_value=(clip, report)))
        bake = self.enterContext(patch.object(rigging, "_motion_worker", return_value=b"pose"))

        async def in_process(payload):
            return desktop.compute_action(json.loads(payload))

        with patch.object(desktop, "action_worker", in_process):
            ticket = await desktop.dispatch("action_start", self.request)
            await desktop.action_jobs[ticket["token"]][1]
        self.assertFalse(engine.locked(self.head))
        self.assertEqual(str(clip), await desktop.dispatch("action_path", {**self.request, **ticket}))
        self.assertEqual(review.call_count, 1)
        # Older completed requests may be evicted, but the displayed track
        # remains pinned until the viewer loads another track.
        with patch.object(desktop, "action_worker", return_value={}):
            for i in range(13):
                other = await desktop.dispatch("action_start", dict(self.request, pattern={"i": i}))
                await desktop.action_jobs[other["token"]][1]
        (self.folder / "material-tests.json").write_text('{"new":"calibration"}')
        pose = dict(clip="抬膝", index=40, **ticket)
        request = dict(self.request, pose=pose)
        name = await desktop.dispatch("model_pose", request)
        self.assertEqual((self.root / "Downloads" / name).read_bytes(), b"pose")
        self.assertEqual(review.call_count, 1)
        bake.assert_called_once_with(b"mesh", {"label": "抬膝", "index": 40}, export=True, track=clip)
        with self.assertRaisesRegex(ValueError, "无效动作帧"):
            await desktop.dispatch("model_pose", dict(request, pose=dict(pose, index=91)))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            await desktop.dispatch("model_pose", dict(request, pose=dict(pose, clip="半蹲")))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            await desktop.dispatch("action_path", dict(self.request, head="other", **ticket))
        with self.assertRaisesRegex(ValueError, "模型已更换"):
            await desktop.dispatch("action_path", dict(self.request, source="other", **ticket))
        clip.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "缓存已更换"):
            await desktop.dispatch("model_pose", request)
        with self.assertRaisesRegex(ValueError, "缓存已更换"):
            await desktop.dispatch("action_path", {**self.request, **ticket})
        self.assertEqual(bake.call_count, 1)
