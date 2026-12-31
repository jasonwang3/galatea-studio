"""Local stdio ACP tests. No account, network or model is used."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import agent_settings
import bridge
import desktop
import prompt_archive

# Exercise the actual process, pipes, capabilities and permission denial.
ACP_STUB = """
import json, os, sys

def send(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)

image = sys.argv[2] == "vision"
assert not {"CODEX_CONFIG", "CODEX_HOME", "OPENAI_API_KEY", "SECRET"} & os.environ.keys()
for line in sys.stdin:
    req = json.loads(line)
    with open(sys.argv[1], "a") as history:
        history.write(line)
    method, params = req["method"], req["params"]
    if method == "initialize":
        result = {"protocolVersion": 1, "agentInfo": {"name": "示例"},
                  "agentCapabilities": {"promptCapabilities": {"image": image}}}
    elif method == "session/new":
        assert "_meta" not in params and params["mcpServers"] == []
        result = {"sessionId": "test"}
    elif method == "session/prompt":
        send(method="session/request_permission", params={}, id=17)
        denied = json.loads(sys.stdin.readline())
        assert denied["id"] == 17 and denied["result"]["outcome"]["outcome"] == "cancelled"
        for block in params["prompt"]:
            send(method="session/update", params={"sessionId": "test", "update": {
                "sessionUpdate": "agent_message_chunk", "content": block}})
        result = {"stopReason": "end_turn"}
    else:
        raise AssertionError(method)
    send(id=req["id"], result=result)
"""


class AgentSettingsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "GALATEA_DATA_DIR": directory,
                    "OPENAI_API_KEY": "private",
                    "SECRET": "private",
                    "CODEX_HOME": "private",
                    "CODEX_CONFIG": "private",
                },
                clear=True,
            )
        )
        self.registry = agent_settings.registry_path()
        self.script = self.root / "ACP test.py"
        self.script.write_text(ACP_STUB)
        self.requests = self.root / "requests.jsonl"

    def register(self, mode="vision"):
        settings = agent_settings.add_provider(
            mode, sys.executable, [str(self.script), str(self.requests), mode]
        )
        self.assertNotIn(sys.executable, json.dumps(settings))
        self.assertNotIn(str(self.script), json.dumps(settings))
        self.assertFalse(self.requests.exists())  # registration alone never executes
        return settings["providers"][-1]["id"]

    def test_defaults_override_and_inheritance(self):
        with patch.dict(
            os.environ, GALATEA_JUDGE_MODEL="first", GALATEA_JUDGE_EFFORT="medium"
        ):
            self.assertEqual(bridge.role_config("blind")["model"], "first")
            self.assertEqual(bridge.role_config("diversity")["effort"], "medium")
            settings = bridge.save_agent_settings(
                {
                    "roles": [
                        {
                            "role": "judge",
                            "provider": "codex",
                            "model": "second",
                            "effort": "high",
                        },
                        {
                            "role": "blind",
                            "provider": "codex",
                            "model": "third",
                            "effort": "low",
                        },
                    ]
                }
            )
        self.assertEqual(len(settings["roles"]), 7)
        self.assertEqual(bridge.role_config("diversity")["model"], "second")
        self.assertEqual(bridge.role_config("blind")["model"], "third")
        self.assertFalse(
            json.loads(bridge.env("blind")["CODEX_CONFIG"])["features"][
                "image_generation"
            ]
        )
        self.assertEqual(
            bridge.save_agent_settings({"roles": settings["roles"]}), settings
        )

    async def test_desktop_registration_uses_only_native_selection(self):
        data = {"name": "绘画", "args": '--acp "two words"', "command": "/ignored"}
        with patch.object(desktop.asyncio, "create_subprocess_exec") as spawn:
            picker = spawn.return_value
            picker.returncode = 0
            picker.communicate = AsyncMock(
                side_effect=[(b"\n", b""), ((sys.executable + "\n").encode(), b"")]
            )
            self.assertIsNone(await desktop.dispatch("add_agent", data))
            self.assertFalse(self.registry.exists())
            result = await desktop.dispatch("add_agent", data)
            self.assertEqual(spawn.await_args.args[0], "/usr/bin/osascript")
            self.assertNotIn("/ignored", spawn.await_args.args)
        entry = json.loads(self.registry.read_text())["providers"][0]
        self.assertEqual(entry["command"], sys.executable)
        self.assertEqual(entry["args"], ["--acp", "two words"])
        self.assertEqual(result["providers"][-1]["id"], entry["id"])
        self.assertEqual(result, await desktop.dispatch("agent_settings", {}))

    async def test_cannot_unregister_an_assigned_program(self):
        key = self.register()
        bridge.save_agent_settings({"roles": [{"role": "judge", "provider": key}]})
        with self.assertRaises(ValueError):
            await desktop.dispatch("remove_agent", {"provider": key})
        bridge.save_agent_settings({"roles": [{"role": "judge", "provider": "codex"}]})
        result = await desktop.dispatch("remove_agent", {"provider": key})
        self.assertEqual([p["id"] for p in result["providers"]], ["codex"])
        self.assertTrue(self.script.exists())

    @unittest.skipUnless(sys.platform == "darwin", "macOS file picker")
    def test_native_picker_compiles_without_interaction(self):
        import subprocess

        subprocess.run(
            ["osacompile", "-o", self.root / "picker.scpt", "-e", desktop._PICK_AGENT],
            check=True, timeout=10,
        )

    async def test_handshake_and_external_request(self):
        key = self.register()
        bridge.save_agent_settings({"roles": [{"role": "judge", "provider": key}]})
        with patch.object(bridge, "logged_in", side_effect=AssertionError):
            self.assertEqual(
                await bridge.check_agent(key), {"name": "示例", "image": True}
            )
            self.assertEqual(
                [
                    json.loads(line)["method"]
                    for line in self.requests.read_text().splitlines()
                ],
                ["initialize"],
            )
            image = self.root / "image.png"
            image.write_bytes(b"example")
            with prompt_archive.recording(self.root, "记录"):
                result = await bridge.Client("blind", "盲审").call(
                    "请检查", [image], timeout=3
                )
        self.assertEqual(result, ("请检查", b"example"))
        record = prompt_archive.records(self.root)[0]
        self.assertEqual(record["config"]["providerName"], "vision")
        self.assertEqual(record["config"]["provider"], key)
        self.assertNotIn(str(self.script), json.dumps(record))

    async def test_text_only_and_image_guard(self):
        key = self.register("text")
        bridge.save_agent_settings(
            {
                "roles": [
                    {"role": "planner", "provider": key},
                    {"role": "artist", "provider": key},
                ]
            }
        )
        self.assertEqual(await bridge.Client("planner").call("设定"), ("设定", None))
        with self.assertRaisesRegex(RuntimeError, "图片输入"):
            await bridge.Client("artist").call("不可发送", [self.script])
        self.assertEqual(self.requests.read_text().count("session/prompt"), 1)

    async def test_missing_provider_never_falls_back(self):
        key = self.register()
        bridge.save_agent_settings({"roles": [{"role": "judge", "provider": key}]})
        self.registry.unlink()
        self.assertIn("不可用", bridge.agent_settings()["error"])
        with patch.object(bridge.asyncio, "create_subprocess_exec") as spawn:
            with self.assertRaisesRegex(ValueError, "不可用"):
                await bridge.Client("diversity").call("private")
            with self.assertRaises(ValueError):
                await bridge.check_agent(sys.executable)
            spawn.assert_not_called()
        self.assertFalse(
            bridge.save_agent_settings(
                {"roles": [{"role": "judge", "provider": "codex"}]}
            )["error"]
        )

    def test_invalid_updates_are_atomic(self):
        self.register()
        before = self.registry.read_bytes()
        for name, command, args in [
            ("vision", sys.executable, []),
            ("Codex", sys.executable, []),
            ("local", "python", []),
            ("local", sys.executable, ["\x00"]),
        ]:
            with self.assertRaises(ValueError):
                agent_settings.add_provider(name, command, args)
        self.assertEqual(self.registry.read_bytes(), before)
        row = {"role": "artist", "provider": "codex"}
        for invalid in [
            {"command": sys.executable},
            {"args": []},
            {"provider": "inherit"},
            {"provider": sys.executable},
            {"role": "unknown"},
            {"effort": "unsupported"},
        ]:
            with self.assertRaises(ValueError):
                bridge.save_agent_settings(
                    {
                        "roles": [
                            {"role": "judge", "provider": "codex", "model": "new"},
                            {**row, **invalid},
                        ]
                    }
                )
        self.assertEqual(bridge.role_config("judge")["model"], "")

    def test_malformed_registry_preserved_and_codex_still_available(self):
        for raw in ("broken", '{"unknown":true}', '{"providers":[{"id":"codex"}]}'):
            self.registry.write_text(raw)
            self.assertTrue(bridge.agent_settings()["error"])
            self.assertEqual(
                agent_settings.AgentSettings().resolve("judge")[0]["provider"], "codex"
            )
            with self.assertRaises(ValueError):
                agent_settings.add_provider("local", sys.executable, [])
            self.assertEqual(self.registry.read_text(), raw)

    async def test_empty_arbitration_reconnects_once_and_links_the_two_records(self):
        client=bridge.Client("diversity","图稿修法仲裁")
        replies=[bridge.EmptyArbitration("Internal error"),('{"decision":"uncertain"}',None)]
        with prompt_archive.recording(self.root,"白模","02.png"), \
                patch.object(client,"_send_request",AsyncMock(side_effect=replies)) as send_request, \
                patch.object(bridge.asyncio,"sleep",AsyncMock()):
            result,_=await client.call("resolve",[self.script])
        self.assertEqual(json.loads(result)["decision"],"uncertain")
        self.assertEqual(send_request.await_count,2)
        resumed,broken=prompt_archive.records(self.root)
        self.assertEqual(resumed["reconnected_from"],broken["id"])
        self.assertEqual((broken["status"],resumed["status"]),("中断","已返回"))
        self.assertEqual(resumed["attachments"],broken["attachments"])

    async def test_arbitration_does_not_retry_an_opinion_or_different_input(self):
        for node,partial,mutate,count in (("图稿修法仲裁","first",False,1),
                                          ("审图","",False,1),("图稿修法仲裁","",True,1),
                                          ("图稿修法仲裁","",False,2)):
            client=bridge.Client("diversity",node)
            async def interrupt(*args):
                if mutate:
                    self.script.write_text("altered")
                client.text=partial
                raise bridge.EmptyArbitration("Internal error")
            with prompt_archive.recording(self.root,"白模","02.png"), \
                    patch.object(client,"_send_request",AsyncMock(side_effect=interrupt)) as send_request, \
                    patch.object(bridge.asyncio,"sleep",AsyncMock()),self.assertRaises(ValueError if mutate else bridge.EmptyArbitration):
                await client.call("resolve",[self.script])
            self.assertEqual(send_request.await_count,count)
