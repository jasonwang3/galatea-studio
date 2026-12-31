"""Model selection against a local ACP process, without credentials or prompts to a service."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_settings
import bridge
import desktop

ACP_STUB = """
import json, sys

log, variant = sys.argv[1:]
models = {"local/fast": "Fast", "local/pro": "Pro"}
model, effort = "local/fast", "low"

def choices(items):
    return [{"value": value, "name": name} for value, name in items.items()]

def options():
    levels = {"low": "Low"} if model == "local/fast" else {"auto": "Auto", "deep": "Deep"}
    return [
        {"type": "select", "id": "permissions", "name": "Permissions", "category": "mode",
         "currentValue": "ask", "options": choices({"ask": "Ask", "allow": "Allow"})},
        {"type": "select", "id": "engine", "name": "Engine", "category": "model",
         "currentValue": model, "options": [
             {"group": "local", "name": "Local", "options": choices(models)}]},
        {"type": "select", "id": "depth", "name": "Depth", "category": "thought_level",
         "currentValue": effort, "options": choices(levels)},
    ]

for line in sys.stdin:
    with open(log, "a") as stream:
        stream.write(line)
    req = json.loads(line)
    method, params = req["method"], req["params"]
    if method == "initialize":
        result = {"protocolVersion": 1, "agentInfo": {"name": "Local", "version": "1"},
                  "agentCapabilities": {"promptCapabilities": {"image": True}}}
        if variant == "preview":
            result["agentCapabilities"]["sessionCapabilities"] = {"options": {}}
    elif method == "session/options":
        assert variant == "preview"
        result = {"configOptions": options()}
    elif method == "session/new":
        result = {"sessionId": "test"}
        if variant == "legacy":
            result["models"] = {"currentModelId": model, "availableModels": [
                {"modelId": key, "name": name} for key, name in models.items()]}
        else:
            result["configOptions"] = options()
    elif method == "session/set_config_option":
        assert params["sessionId"] == "test"
        if params["configId"] == "engine":
            model, effort = params["value"], "auto"
        else:
            assert params["configId"] == "depth"
            effort = params["value"]
            if variant == "reset":
                model = "local/fast"
        result = {"configOptions": options()}
    elif method == "session/set_model":
        model = params["modelId"]
        result = {}
    elif method == "session/prompt":
        result = {"stopReason": "end_turn"}
    else:
        raise AssertionError(method)
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
"""


class ACPOptionsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.dict(os.environ, {"HOME": home, "GALATEA_DATA_DIR": home}, clear=True)
        )
        self.script = Path(home) / "agent.py"
        self.script.write_text(ACP_STUB)
        self.log = Path(home) / "requests.jsonl"

    def register(self, variant="config"):
        settings = agent_settings.add_provider(
            variant, sys.executable, [str(self.script), str(self.log), variant]
        )
        return settings["providers"][-1]["id"]

    def requests(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    async def test_desktop_reads_advertised_options_without_creating_session(self):
        key = self.register("preview")
        ticket = await desktop.dispatch("agent_options", {"provider": key})
        self.assertIsNone(await desktop.dispatch("agent_options_result", ticket))
        await asyncio.wait_for(desktop.agent_probes[ticket["token"]], timeout=3)
        result = await desktop.dispatch("agent_options_result", ticket)
        self.assertEqual(result["currentModel"], "local/fast")
        self.assertEqual(
            [r["method"] for r in self.requests()], ["initialize", "session/options"]
        )
        with self.assertRaises(ValueError):
            await desktop.dispatch("agent_options_result", ticket)

    def test_codex_default_omits_override_and_explicit_effort_survives_save(self):
        row = {"role": "judge", "provider": "codex", "effort": ""}
        bridge.save_agent_settings({"roles": [row]})
        self.assertNotIn(
            "model_reasoning_effort", json.loads(bridge.env("judge")["CODEX_CONFIG"])
        )
        bridge.save_agent_settings({"roles": [{**row, "effort": "xhigh"}]})
        config = json.loads(bridge.env("blind")["CODEX_CONFIG"])
        self.assertEqual(config["model_reasoning_effort"], "xhigh")
        self.assertEqual(config["sandbox_mode"], "read-only")

    async def test_effort_cannot_silently_change_the_requested_model(self):
        key = self.register("reset")
        row = {
            "role": "planner",
            "provider": key,
            "model": "local/pro",
            "effort": "deep",
        }
        bridge.save_agent_settings({"roles": [row]})
        with self.assertRaisesRegex(RuntimeError, "未应用模型"):
            await bridge.Client("planner").call("private", timeout=3)
        self.assertNotIn("session/prompt", self.log.read_text())

    async def test_probe_refreshes_efforts_for_selected_model_without_prompt(self):
        key = self.register()
        info = await bridge.agent_options(key)
        self.assertEqual((info["name"], info["image"]), ("Local", True))
        self.assertEqual(
            [m["value"] for m in info["models"]], ["local/fast", "local/pro"]
        )
        self.assertEqual(info["currentModel"], "local/fast")
        self.assertEqual(info["currentEffort"], "low")
        self.assertEqual(info["efforts"], [{"value": "low", "name": "Low"}])
        selected = await bridge.agent_options(key, model="local/pro")
        self.assertEqual(selected["currentModel"], "local/pro")
        self.assertEqual(selected["currentEffort"], "auto")
        self.assertEqual([e["value"] for e in selected["efforts"]], ["auto", "deep"])
        self.assertEqual(
            [r["method"] for r in self.requests()],
            ["initialize", "session/new"] * 2 + ["session/set_config_option"],
        )
        self.assertEqual(bridge.role_config("judge")["provider"], "codex")

    async def test_inherited_selection_applied_before_prompt(self):
        key = self.register()
        row = {"role": "judge", "provider": key, "model": "local/pro", "effort": "deep"}
        bridge.save_agent_settings({"roles": [row]})
        config = bridge.role_config("blind")
        self.assertEqual(
            (config["provider"], config["model"], config["effort"]),
            (key, "local/pro", "deep"),
        )
        await bridge.Client("blind").call("check", timeout=3)
        calls = self.requests()
        self.assertEqual(
            [r["method"] for r in calls],
            ["initialize", "session/new"]
            + ["session/set_config_option"] * 2
            + ["session/prompt"],
        )
        self.assertEqual(
            [(r["params"]["configId"], r["params"]["value"]) for r in calls[2:4]],
            [("engine", "local/pro"), ("depth", "deep")],
        )

    async def test_legacy_model_list_and_selection(self):
        key = self.register("legacy")
        info = await bridge.agent_options(key)
        self.assertEqual(info["models"][1], {"value": "local/pro", "name": "Pro"})
        self.assertEqual(info["efforts"], [])
        self.assertEqual(info["currentModel"], "local/fast")
        row = {"role": "planner", "provider": key, "model": "local/pro"}
        bridge.save_agent_settings({"roles": [row]})
        await bridge.Client("planner").call("parse", timeout=3)
        change, prompt = self.requests()[-2:]
        self.assertEqual(change["method"], "session/set_model")
        self.assertEqual(
            change["params"], {"sessionId": "test", "modelId": "local/pro"}
        )
        self.assertEqual(prompt["method"], "session/prompt")

    async def test_invalid_choices_never_change_permissions_or_send_prompt(self):
        row = {"role": "planner", "provider": self.register()}
        with self.assertRaises(ValueError):
            bridge.save_agent_settings({"roles": [{**row, "configId": "permissions"}]})
        for stale in [{"model": "retired"}, {"effort": "allow"}]:
            with self.subTest(stale=stale):
                bridge.save_agent_settings({"roles": [{**row, **stale}]})
                with self.assertRaises((ValueError, RuntimeError)):
                    await bridge.Client("planner").call("private", timeout=3)
        self.assertEqual(
            [r["method"] for r in self.requests()], ["initialize", "session/new"] * 2
        )
