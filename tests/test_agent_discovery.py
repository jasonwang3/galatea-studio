"""Local Agent discovery needs neither a login nor a running ACP process."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_settings as agents


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.bin = self.home / ".local/bin"
        self.brew = self.home / "homebrew/bin"
        self.enterContext(patch.object(agents, "_SYSTEM_BINS", (str(self.brew),)))
        self.enterContext(
            patch.dict(
                os.environ, HOME=str(self.home), PATH="/usr/bin:/bin", clear=True
            )
        )

    def install(self, executable, directory=None):
        path = (directory or self.bin) / executable
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\ntouch "$HOME/started"\n')
        path.chmod(0o755)
        return path

    def test_desktop_paths_and_argv_without_execution(self):
        opencode = self.install("opencode", self.home / ".opencode/bin")
        cursor = self.install("cursor-agent")
        agy = self.install("agy")
        buddy = self.install("codebuddy", self.home / ".nvm/versions/node/v22.1.2/bin")
        self.install("codebuddy-acp-server", buddy.parent)
        self.install("codebuddy", self.home / ".nvm/versions/node/v9.1.2/bin")
        gemini = self.install("gemini", self.brew)
        self.install("unrelated-acp")
        self.install("claude")
        settings = agents.AgentSettings()
        self.assertEqual(
            {p["name"]: p["command"] for p in settings.providers.values()},
            {
                "OpenCode": [str(opencode), "acp"],
                "Cursor": [str(cursor), "acp"],
                "Antigravity": [str(agy), "acp"],
                "CodeBuddy": [str(buddy), "--acp"],
                "Gemini CLI": [str(gemini), "--acp"],
            },
        )
        public = settings.public()
        self.assertEqual(public, agents.agent_settings())
        self.assertTrue(public["providers"][0]["builtin"])
        self.assertTrue(all(p["discovered"] for p in public["providers"][1:]))
        self.assertNotIn(str(buddy), json.dumps(public))
        self.assertEqual(public["suggestions"][0]["name"], "Claude Code")
        self.install("claude-agent-acp")
        self.assertFalse(agents.agent_settings()["suggestions"])
        self.assertFalse((self.home / "started").exists())
        self.assertFalse(agents.registry_path().exists())

    def test_saved_roles_do_not_follow_different_installations(self):
        first = self.install("opencode")
        other = self.install("opencode", self.home / "custom/bin")
        key = agents.agent_settings()["providers"][1]["id"]
        agents.save_agent_settings({"roles": [{"role": "judge", "provider": key}]})
        self.assertEqual(
            agents.AgentSettings().resolve("blind")[1], [str(first), "acp"]
        )
        with self.assertRaises(ValueError):
            agents.remove_provider(key)
        with self.assertRaises(ValueError):
            agents.add_provider("另一个名字", str(first), ["acp"])
        self.assertFalse(agents.registry_path().exists())
        os.environ["PATH"] = str(other.parent)
        changed = agents.agent_settings()
        self.assertNotEqual(changed["providers"][1]["id"], key)
        self.assertFalse(changed["providers"][2]["available"])
        self.assertIn("OpenCode", changed["error"])
        with self.assertRaisesRegex(ValueError, "不可用"):
            agents.AgentSettings().resolve("blind")
        other.unlink()
        self.assertEqual(
            agents.AgentSettings().resolve("blind")[1], [str(first), "acp"]
        )

    def test_registered_agent_has_precedence_including_symlinks(self):
        binary = self.install("custom")
        self.install("qwen")
        manual = agents.add_provider("已注册", str(binary), ["acp"])["providers"][-1]
        (self.bin / "opencode").symlink_to(binary)
        self.assertEqual(
            [p["name"] for p in agents.agent_settings()["providers"]],
            ["Codex", "Qwen Code", "已注册"],
        )
        after = agents.remove_provider(manual["id"])
        self.assertEqual(
            [p["name"] for p in after["providers"]], ["Codex", "OpenCode", "Qwen Code"]
        )
        self.assertTrue(binary.exists())

    def test_ignore_checkout_relative_non_executable_and_unsafe_paths(self):
        checkout = self.home / "checkout"
        opencode = self.install("opencode", checkout / "bin")
        self.enterContext(patch.object(agents, "_ROOT", checkout))
        self.bin.mkdir(parents=True)
        (self.bin / "gemini").symlink_to(opencode)
        self.install("qwen").chmod(0o644)
        self.install("agy").chmod(0o777)
        shared = self.install("cursor-agent", self.home / "shared")
        shared.parent.chmod(0o777)
        os.environ["PATH"] = os.pathsep.join(
            ["", ".", "relative/bin", str(opencode.parent), str(shared.parent)]
        )
        self.assertFalse(agents.AgentSettings().providers)
        self.assertEqual(agents.agent_search_dirs(), (str(self.bin),))
