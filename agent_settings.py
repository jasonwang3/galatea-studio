"""Route roles to built-in, locally discovered or explicitly registered agents."""

import json
import os
import re
import tempfile
import uuid
from hashlib import sha256
from pathlib import Path

ROLES = {
    "planner": ("设定解析员", "PLANNER"),
    "artist": ("画师", "ARTIST"),
    "judge": ("审图总监", "JUDGE"),
    "blind": ("盲审员", "BLIND"),
    "diversity": ("差异审查员", "DIVERSITY"),
    "sculptor": ("三维造型师", "SCULPTOR"),
    "repair": ("三维修模师", "REPAIR"),
}
# Valid Codex CLI configuration values. The UI uses the session's model-specific list.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")
FOLLOW_JUDGE = ("blind", "diversity")

# Fixed argv only. Discovery never starts a CLI, reads shell profiles or runs npx.
_LOCAL_AGENTS = (
    ("OpenCode", "opencode", "acp"),
    ("Cursor", "cursor-agent", "acp"),
    ("Antigravity", "agy", "acp"),
    ("CodeBuddy", "codebuddy", "--acp"),
    ("CodeBuddy", "codebuddy-acp-server"),
    ("Claude Code", "claude-agent-acp"),
    ("Claude Code", "claude-code-acp"),
    ("Gemini CLI", "gemini", "--acp"),
    ("GitHub Copilot", "copilot", "--acp"),
    ("Qwen Code", "qwen", "--acp"),
    ("Kimi Code", "kimi", "acp"),
    ("Kiro CLI", "kiro-cli", "acp"),
)
_ROOT = Path(__file__).resolve().parent
_SYSTEM_BINS = ("/opt/homebrew/bin", "/usr/local/bin")


def _trusted(path):
    """Check the target, including symlinks into a checkout or a shared folder."""
    try:
        target = path.resolve(strict=True)
        info = target.stat()
        cwd = Path.cwd().resolve()
        excluded = [_ROOT]
        if cwd not in (Path("/"), Path.home()):
            excluded.append(cwd)
        if any(p.is_relative_to(root) for p in (path, target) for root in excluded):
            return False
        return info.st_uid in (0, os.getuid()) and not info.st_mode & 0o002
    except (OSError, RuntimeError):
        return False


def agent_search_dirs():
    """Finder-launched apps have a minimal PATH and no interactive shell."""
    paths = os.environ.get("PATH", os.defpath).split(os.pathsep)
    if home := os.getenv("HOME"):
        for folder in (
            ".local/bin",
            ".opencode/bin",
            ".npm-global/bin",
            ".bun/bin",
            ".volta/bin",
            ".cargo/bin",
            "Library/pnpm",
        ):
            paths.append(str(Path(home) / folder))
        versions = Path(home) / ".nvm/versions/node"
        nodes = sorted(
            versions.glob("v*/bin"),
            key=lambda p: tuple(map(int, re.findall(r"\d+", p.parent.name))),
            reverse=True,
        )
        paths.extend(map(str, nodes))
        paths.extend(_SYSTEM_BINS)
    return tuple(
        path
        for path in dict.fromkeys(paths)
        if Path(path).is_absolute() and _trusted(Path(path)) and Path(path).is_dir()
    )


def _command_key(command):
    return (os.path.realpath(command[0]), *command[1:])


def _discover(registered):
    directories = agent_search_dirs()

    def find(binary):
        for directory in directories:
            path = Path(directory) / binary
            if path.is_file() and os.access(path, os.X_OK) and _trusted(path):
                return path
        return None

    known = {_command_key(item["command"]) for item in registered.values()}
    labels = {item["name"].casefold() for item in registered.values()}
    found, names = {}, set()
    for name, binary, *args in _LOCAL_AGENTS:
        if name in names or not (path := find(binary)):
            continue
        names.add(name)
        command = [str(path), *args]
        signature = _command_key(command)
        if signature in known:
            continue
        # A different installation taking precedence must not inherit a saved role.
        digest = sha256(os.fsencode(signature[0])).hexdigest()[:16]
        found[f"auto:{binary}:{digest}"] = {
            "name": name if name.casefold() not in labels else f"{name}（自动）",
            "available": True,
            "discovered": True,
            "command": command,
        }
    suggestions = []
    if "Claude Code" not in names and find("claude"):
        suggestions.append(
            {
                "name": "Claude Code",
                "hint": "已检测到 CLI，需安装 claude-agent-acp 适配器后重新检测。",
            }
        )
    return found, suggestions


def registry_path():
    # Never discover executable commands from a checked-out repository by default.
    root = (
        os.environ.get("GALATEA_DATA_DIR") or Path.home() / ".config" / "galatea-studio"
    )
    return Path(root) / "agent_providers.json"


def _read(path):
    if path.is_symlink():
        raise ValueError("不能使用符号链接")
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("应为 JSON 对象")  # noqa: TRY004 - invalid JSON configuration
    return value


def _save(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(json.dumps(data, ensure_ascii=False, indent=2).encode())
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _providers(data):
    entries = data.get("providers", [])
    if set(data) - {"providers"} or not isinstance(entries, list):
        raise ValueError("请使用 providers 数组")
    providers = {}
    for index, item in enumerate(entries, 1):
        if not isinstance(item, dict) or set(item) - {"id", "name", "command", "args"}:
            raise ValueError(f"第 {index} 项只支持 id、name、command 和 args")
        key, name, command = (item.get(field) for field in ("id", "name", "command"))
        args = item.get("args", [])
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,47}", key)
            or key in ("codex", "inherit")
            or key in providers
            or not isinstance(name, str)
            or not 1 <= len(name.strip()) <= 48
            or not name.isprintable()
            or not isinstance(command, str)
            or "\0" in command
            or not Path(command).is_absolute()
            or not isinstance(args, list)
            or any(not isinstance(s, str) or "\0" in s for s in args)
        ):
            raise ValueError(
                f"第 {index} 项需要唯一 ID、名称、绝对执行路径和字符串参数数组"
            )
        providers[key] = {
            "name": name.strip(),
            "available": Path(command).is_file() and os.access(command, os.X_OK),
            "command": [command, *args],
        }
    return providers


def add_provider(name, command, args):
    """Append a locally chosen executable after the desktop's native confirmation."""
    path = registry_path()
    data = _read(path)
    providers = _providers(data)
    discovered, _ = _discover(providers)
    if not isinstance(name, str) or name.strip().casefold() in {
        "codex",
        *(p["name"].casefold() for p in providers.values()),
        *(p["name"].casefold() for p in discovered.values()),
    }:
        raise ValueError("请为 Agent 设置不同的名称")
    key = "acp-" + uuid.uuid4().hex[:12]
    data.setdefault("providers", []).append(
        {
            "id": key,
            "name": name.strip(),
            "command": command,
            "args": args,
        }
    )
    if not _providers(data)[key]["available"]:
        raise ValueError("请选择可执行的 Agent 程序")
    if _command_key([command, *args]) in {
        _command_key(item["command"]) for item in discovered.values()
    }:
        raise ValueError("已自动检测到此 Agent，可直接选择")
    _save(path, data)
    return agent_settings()


def remove_provider(key):
    """Only unregister an unused adapter, leaving the installed executable intact."""
    settings = AgentSettings()
    if (
        not isinstance(key, str)
        or key not in settings.providers
        or settings.settings_error
    ):
        raise ValueError("请检查本机 Agent 配置")
    if settings.providers[key].get("discovered"):
        raise ValueError("自动检测到的程序无需注册，无法移除")
    if any(settings.config(role)["provider"] == key for role in ROLES):
        raise ValueError("请先将使用此程序的角色改派给其他 Agent 并保存")
    data = _read(settings.registry)
    data["providers"] = [item for item in data["providers"] if item["id"] != key]
    _save(settings.registry, data)
    return agent_settings()


def _default(role):
    tag = ROLES[role][1]
    model = os.getenv(f"GALATEA_{tag}_MODEL", "").strip()
    effort = os.getenv(f"GALATEA_{tag}_EFFORT", "").strip()
    if role in FOLLOW_JUDGE and not model and not effort:
        return {"provider": "inherit"}
    default = "low" if role in ("planner", "artist") else "high"
    return {
        "provider": "codex",
        "model": model,
        "effort": effort if effort in EFFORTS else default,
    }


def _selection(role, item):
    if role not in ROLES or not isinstance(item, dict):
        raise ValueError("未知的 Agent 角色")
    provider = item.get("provider")
    if (
        not isinstance(provider, str)
        or not provider
        or (provider == "inherit" and role not in FOLLOW_JUDGE)
    ):
        raise ValueError("请选择有效的 Agent")
    if provider == "inherit":
        return {"provider": "inherit"}
    model = item.get("model", "")
    # Missing keys in older files have role defaults. An explicit "" follows the Agent.
    fallback = _default(role).get("effort", "high") if provider == "codex" else ""
    effort = item.get("effort", fallback)
    if not isinstance(model, str) or len(model) > 256 or not model.isprintable():
        raise ValueError("请检查模型名称，最长 256 个字符")
    if not isinstance(effort, str) or len(effort) > 128 or not effort.isprintable():
        raise ValueError("请检查推理强度")
    if provider == "codex" and effort and effort not in EFFORTS:
        raise ValueError("请选择有效的 Codex 推理强度")
    return {"provider": provider, "model": model.strip(), "effort": effort}


class AgentSettings:
    """Resolve public metadata and launch parameters from the same file snapshot."""

    def __init__(self):
        self.registry = registry_path()
        self.path = self.registry.with_name("agent_settings.json")
        self.profiles = {}
        self.providers = {}
        self.settings_error = self.registry_error = ""
        try:
            self.providers = _providers(_read(self.registry))
        except (OSError, ValueError) as exc:
            self.registry_error = f"无法读取 {self.registry.name}，{exc}"
        try:
            self.profiles = {
                role: _selection(role, item) for role, item in _read(self.path).items()
            }
        except (OSError, ValueError) as exc:
            self.settings_error = f"无法读取 {self.path.name}，{exc}"
        discovered, self.suggestions = _discover(self.providers)
        # Keep previously selected installations recognizable if a CLI moves.
        for profile in self.profiles.values():
            key = profile["provider"]
            if key.startswith("auto:") and key not in discovered:
                binary = key.split(":")[1]
                for name, executable, *_ in _LOCAL_AGENTS:
                    if executable == binary:
                        discovered[key] = {
                            "name": name + "（原位置）",
                            "available": False,
                            "discovered": True,
                        }
                        break
        self.providers = {**discovered, **self.providers}

    def selection(self, role):
        return self.profiles.get(role) or _default(role)

    def config(self, role):
        if role is None:
            return {
                "provider": "codex",
                "providerName": "Codex",
                "model": "",
                "effort": "low",
            }
        selection = self.selection(role)
        if selection["provider"] == "inherit":
            return self.config("judge")
        key = selection["provider"]
        if key == "codex":
            return {**selection, "providerName": "Codex"}
        name = self.providers.get(key, {}).get("name", f"{key}（未注册）")
        return {**selection, "providerName": name}

    def resolve(self, role):
        if self.settings_error:
            raise ValueError(self.settings_error)
        config = self.config(role)
        key = config["provider"]
        if key == "codex":
            return config, None
        if self.registry_error and not self.providers.get(key, {}).get("discovered"):
            raise ValueError(self.registry_error)
        if not self.providers.get(key, {}).get("available"):
            raise ValueError(
                f"Agent「{config['providerName']}」不可用，请重新检测或分配角色"
            )
        return config, self.providers[key]["command"]

    def public(self):
        providers = [
            {"id": "codex", "name": "Codex", "available": True, "builtin": True}
        ]
        providers.extend(
            {
                "id": key,
                "name": entry["name"],
                "available": entry["available"],
                "discovered": entry.get("discovered", False),
            }
            for key, entry in self.providers.items()
        )
        roles = []
        errors = [self.registry_error, self.settings_error]
        for role, (name, _) in ROLES.items():
            config = self.config(role)
            key = config["provider"]
            if key != "codex" and not self.providers.get(key, {}).get("available"):
                errors.append(f"{name}的 Agent「{config['providerName']}」不可用")
            roles.append(
                {
                    **config,
                    "role": role,
                    "name": name,
                    "provider": self.selection(role)["provider"],
                    "resolvedProvider": key,
                }
            )
        return {
            "providers": providers,
            "suggestions": self.suggestions,
            "roles": roles,
            "efforts": EFFORTS,
            "registryPath": str(self.registry),
            "error": "。".join(filter(None, errors)),
        }

    def save(self, data):
        if not isinstance(data, dict) or set(data) != {"roles"}:
            raise ValueError("只可保存角色分配")
        rows = data["roles"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("缺少角色分配")
        seen = set()
        for row in rows:
            fields = {
                "role",
                "provider",
                "effort",
                "model",
                "name",
                "resolvedProvider",
                "providerName",
            }
            if not isinstance(row, dict) or set(row) - fields:
                raise ValueError("只可选择已注册的 Agent")
            role = row.get("role")
            if not isinstance(role, str) or role in seen:
                raise ValueError("请检查角色分配是否重复")
            seen.add(role)
            selection = _selection(role, row)
            key = selection["provider"]
            if key not in ("codex", "inherit") and not self.providers.get(key, {}).get(
                "available"
            ):
                raise ValueError(f"{ROLES[role][0]}的 Agent 不可用，请重新分配")
            self.profiles[role] = selection
        if self.settings_error and seen != ROLES.keys():
            raise ValueError(self.settings_error)
        _save(self.path, self.profiles)


def role_config(role):
    return AgentSettings().config(role)


def agent_settings():
    return AgentSettings().public()


def save_agent_settings(data):
    AgentSettings().save(data)
    return agent_settings()
