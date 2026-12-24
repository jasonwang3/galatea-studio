"""Minimal ACP v1 client. One short-lived local Codex process per call."""

import asyncio
import base64
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACP = ROOT / "node_modules/.bin/codex-acp"
_LOGIN_CACHE = {"at": 0.0, "ready": False}


ROLES = {
    "artist": ("画师", "ARTIST"),
    "judge": ("审图员", "JUDGE"),
    "planner": ("设定解析员", "PLANNER"),
}
EFFORTS = ("minimal", "low", "medium", "high")


def role_config(role):
    """Model / reasoning effort for one role, overridable via GALATEA_<ROLE>_MODEL / _EFFORT."""
    tag = ROLES[role][1] if role in ROLES else ""
    model = os.getenv(f"GALATEA_{tag}_MODEL", "").strip() if tag else ""
    effort = os.getenv(f"GALATEA_{tag}_EFFORT", "").strip() if tag else ""
    # Reviewers think harder by default: review quality matters more than its extra cost.
    default = "medium" if role == "judge" else "low"
    return {"model": model, "effort": effort if effort in EFFORTS else default}


def env(role=None):
    e = os.environ.copy()
    for k in (
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "DEFAULT_AUTH_REQUEST",
        "MODEL_PROVIDER",
        "OPENAI_BASE_URL",
        "CODEX_THREAD_ID",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
    ):
        e.pop(k, None)
    e["CODEX_PATH"] = (
        e.get("CODEX_PATH")
        or shutil.which("codex")
        or str(ROOT / "node_modules/.bin/codex")
    )
    rc = role_config(role)
    config = {
        "approval_policy": "never",
        "sandbox_mode": "read-only",
        "model_reasoning_effort": rc["effort"],
        # Least privilege: only the artist may call the image tool; other roles get no tools at all.
        "features": {"shell_tool": False, "image_generation": role in (None, "artist")},
        "mcp_servers": {},
    }
    if rc["model"]:
        config["model"] = rc["model"]
    e["CODEX_CONFIG"] = json.dumps(config)
    return e


def invalidate_login_cache():
    _LOGIN_CACHE["at"] = 0.0
    _LOGIN_CACHE["ready"] = False


def logged_in(force=False):
    now = time.monotonic()
    if not force and _LOGIN_CACHE["at"] and now - _LOGIN_CACHE["at"] < 20.0:
        return _LOGIN_CACHE["ready"]
    try:
        proc = subprocess.run(
            [env()["CODEX_PATH"], "login", "status"],
            env=env(),
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        ready = (
            proc.returncode == 0
            and "chatgpt" in (proc.stdout + proc.stderr).lower()
            and ACP.exists()
        )
    except (OSError, subprocess.SubprocessError):
        ready = False
    _LOGIN_CACHE["at"] = now
    _LOGIN_CACHE["ready"] = ready
    return ready


class Client:
    def __init__(self, role=None):
        self.role = role
        self.text = ""
        self.image = None
        self.seq = 0
        self.tools = set()
        self.events = []
        self.stderr_tail = ""

    async def send(self, **msg):
        self.proc.stdin.write(
            (json.dumps(dict(jsonrpc="2.0", **msg), ensure_ascii=False) + "\n").encode()
        )
        await self.proc.stdin.drain()

    def _extract_image_from_tool(self, u):
        data = u.get("rawOutput") or {}
        if data:
            self.events.append((u.get("status"), list(data)))
        for part in u.get("content", []):
            b = part.get("content", part) if isinstance(part, dict) else {}
            if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
                self.image = base64.b64decode(b["data"])
        if not self.image and isinstance(data, dict) and data.get("result"):
            self.image = base64.b64decode(data["result"])
        if not self.image and isinstance(data, dict) and data.get("savedPath"):
            home = (
                Path(os.getenv("CODEX_HOME", str(Path.home() / ".codex")))
                / "generated_images"
            )
            path = Path(data["savedPath"]).resolve()
            if path.is_relative_to(home.resolve()) and path.is_file():
                self.image = path.read_bytes()

    def update(self, u):
        kind = u.get("sessionUpdate")
        if kind == "agent_message_chunk":
            block = u.get("content") or {}
            if block.get("type") == "text":
                self.text += block["text"]
            elif block.get("type") == "image" and block.get("data"):
                self.image = base64.b64decode(block["data"])
            return
        if kind not in ("tool_call", "tool_call_update"):
            return
        key = u.get("toolCallId")
        title = (u.get("title") or "").lower()
        name = (u.get("name") or "").lower()
        if "image" in title or "image" in name:
            self.tools.add(key)
        raw = u.get("rawOutput")
        has_img_payload = isinstance(raw, dict) and (
            "result" in raw or "savedPath" in raw
        )
        has_img_part = any(
            isinstance(p, dict)
            and (p.get("content", p) or {}).get("type") == "image"
            for p in u.get("content", [])
        )
        if key in self.tools or has_img_payload or has_img_part:
            if key:
                self.tools.add(key)
            self._extract_image_from_tool(u)

    async def _drain_stderr(self):
        if not getattr(self.proc, "stderr", None):
            return
        chunks = []
        debug = bool(os.getenv("GALATEA_DEBUG"))
        try:
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                decoded = line.decode(errors="replace")
                if debug:
                    print(decoded, end="", flush=True)
                chunks.append(decoded)
                if sum(len(c) for c in chunks) > 6000:
                    chunks = chunks[-25:]
        except OSError:
            pass
        self.stderr_tail = "".join(chunks)[-1200:].strip()

    async def rpc(self, method, **params):
        self.seq += 1
        await self.send(id=self.seq, method=method, params=params)
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                detail = f"（{self.stderr_tail[-300:]}）" if self.stderr_tail else ""
                invalidate_login_cache()
                raise RuntimeError("ACP 连接提前关闭，请检查 Codex CLI 登录与版本" + detail)
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("method") == "session/update":
                self.update(msg["params"]["update"])
            elif "method" in msg and "id" in msg:
                if msg["method"] == "session/request_permission":
                    await self.send(
                        id=msg["id"], result={"outcome": {"outcome": "cancelled"}}
                    )
                else:
                    await self.send(
                        id=msg["id"], error={"code": -32601, "message": "unsupported"}
                    )
            elif msg.get("id") == self.seq:
                if msg.get("error"):
                    err_msg = str(msg["error"].get("message"))[:800]
                    if "auth" in err_msg.lower() or "login" in err_msg.lower():
                        invalidate_login_cache()
                    raise RuntimeError(err_msg)
                return msg.get("result", {})

    async def call(self, prompt, images=(), timeout=360):
        if not await asyncio.to_thread(logged_in):
            raise PermissionError(
                "请检查 codex-acp 安装，并用 codex login 登录 ChatGPT"
            )
        with tempfile.TemporaryDirectory(prefix="galatea-acp-") as wd:
            self.proc = await asyncio.create_subprocess_exec(
                str(ACP),
                env=env(self.role),
                cwd=wd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=64 * 1024 * 1024,
                start_new_session=True,
            )
            stderr_task = asyncio.create_task(self._drain_stderr())
            try:
                async with asyncio.timeout(timeout):
                    hello = await self.rpc(
                        "initialize",
                        protocolVersion=1,
                        clientCapabilities={},
                        clientInfo={"name": "galatea-studio", "version": "1.0.0"},
                    )
                    if not hello["agentCapabilities"]["promptCapabilities"].get(
                        "image"
                    ):
                        raise RuntimeError("ACP 未提供图片能力")
                    session = await self.rpc(
                        "session/new",
                        cwd=wd,
                        mcpServers=[],
                        _meta={"codex": {"ephemeral": True}},
                    )
                    if os.getenv("GALATEA_DEBUG"):
                        print(
                            hello.get("agentInfo"),
                            session.get("sessionId"),
                            session.get("modes", {}).get("currentModeId"),
                            flush=True,
                        )
                    blocks = [{"type": "text", "text": prompt}]
                    for path in images:
                        blocks.append(
                            {
                                "type": "image",
                                "mimeType": "image/png",
                                "data": base64.b64encode(
                                    Path(path).read_bytes()
                                ).decode(),
                            }
                        )
                    ans = await self.rpc(
                        "session/prompt", sessionId=session["sessionId"], prompt=blocks
                    )
                    if ans.get("stopReason") != "end_turn" and not self.image:
                        raise RuntimeError(
                            "Codex 结束原因 " + str(ans.get("stopReason"))
                        )
                    return self.text.strip(), self.image
            finally:
                if self.proc.returncode is None:
                    with_suppress = (BrokenPipeError, OSError, ProcessLookupError)
                    try:
                        if self.proc.stdin:
                            self.proc.stdin.close()
                    except with_suppress:
                        pass
                    try:
                        await asyncio.wait_for(self.proc.wait(), 1.5)
                    except TimeoutError:
                        try:
                            os.killpg(self.proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            await asyncio.wait_for(self.proc.wait(), 2.0)
                        except TimeoutError:
                            try:
                                os.killpg(self.proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            await self.proc.wait()
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
