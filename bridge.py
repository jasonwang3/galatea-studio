"""Minimal ACP v1 client. One short-lived local process per call."""

import asyncio
import base64
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import prompt_archive
from acp_options import configure_session
from agent_settings import (
    EFFORTS,
    ROLES,
    AgentSettings,
    agent_search_dirs,
    agent_settings,
    role_config,
    save_agent_settings,
)

__all__ = [
    "ACP",
    "EFFORTS",
    "ROLES",
    "Client",
    "agent_options",
    "agent_settings",
    "check_agent",
    "env",
    "logged_in",
    "role_config",
    "save_agent_settings",
]

ROOT = Path(__file__).resolve().parent
NODE = ROOT / "bin/node"
ACP = (
    ROOT / "bin/codex-acp.mjs"
    if NODE.is_file()
    else ROOT / "node_modules/.bin/codex-acp"
)


def acp_command():
    return [str(NODE), str(ACP)] if NODE.is_file() else [str(ACP)]


_LOGIN_CACHE = {"at": 0.0, "ready": False}


def external_env(command):
    """Explicitly opt in only ordinary process settings, never Codex credentials."""
    keys = ("HOME", "TMPDIR", "USER", "LANG", "LC_ALL", "LC_CTYPE")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    paths = (
        str(Path(command[0]).parent),
        *agent_search_dirs(),
        *os.defpath.split(os.pathsep),
    )
    env["PATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def env(role=None, *, config=None):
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
    rc = config or (role_config(role) if role else {"model": "", "effort": "low"})
    config = {
        "approval_policy": "never",
        "sandbox_mode": "read-only",
        # Least privilege: only the artist may call the image tool; other roles get no tools at all.
        "features": {"shell_tool": False, "image_generation": role in (None, "artist")},
        "mcp_servers": {},
    }
    if rc["model"]:
        config["model"] = rc["model"]
    if rc["effort"]:
        config["model_reasoning_effort"] = rc["effort"]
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


class EmptyArbitration(RuntimeError):
    """The arbitration RPC failed before delivering any opinion."""


class Client:
    def __init__(self, role=None, node=None):
        self.node = node
        self.role = role
        self.text = ""
        self.image = None
        self.seq = 0
        self.tools = set()
        self.events = []
        self.stderr_tail = ""
        self.command = None
        self.provider_name = "Codex"
        self.supports_options = False

    async def send(self, **msg):
        self.proc.stdin.write(
            (json.dumps(dict(jsonrpc="2.0", **msg), ensure_ascii=False) + "\n").encode()
        )
        await self.proc.stdin.drain()

    def _extract_image_from_tool(self, u):
        data = u.get("rawOutput") or {}
        if isinstance(data, dict) and data:
            self.events.append((u.get("status"), list(data)))
        for part in u.get("content", []):
            b = part.get("content", part) if isinstance(part, dict) else {}
            if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
                self.image = base64.b64decode(b["data"])
        # Only Codex uses these private formats. External agents return ACP image blocks.
        if self.command:
            return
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
            isinstance(p, dict) and (p.get("content", p) or {}).get("type") == "image"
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
        option_update = None
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                if self.command:
                    raise RuntimeError(
                        f"{self.provider_name} 的 ACP 连接提前关闭，请检查程序和登录状态"
                    )
                detail = f"（{self.stderr_tail[-300:]}）" if self.stderr_tail else ""
                invalidate_login_cache()
                raise RuntimeError(
                    "ACP 连接提前关闭，请检查 Codex CLI 登录与版本" + detail
                )
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("method") == "session/update":
                notice = msg["params"]
                update = notice["update"]
                if update.get("sessionUpdate") == "config_option_update":
                    option_update = notice
                else:
                    self.update(update)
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
                    if msg["error"].get("code") == -32000 or any(
                        phrase in err_msg.lower()
                        for phrase in (
                            "authentication required",
                            "auth_required",
                            "login required",
                        )
                    ):
                        if not self.command:
                            invalidate_login_cache()
                        raise PermissionError(
                            f"请先登录 {self.provider_name}，再重新连接"
                        )
                    if (method=="session/prompt" and self.role=="diversity"
                            and self.node=="图稿修法仲裁" and err_msg.strip()=="Internal error"
                            and not self.text and self.image is None and not self.events and not self.tools):
                        raise EmptyArbitration(err_msg)
                    raise RuntimeError(err_msg)
                result = msg.get("result") or {}
                if option_update and isinstance(result, dict):
                    sid = params.get("sessionId", result.get("sessionId"))
                    if sid and option_update.get("sessionId") == sid:
                        result.setdefault(
                            "configOptions",
                            option_update["update"].get("configOptions"),
                        )
                return result

    async def call(self, prompt, images=(), timeout=360):
        self.config, self.command = AgentSettings().resolve(self.role)
        self.provider_name = self.config["providerName"]
        images=tuple(images)
        interrupted=None
        for attempt in range(2):
            try:
                with prompt_archive.request(
                    self.role, self.node, prompt, images, self.config
                ) as record:
                    if interrupted is not None:
                        keys=("prompt","stage","batch","node","role","attachments","config")
                        if any(record.get(k)!=interrupted.get(k) for k in keys):
                            raise ValueError("仲裁原请求或附件改变，终止续接")
                        record["reconnected_from"]=interrupted["id"]
                    text = prompt_archive.prior_response(record, self.command)
                    if text is None:
                        text, data = await self._send_request(prompt, images, timeout)
                    else:
                        data = None
                    prompt_archive.record_response(record, text)
                    return text, data
            except EmptyArbitration:
                if (attempt or self.role!="diversity" or self.node!="图稿修法仲裁"
                        or not record.get("id") or self.text or self.image is not None
                        or self.events or self.tools):
                    raise
                interrupted=record
                # _send_request opens a new process and session. Keep this role's
                # resolved configuration and the original, immutable instruction.
                self.stderr_tail=""
                self.supports_options=False
                await asyncio.sleep(1)

    @asynccontextmanager
    async def _process(self):
        with tempfile.TemporaryDirectory(prefix="galatea-acp-") as wd:
            self.proc = await asyncio.create_subprocess_exec(
                *(self.command or acp_command()),
                env=external_env(self.command)
                if self.command
                else env(self.role, config=self.config),
                cwd=wd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=64 * 1024 * 1024,
                start_new_session=True,
            )
            stderr_task = asyncio.create_task(self._drain_stderr())
            try:
                yield wd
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

    async def _initialize(self):
        hello = await self.rpc(
            "initialize",
            protocolVersion=1,
            clientCapabilities={},
            clientInfo={"name": "galatea-studio", "version": "1.0.0"},
        )
        if not isinstance(hello, dict) or hello.get("protocolVersion") != 1:
            raise RuntimeError(f"{self.provider_name} 未提供 ACP v1 协议")
        capabilities = hello.get("agentCapabilities")
        info = hello.get("agentInfo") or {}
        if not isinstance(capabilities, dict) or not isinstance(info, dict):
            raise RuntimeError(f"{self.provider_name} 未提供有效的 ACP 能力信息")  # noqa: TRY004 - protocol error
        caps = capabilities.get("promptCapabilities") or {}
        sessions = capabilities.get("sessionCapabilities") or {}
        self.supports_options = isinstance(sessions, dict) and isinstance(
            sessions.get("options"), dict
        )
        name = info.get("name")
        return {
            "name": name if isinstance(name, str) and name else self.provider_name,
            "image": isinstance(caps, dict) and caps.get("image") is True,
        }

    async def _new_session(self, wd):
        options = {} if self.command else {"_meta": {"codex": {"ephemeral": True}}}
        session = await self.rpc("session/new", cwd=wd, mcpServers=[], **options)
        if not isinstance(session, dict) or not session.get("sessionId"):
            raise RuntimeError(f"{self.provider_name} 未返回 ACP 会话 ID")
        return session

    async def _send_request(self, prompt, images, timeout):
        if not self.command and not await asyncio.to_thread(logged_in):
            raise PermissionError(
                "请检查 codex-acp 安装，并用 codex login 登录 ChatGPT"
            )
        async with self._process() as wd, asyncio.timeout(timeout):
            hello = await self._initialize()
            if images and not hello["image"]:
                raise RuntimeError(f"{self.provider_name} 未提供 ACP 图片输入能力")
            session = await self._new_session(wd)
            await configure_session(
                self.rpc, session, self.config["model"], self.config["effort"]
            )
            if os.getenv("GALATEA_DEBUG"):
                print(
                    hello,
                    session.get("sessionId"),
                    session.get("modes", {}).get("currentModeId"),
                    flush=True,
                )
            blocks = [{"type": "text", "text": prompt}]
            for path in images:
                blocks.append(
                    {
                        "type": "image",
                        "mimeType": "image/jpeg"
                        if Path(path).suffix.lower() in (".jpg", ".jpeg")
                        else "image/png",
                        "data": base64.b64encode(Path(path).read_bytes()).decode(),
                    }
                )
            ans = await self.rpc(
                "session/prompt", sessionId=session["sessionId"], prompt=blocks
            )
            if ans.get("stopReason") != "end_turn" and not self.image:
                raise RuntimeError(
                    f"{self.provider_name} 结束原因 {ans.get('stopReason')}"
                )
            return self.text.strip(), self.image


def _probe_client(provider_id):
    if not isinstance(provider_id, str) or not provider_id:
        raise ValueError("请选择本机 Agent")
    client = Client()
    if provider_id == "codex":
        client.config = {"model": "", "effort": ""}
        return client
    provider = AgentSettings().providers.get(provider_id)
    if not provider or not provider["available"]:
        raise ValueError("请检查 Agent 的注册信息和执行权限")
    client.command = provider["command"]
    client.provider_name = provider["name"]
    return client


async def check_agent(provider_id):
    """Probe an ACP process without starting a session or sending any work."""
    client = _probe_client(provider_id)
    try:
        async with client._process(), asyncio.timeout(4):
            return await client._initialize()
    except TimeoutError as exc:
        raise RuntimeError(f"{client.provider_name} 的 ACP 连接超时") from exc


async def agent_options(provider_id, model=""):
    """Read live options without a prompt, project files or a role's saved overrides."""
    if not isinstance(model, str) or len(model) > 256 or not model.isprintable():
        raise ValueError("请检查模型名称")
    client = _probe_client(provider_id)
    try:
        async with client._process() as wd, asyncio.timeout(15):
            hello = await client._initialize()
            if client.supports_options and not model:
                session = await client.rpc("session/options", cwd=wd)
            else:
                session = await client._new_session(wd)
            return {**hello, **await configure_session(client.rpc, session, model)}
    except TimeoutError as exc:
        raise RuntimeError(f"{client.provider_name} 的 ACP 连接超时，请重试") from exc
