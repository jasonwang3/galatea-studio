"""Local record of application requests. Each task inherits its own destination."""

import json
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

_context = ContextVar("prompt_run", default=None)


_votes = ContextVar("static_review_inputs", default=None)


@contextmanager
def consistent_reviews(attempts, current):
    """Only completed, independently graded rounds of this batch are eligible."""
    prior = {}
    for attempt in attempts:
        for item in attempt.get("review_inputs", {}).values():
            prior.setdefault(item["key"], item)
    receipts = {}
    token = _votes.set((prior, current["round"], receipts))
    try:
        yield
        current["review_inputs"] = receipts
    finally:
        _votes.reset(token)


def prior_response(entry, command):
    scope = _votes.get()
    if scope is None or not entry or entry["role"] != "judge":
        return None
    prior, number, receipts = scope
    # Hash the exact text, ordered input bytes, MIME types, configured
    # provider, model, effort, and node. No near-image matching.
    inputs = {k: entry[k] for k in ("batch", "role", "node", "prompt", "config")}
    inputs["images"] = entry["attachments"]
    inputs["command"] = command
    key = sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()
    entry["input_key"] = key
    row = receipts[entry["node"]] = dict(
        key=key, request=entry["id"], source=entry["id"], round=number
    )
    item = prior.get(key)
    if not item:
        return None
    uid = item["source"]
    if not re.fullmatch(r"[0-9]+-[0-9a-f]{10}", uid) or not 0 < item["round"] < number:
        raise ValueError("审核来源异常")
    path = _context.get()[0] / "prompts" / (uid + ".json")
    if path.is_symlink() or not path.is_file():
        raise ValueError("原始审核记录缺失")
    source = json.loads(path.read_text())
    if (
        source.get("id") != uid
        or source.get("input_key") != key
        or source.get("batch") != entry["batch"]
        or source.get("status") != "已返回"
        or source.get("node") != entry["node"]
        or source.get("prompt") != entry["prompt"]
        or source.get("config") != entry["config"]
        or source.get("attachments") != entry["attachments"]
        or sha256(source.get("response", "").encode()).hexdigest()
        != item["response_sha256"]
    ):
        raise ValueError("同批审核证据发生变化，停止沿用")
    entry["reused_from"] = uid
    row.update(source=uid, round=item["round"])
    return source["response"]


def record_response(entry, text):
    entry["response"] = text
    scope = _votes.get()
    if scope is not None and "input_key" in entry:
        scope[2][entry["node"]]["response_sha256"] = sha256(text.encode()).hexdigest()


@contextmanager
def recording(directory, stage, batch=None, *, on_request=None):
    token = _context.set((Path(directory), stage, batch, on_request))
    try:
        yield
    finally:
        _context.reset(token)


def save(path, entry):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2))
    tmp.replace(path)


@contextmanager
def request(role, node, prompt, images, config):
    context = _context.get()
    if context is None:
        yield {}
        return
    directory, stage, batch, on_request = context
    folder = directory / "prompts"
    if folder.is_symlink():
        raise ValueError("提示词目录不能为符号链接")
    folder.mkdir(mode=0o700, exist_ok=True)
    uid = f"{time.time_ns()}-{uuid.uuid4().hex[:10]}"
    path = folder / (uid + ".json")
    entry = {
        "id": uid,
        "time": time.time(),
        "stage": stage,
        "batch": batch,
        "node": node or role,
        "role": role,
        "config": config,
        "prompt": prompt,
        "knowledge": re.findall(
            r"^\[(?:atlas|study)/([a-z]+(?:\.[a-z]+)?@[a-f0-9]{12})\]",
            prompt,
            re.MULTILINE,
        ),
        "status": "已准备",
        "attachments": [
            {"name": Path(p).name, "sha256": sha256(Path(p).read_bytes()).hexdigest()}
            for p in images
        ],
    }
    save(path, entry)
    try:
        if on_request:
            on_request(config)
        yield entry
    except BaseException as exc:
        entry.update(status="中断", error=type(exc).__name__)
        raise
    else:
        entry["status"] = "同批沿用" if "reused_from" in entry else "已返回"
    finally:
        save(path, entry)


def records(directory):
    folder = Path(directory) / "prompts"
    if folder.is_symlink():
        return []
    result = []
    for path in sorted(folder.glob("*.json"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict) and data.get("id") == path.stem:
                result.append(data)
        except (OSError, ValueError):
            continue
    return result
