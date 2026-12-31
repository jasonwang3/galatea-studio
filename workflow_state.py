"""Compact, per-draft graph state. No prompts, image data or executable settings."""

import asyncio
import time
from contextlib import contextmanager
from copy import deepcopy

from artist import blind_kind

SHEET_NODES = ("parse", "draw", "measure", "review", "blind", "diversity", "decide")
MODEL_NODES = (
    "recognize",
    "sculptor",
    "modeler",
    "geometry",
    "shape",
    "identity",
    "vision",
    "decide",
    "repair",
    "rig",
    "motion",
)
ACTIVE = ("running", "retrying")


def snapshot(keys, attempt=1, reason="", previous=""):
    return {
        "nodes": {key: {"status": "waiting"} for key in keys},
        "attempt": attempt,
        "rework": bool(reason),
        "reason": reason,
        "previous": previous,
    }


def mark(graph, key, status, note=""):
    node = graph["nodes"][key]
    if status == "running":
        node.clear()
        node["started"] = time.time()
    elif status != "retrying" and "started" in node:
        node["ended"] = time.time()
    node["status"] = status
    if note:
        node["note"] = note[:260]
    else:
        node.pop("note", None)


def agent_info(config):
    """Only the public identity of the actual connection belongs in the diagram."""
    return {k: config[k] for k in ("provider", "providerName", "model", "effort") if k in config}


def _stage_files(s):
    return [e["file"] for e in s["events"] if e["i"] == s["i"]]


def restart(s, previous=""):
    """Reset downstream stages on a new draft. Communications retries keep the draft."""
    files = _stage_files(s)
    if not previous and s.get("fix") and files:
        previous = files[-1]
    graph = snapshot(SHEET_NODES, len(files) + 1, s.get("fix", ""), previous)
    parser = (s.get("workflow") or {}).get("nodes", {}).get("parse")
    if parser and parser["status"] in ("done", "skipped"):
        graph["nodes"]["parse"] = parser
    elif s["spec"].get("parsed"):
        mark(graph, "parse", "skipped", "沿用已有设定")
    kind = blind_kind(s)
    if not kind:
        mark(graph, "blind", "skipped", "本阶段不需要盲审")
    if kind not in ("shape", "both"):
        mark(graph, "diversity", "skipped", "本阶段不比较角色骨相")
    s["workflow"] = graph
    return graph


def sheet(s):
    """Reconstruct only milestones evident in an older run or manually selected draft."""
    if s.get("workflow"):
        if s["status"] == "queued" and s["workflow"]["nodes"]["decide"]["status"] == "needs-review":
            return restart(s)
        return s["workflow"]
    graph = restart(s)
    status = s["status"]
    checkpoint = s.get("checkpoint")
    if status == "planning":
        mark(graph, "parse", "running")
    elif status == "generating":
        mark(graph, "draw", "running")
    elif s.get("pending"):
        mark(graph, "draw", "done")
        measured = (s.get("probe") or {}).get("file") == s["pending"]
        if measured:
            mark(graph, "measure", "done")
        mark(graph, "review" if measured else "measure", "running")
    elif status in ("done", "needs-review", "deciding") or checkpoint in ("diversity", "decision"):
        files = _stage_files(s)
        selected = s["accepted"].get(str(s["i"])) if status == "done" else None
        selected = selected or (files[-1] if files else "")
        event = next((e for e in s["events"] if e["i"] == s["i"] and e["file"] == selected), None)
        if event:
            graph["attempt"] = files.index(selected) + 1
            graph["previous"] = files[graph["attempt"] - 2] if graph["attempt"] > 1 else ""
            mark(graph, "draw", "done")
            mark(graph, "measure", "done" if event.get("measure") else "skipped")
            mark(graph, "review", "done" if event.get("score") else "skipped")
            mark(graph, "blind", "done" if event.get("blind") else "skipped")
            if checkpoint == "diversity" and status not in ("done", "needs-review"):
                mark(graph, "diversity", "running")
            else:
                own=event.get("identity_audit",{}).get("mode")=="self"
                mark(graph, "diversity", "done" if own or event.get("similar") else "skipped",
                     "已有角色 · 仅核对自身身份" if own else "")
                mark(graph, "decide", status if status in ("done", "needs-review") else "running")
    # Inferred milestones do not have timestamps.
    for node in graph["nodes"].values():
        node.pop("started", None)
    return graph


def interrupt(graph, status, ended=None):
    for node in graph["nodes"].values():
        if node["status"] in ACTIVE:
            node["status"] = status
            if ended:
                node["ended"] = ended


def decorate(data):
    """Normalize stale in-flight flags on a public copy, never on the durable journal."""
    for key, status in (("workflow", data["status"]), ("model_workflow", data.get("model_status"))):
        if key == "workflow":
            sheet(data)
        elif not data.get(key):
            if not status and not data.get("model_ready"):
                continue
            data[key] = snapshot(MODEL_NODES)
            if status == "ready" or (not status and data.get("model_ready")):
                mark(data[key], "decide", "done", "已有模型，未记录分节点进度")
        if status in ("paused", "failed"):
            data[key] = deepcopy(data[key])
            interrupt(data[key], status, data.get("updated"))


class ModelTracker:
    """Shared by the 3D graph's parallel branches, updated on the event loop only."""

    def __init__(self, publish):
        self.graph = snapshot(MODEL_NODES)
        self.publish = publish

    def emit(self):
        if self.publish:
            self.publish(deepcopy(self.graph))

    def agent(self, key):
        def attached(config):
            node = self.graph["nodes"][key]
            info = agent_info(config)
            if any(node.get(k) != v for k, v in info.items()):
                node.update(info)
                self.emit()

        return attached

    def rework(self, reason, local):
        self.graph.update(rework=True, reason=reason[:900], attempt=self.graph["attempt"] + 1)
        for key in ("modeler", "geometry", "shape", "identity", "vision", "decide", "repair"):
            self.graph["nodes"][key] = {"status": "waiting"}
        if local:
            mark(self.graph, "repair", "skipped", "本轮使用本地几何校正")

    @contextmanager
    def step(self, key):
        mark(self.graph, key, "running")
        self.emit()
        try:
            yield
        except asyncio.CancelledError:
            mark(self.graph, key, "paused")
            raise
        except Exception as exc:
            mark(self.graph, key, "failed", str(exc))
            raise
        else:
            if self.graph["nodes"][key]["status"] == "running":
                mark(self.graph, key, "done")
        finally:
            self.emit()


def static_graph(state, phase):
    """Report completed checks only after the static worker returns their evidence."""
    groups = (("recognize",), ("modeler",), ("geometry",), ("identity","face","vision"),
              ("decide",), ("archive",), ("publish",))
    n, status = state["round"], state["status"]
    reason = next(("、".join(row["failed"]) for row in reversed(state["history"]) if row["failed"]), "")
    keys = [key for group in groups for key in group] + ["repair"]
    graph = snapshot(keys, max(1,n), reason)
    graph.update(static=True, limit=state["limit"], rework=n>1 or phase=="repair")
    if phase == "repair":
        groups = groups[:5] + (("repair",),)
    if status == "passed":
        phase = "publish"
    for group in groups:
        current = phase in group
        for key in group:
            result = "done"
            if current:
                result = {"passed":"done", "running":"running", "stopped":"paused"}.get(status, "failed")
            mark(graph, key, result, state["note"] if current else "")
        if current:
            break
    if phase != "repair":
        mark(graph, "repair", "done" if n > 1 else "skipped" if status=="passed" else "waiting")
    return graph
