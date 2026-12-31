"""Read the two role controls from ACP v1 session options, including older model lists."""

from dataclasses import dataclass


def _items(rows):
    if isinstance(rows, list):
        yield from (row for row in rows if isinstance(row, dict))


def _choices(rows, key="value"):
    choices = {}
    for group in _items(rows):
        for item in _items(group.get("options", [group])):
            value, name = item.get(key), item.get("name")
            if isinstance(value, str) and value and value.isprintable():
                choices.setdefault(
                    value, name if isinstance(name, str) and name else value
                )
    return choices


@dataclass
class Selector:
    config_id: str | None
    current: str
    choices: dict[str, str]

    def public(self):
        return [{"value": value, "name": name} for value, name in self.choices.items()]


def _selectors(session):
    model = effort = None
    for option in _items(session.get("configOptions")):
        key = option.get("id")
        if (
            not isinstance(key, str)
            or not key
            or option.get("type", "select") != "select"
        ):
            continue
        category = option.get("category")
        current = option.get("currentValue")
        selector = Selector(
            key,
            current if isinstance(current, str) else "",
            _choices(option.get("options")),
        )
        # Older adapters omit categories. Never take a config ID from the webview.
        normalized = key.lower().replace("-", "_")
        if category == "model" or (
            not category and normalized in ("model", "model_id")
        ):
            model = model or selector
        elif category == "thought_level" or (
            category in (None, "", "model_config")
            and normalized
            in (
                "thought_level",
                "thinking_level",
                "effort",
                "reasoning_effort",
                "reasoningeffort",
                "model_reasoning_effort",
            )
        ):
            effort = effort or selector
    legacy = session.get("models")
    if not model and isinstance(legacy, dict):
        current = legacy.get("currentModelId")
        model = Selector(
            None,
            current if isinstance(current, str) else "",
            _choices(legacy.get("availableModels"), "modelId"),
        )
    return model, effort


async def configure_session(rpc, session, model="", effort=""):
    """Set model first. Its reply determines which reasoning levels are still valid."""
    if not isinstance(session, dict):
        raise RuntimeError("Agent 未返回有效的会话配置")  # noqa: TRY004 - protocol error
    selectors = _selectors(session)
    for index, (value, label) in enumerate(((model, "模型"), (effort, "推理强度"))):
        option = selectors[index]
        if not value or (option and value == option.current):
            continue
        if not option or value not in option.choices:
            raise ValueError(
                f"当前 Agent 不支持{label}「{value}」，请在 Agent 配置中重新选择"
            )
        if option.config_id is None:
            reply = await rpc(
                "session/set_model", sessionId=session["sessionId"], modelId=value
            )
            session["models"]["currentModelId"] = value
        else:
            reply = await rpc(
                "session/set_config_option",
                sessionId=session["sessionId"],
                configId=option.config_id,
                value=value,
            )
        if isinstance(reply, dict) and "configOptions" in reply:
            session["configOptions"] = reply["configOptions"]
        selectors = _selectors(session)
        # The response replaces all controls. A changed effort can also reset the model.
        if model and (not selectors[0] or selectors[0].current != model):
            raise RuntimeError(f"Agent 未应用模型「{model}」，请重新连接后选择")
        if index == 1 and (not selectors[1] or selectors[1].current != effort):
            raise RuntimeError(f"Agent 未应用推理强度「{effort}」，请重新连接后选择")
    selected, level = selectors
    return {
        "models": selected.public() if selected else [],
        "currentModel": selected.current if selected else "",
        "efforts": level.public() if level else [],
        "currentEffort": level.current if level else "",
    }
