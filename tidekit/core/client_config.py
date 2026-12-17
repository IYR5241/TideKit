from __future__ import annotations

import json
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_env_mode(config: dict, mode_override: str | None) -> str:
    """The task's 'profile' setting delegates to the module's saved mode."""
    if mode_override in ("active", "shadow"):
        return mode_override
    return "shadow" if config.get("env_mode") == "shadow" else "active"


def parse_custom_param(payload, label: str = "参数") -> dict:
    value = json.loads(payload or "{}") if isinstance(payload, str) else payload
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label}必须是对象。")
    return value


def node_action_params(context, name: str) -> dict:
    node = context.get_node_data(name) or {}
    action = node.get("action", {})
    value = (action.get("param", {}).get("custom_action_param", {}) if isinstance(action, dict)
             else node.get("custom_action_param", {}))
    return parse_custom_param(value, f"{name} 的动作参数")


def suite_config(root: Path) -> dict:
    file = root / "config/suite_config.json"
    return read_json(file if file.exists() else root / "config/suite_config.example.json")
