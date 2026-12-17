"""Validated, local configuration shared by the host and the pipeline."""
from pathlib import Path
import math

from tidekit.core.client_config import read_json
from tidekit.core.game_keys import GameKeys, node_name, parse_key

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = {
    "fishing_coastal": "MaaPetit_CoastalFishing",
    "fishing_river": "MaaPetit_RiverFishing",
    "beachcombing": "MaaPetit_Beachcombing",
}


def _validate(value, example, path):
    if isinstance(example, dict):
        if not isinstance(value, dict) or value.keys() != example.keys():
            delta = value.keys() ^ example.keys() if isinstance(value, dict) else []
            raise ValueError(f"{path} 配置字段不匹配 {sorted(delta)}")
        for key, default in example.items():
            _validate(value[key], default, f"{path}.{key}")
    elif type(example) is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{path} 需要有限数值")
    elif type(value) is not type(example):
        raise ValueError(f"{path} 类型应为 {type(example).__name__}")


def load_options(path: Path | None = None):
    example = read_json(ROOT / "config/suite_config.example.json")
    default = ROOT / "config/suite_config.json"
    cfg = read_json(path or default) if path or default.exists() else example
    _validate(cfg, example, "suite")
    if cfg["schema_version"] != 1 or cfg["selected_task"] not in ENTRIES:
        raise ValueError("配置版本或选定任务无效")
    runtime = cfg["runtime"]
    if runtime["focus_lost"] not in ("pause", "return", "background"):
        raise ValueError("focus_lost 无效")
    if runtime["display_profile"] not in ("Windowed16x9", "Fullscreen16x10"):
        raise ValueError("display_profile 无效")
    net = runtime["network_reconnect"]
    if not 30 <= cfg["start_timeout"] <= 900 or min(net["max_retries"], net["max_wait_seconds"]) < 0:
        raise ValueError("启动超时或重连参数超出范围")
    for key in cfg["game_keys"].values():
        parse_key(key)
    GameKeys(values=cfg["game_keys"]).movement()
    sea = cfg["tasks"]["fishing_coastal"]
    river = cfg["tasks"]["fishing_river"]
    if sea["patrol_profile"] not in ("contour_2d", "contour_2d_walk", "current", "no_sprint", "v0118", "v0117"):
        raise ValueError("海岸巡逻模式无效")
    if not (-40 <= sea["coast_offset_px"] <= 260 and 32 <= river["bank_offset_px"] <= 85
            and 1 <= river["max_spot_casts"] <= 16):
        raise ValueError("巡逻距离或河钓抛竿数超出范围")
    for name, params in cfg["tasks"].items():
        if params["env_mode"] not in ("profile", "active", "shadow"):
            raise ValueError(f"{name} 环境模式无效")
        count, duration = params["custom_target_catches"], params["custom_max_duration_minutes"]
        if not 0 <= params["max_catches"] <= 500 or min(count, duration) < 0:
            raise ValueError(f"{name} 数量或时长超出范围")
        if params["custom_stop"] and not (count or duration):
            raise ValueError(f"{name} 已启用自定义停止，请提供数量或时长")
        if name == "beachcombing":
            if params["strategy"] not in ("efficiency", "balanced", "thorough") or params["view"] not in ("top_down", "angled"):
                raise ValueError("赶海策略或视角无效")
        elif not (8 <= params["bite_timeout"] <= 40 and
                  (15 <= params["reel_timeout"] <= 60 if name == "fishing_coastal"
                   else 6 <= params["reel_timeout"] <= 30)):
            raise ValueError(f"{name} 超时时间超出范围")
        elif params["target_quality"] not in ("all", "gold_priority", "gold_only"):
            raise ValueError(f"{name} 鱼影筛选无效")
    return cfg


def overrides(cfg, task):
    runtime = cfg["runtime"]
    params = cfg["tasks"][task].copy()
    params.pop("close_game")
    nodes = {
        ENTRIES[task]: params,
        "MaaPetit_FocusLost": {"mode": runtime["focus_lost"]},
        "MaaPetit_DisplayProfile": {"profile": runtime["display_profile"]},
        "MaaPetit_NetworkReconnect": runtime["network_reconnect"],
        "MaaPetit_StartGame": {"timeout": cfg["start_timeout"]},
    }
    for name, key in cfg["game_keys"].items():
        nodes[node_name(name)] = {"action": name, "key": key}
    return {node: {"custom_action_param": value} for node, value in nodes.items()}
