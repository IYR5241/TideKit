"""海岸海钓专用参数。只改 environments 下的目标桶，禁止用 defaults 做单桶调优。

导入时仅构造不可变 R2 基线。仅海岸任务显式读盘，不缓存、不写回、不读取系统时间。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

from tidekit.core.client_config import resolve_env_mode


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "coastal_env_profiles.json"
SCHEMA_VERSION = 2
HsvRange = tuple[int, int, int, int, int, int]


def _bounded(value, low, high):
    return field(default=value, metadata={"bounds": (low, high)})


def _hsv(value: HsvRange, h_min: int, h_max: int):
    return field(default=value, metadata={"hue": (h_min, h_max)})


@dataclass(frozen=True)
class RedLineParams:
    """红线与控线。"""

    high_vivid_hsv: HsvRange = _hsv((166, 110, 140, 179, 255, 255), 155, 179)
    pure_vivid_hsv: HsvRange = _hsv((0, 130, 150, 2, 255, 255), 0, 6)
    warm_vivid_hsv: HsvRange = _hsv((3, 140, 175, 8, 255, 255), 0, 15)
    high_aa_hsv: HsvRange = _hsv((170, 68, 165, 179, 255, 255), 155, 179)
    pure_aa_hsv: HsvRange = _hsv((0, 80, 175, 2, 255, 255), 0, 6)
    warm_aa_hsv: HsvRange = _hsv((3, 72, 175, 10, 139, 255), 0, 15)
    warm_redness_min: int = _bounded(38, 20, 85)
    hit_samples_min: int = _bounded(22, 14, 40)
    ridge_min: float = _bounded(40.0, 20, 90)
    flank_ratio_max: float = _bounded(0.18, 0.02, 0.35)
    ridge_enabled: bool = True
    ridge_confirm_frames: int = _bounded(2, 2, 4)
    ridge_hsv: HsvRange = _hsv((0, 72, 145, 10, 255, 255), 0, 15)
    ridge_core_hsv: HsvRange = _hsv((0, 80, 145, 8, 255, 255), 0, 12)
    ridge_core_pixels_min: int = _bounded(24, 12, 60)
    ridge_tophat_min: int = _bounded(28, 12, 70)
    ridge_redness_min: int = _bounded(43, 22, 90)
    ridge_delta_min: int = _bounded(36, 15, 80)
    ridge_good_min: int = _bounded(22, 14, 32)
    ridge_core_min: int = _bounded(15, 8, 32)
    ridge_core_ratio: float = _bounded(0.55, 0.3, 0.95)
    ridge_median_min: int = _bounded(42, 22, 95)
    initial_lift_s: float = _bounded(1.3, 1.1, 1.5)
    no_red_poll_ms: int = _bounded(35, 15, 65)


@dataclass(frozen=True)
class FishDetectParams:
    """鱼影与在线灵敏度。"""

    initial_scale: float = _bounded(1.0, 0.78, 1.35)
    min_scale: float = _bounded(0.78, 0.65, 1)
    gold_min_scale: float = _bounded(0.85, 0.7, 1)
    max_scale: float = _bounded(1.35, 1, 1.65)
    relax_after_s: float = _bounded(22.0, 8, 120)
    relax_interval_s: float = _bounded(14.0, 5, 90)
    relax_step: float = _bounded(0.06, 0.01, 0.15)
    ai_conf: float = _bounded(0.2, 0.16, 0.45)
    ai_conf_min: float = _bounded(0.16, 0.12, 0.35)
    ai_conf_max: float = _bounded(0.45, 0.25, 0.65)
    ai_gold_conf: float = _bounded(0.26, 0.2, 0.55)
    crop_enabled: bool = True
    crop_conf: float = _bounded(0.48, 0.3, 0.85)
    crop_fp_window_s: float = _bounded(180.0, 30, 600)
    crop_after_s: float = _bounded(4.0, 1, 20)
    crop_interval_s: float = _bounded(1.2, 0.4, 4)
    crop_fast_after_s: float = _bounded(12.0, 3, 60)
    crop_fast_interval_s: float = _bounded(0.75, 0.3, 4)
    dark_reference_v: float = _bounded(110.0, 70, 180)
    primary_g_drop: float = _bounded(8.5, 4, 20)
    day_v_drop: float = _bounded(16.0, 6, 32)
    gold_v_boost: float = _bounded(24.0, 10, 50)
    dusk_rb_min: float = _bounded(0.48, 0.3, 0.9)
    dusk_s_boost: float = _bounded(16.0, 6, 36)
    night_v_max: float = _bounded(88.0, 55, 120)
    night_v_boost: float = _bounded(6.0, 3, 16)
    rain_confirm_frames: int = _bounded(1, 1, 3)
    rain_radius_px: int = _bounded(32, 8, 48)


@dataclass(frozen=True)
class VerifyParams:
    """双帧与多视角验证。"""

    fast_enabled: bool = False
    strong_conf: float = _bounded(65.0, 45, 95)
    brake_conf: float = _bounded(70.0, 45, 99)
    stopped_conf: float = _bounded(75.0, 55, 99)
    single_conf: float = _bounded(81.0, 55, 99)
    stopped_shift_px: float = _bounded(28.0, 8, 45)
    single_shift_px: float = _bounded(22.0, 8, 40)
    fp_window_s: float = _bounded(180.0, 30, 600)
    first_match_px: float = _bounded(95.0, 45, 140)
    yaw_match_px: float = _bounded(150.0, 70, 210)
    crop_yaw_match_px: float = _bounded(110.0, 60, 160)
    yaw_attempts: int = _bounded(2, 1, 4)


@dataclass(frozen=True)
class AimParams:
    """拉远、重锚与实线保护。"""

    zoom_window_s: float = _bounded(1.0, 0.5, 1.6)
    zoom_rescan_s: float = _bounded(0.18, 0.09, 0.3)
    snap_radius_px: float = _bounded(210.0, 120, 265)
    radial_perp_px: float = _bounded(78.0, 58, 125)
    radial_area_ratio: float = _bounded(0.22, 0.1, 0.6)
    radial_conf: float = _bounded(55.0, 35, 90)
    extended_conf: float = _bounded(70.0, 45, 98)
    zoom_hint_conf: float = _bounded(55.0, 35, 90)
    zoom_lock_coverage: float = _bounded(0.68, 0.5, 0.95)
    zoom_lock_transitions: int = _bounded(10, 2, 18)
    zoom_lock_distance_px: float = _bounded(95.0, 45, 140)
    zoom_hint_distance_px: float = _bounded(38.0, 15, 70)
    zoom_hint_coverage: float = _bounded(0.78, 0.55, 1)
    zoom_hint_transitions: int = _bounded(8, 2, 16)


@dataclass(frozen=True)
class PatrolParams:
    """巡逻复跑。"""

    stable_heading_deg: float = _bounded(13.0, 4, 24)
    resume_ticks: int = _bounded(2, 1, 6)
    soft_brake_ticks: int = _bounded(3, 1, 5)
    retry_no_glow_s: float = _bounded(1.5, 1, 3)


@dataclass(frozen=True)
class PierParams:
    """码头定位与归岸。"""

    entry_inliers: int = _bounded(12, 10, 30)
    align_inliers: int = _bounded(11, 10, 30)
    pose_timeout_s: float = _bounded(11.0, 6, 18)
    return_cap_s: float = _bounded(4.5, 3, 7)


@dataclass(frozen=True)
class ProfileMeta:
    label: str
    status: str
    locked: bool
    notes: str


@dataclass(frozen=True)
class CoastalEnvProfile:
    bucket: str
    meta: ProfileMeta
    red_line: RedLineParams = RedLineParams()
    fish_detect: FishDetectParams = FishDetectParams()
    verify: VerifyParams = VerifyParams()
    aim: AimParams = AimParams()
    patrol: PatrolParams = PatrolParams()
    pier: PierParams = PierParams()


# No scene has been accepted yet. Never borrow a tuned daytime profile.
BASELINE = CoastalEnvProfile("unclassified", ProfileMeta("未判定", "R2", True, ""))
_GROUPS = tuple(f.name for f in fields(BASELINE) if f.name not in ("meta", "bucket"))
_META = {
    "day_bright": ProfileMeta("晴朗白天", "R2", True, "保留 R2 白天基线。维护其他桶时不要改这里。"),
    "day_overcast": ProfileMeta("阴天 / 柔光白天", "R2", True, "停步复用要求两帧均达 82 分，另一路仍为 81 分。"),
    "day_rain": ProfileMeta("白天降雨", "P3", False, "独立标定，保持多视角验证。"),
    "day_snow": ProfileMeta("白天降雪", "P3", False, "独立标定，保持多视角验证。"),
    "sunset_warm": ProfileMeta("日出 / 黄昏暖光", "P3", False, "独立标定，保持多视角验证。"),
    "night_bright": ProfileMeta("亮夜 / 月光", "P3", False, "独立标定，保持多视角验证。"),
    "night_dark": ProfileMeta("暗夜", "P3", False, "独立标定，保持多视角验证。"),
}


def _dim_light(floor, reference, green_drop, night_max):
    return {
        "red_line": {
            "high_vivid_hsv": (166, 110, floor, 179, 255, 255),
            "pure_vivid_hsv": (0, 126, floor+3, 2, 255, 255),
            "high_aa_hsv": (170, 78, floor+12, 179, 255, 255),
            "pure_aa_hsv": (0, 85, floor+12, 2, 255, 255),
            "warm_redness_min": 42,
            "ridge_hsv": (0, 78, floor, 10, 255, 255),
            "ridge_core_hsv": (0, 90, floor, 8, 255, 255),
        },
        "fish_detect": dict(dark_reference_v=reference, primary_g_drop=green_drop,
                            day_v_drop=9, night_v_max=night_max, night_v_boost=4),
        "verify": {"fast_enabled": False},
    }


_CALIBRATED = {
    "day_bright": {"verify": dict(fast_enabled=True)},
    "day_overcast": {"verify": dict(fast_enabled=True, stopped_conf=82)},
    "day_rain": {
        "red_line": dict(warm_redness_min=42, ridge_confirm_frames=3),
        "fish_detect": dict(dark_reference_v=140, primary_g_drop=8.5, day_v_drop=17,
                            rain_confirm_frames=2, rain_radius_px=32),
        "verify": dict(fast_enabled=False, stopped_conf=82),
    },
    "day_snow": {
        "red_line": dict(warm_redness_min=42),
        "fish_detect": dict(dark_reference_v=140, primary_g_drop=8.8, day_v_drop=16, gold_v_boost=28),
        "verify": dict(fast_enabled=False, stopped_conf=82),
    },
    "sunset_warm": {
        "red_line": dict(high_vivid_hsv=(166, 110, 122, 179, 255, 255),
                         pure_vivid_hsv=(0, 126, 125, 2, 255, 255),
                         warm_redness_min=49, flank_ratio_max=.15,
                         ridge_hsv=(0, 78, 122, 10, 255, 255),
                         ridge_core_hsv=(0, 90, 122, 8, 255, 255),
                         ridge_tophat_min=34, ridge_delta_min=43),
        "fish_detect": dict(dark_reference_v=112, primary_g_drop=7.4, day_v_drop=10,
                            dusk_rb_min=.43, dusk_s_boost=14),
        "verify": dict(fast_enabled=False),
    },
    "night_bright": _dim_light(127, 106, 5.2, 109),
    "night_dark": _dim_light(126, 88, 5.0, 86),
}
DEFAULT_CONFIG = {
    "schema_version": SCHEMA_VERSION,
    "env_mode": "active",
    "defaults": {key: asdict(getattr(BASELINE, key)) for key in _GROUPS},
    "environments": {
        bucket: {"meta": asdict(meta), **_CALIBRATED[bucket]} for bucket, meta in _META.items()
    },
}


def _valid_value(spec, value) -> bool:
    default = spec.default
    if isinstance(default, tuple):
        if not isinstance(value, (list, tuple)) or len(value) != 6 or any(type(x) is not int for x in value):
            return False
        h0, s0, v0, h1, s1, v1 = value
        low, high = spec.metadata["hue"]
        return low <= h0 <= h1 <= high and 35 <= s0 <= s1 <= 255 and 80 <= v0 <= v1 <= 255
    if type(default) is bool:
        return type(value) is bool
    if type(default) is int and type(value) is not int:
        return False
    low, high = spec.metadata["bounds"]
    return type(value) in (int, float) and low <= value <= high  # Also rejects NaN and infinities.


def _merge_group(base, raw: dict, path: str, issues: list[str]):
    """Merge one flat group. Only validated scalars and immutable HSV tuples can escape."""
    values = {}
    specs = {f.name: f for f in fields(base)}
    for key, value in raw.items():
        spec = specs.get(key)
        if spec is None or not _valid_value(spec, value):
            issues.append(f"{path}.{key}")
            continue
        values[key] = type(spec.default)(value)
    result = replace(base, **values)
    if isinstance(result, FishDetectParams):
        for keys in (
            ("min_scale", "initial_scale", "max_scale"),
            ("ai_conf_min", "ai_conf", "ai_conf_max"),
            ("crop_after_s", "crop_fast_after_s"),
            ("crop_fast_interval_s", "crop_interval_s"),
        ):
            ordered = [getattr(result, k) for k in keys]
            if ordered != sorted(ordered):
                issues.append(f"{path}.{'/'.join(keys)}")
                result = replace(result, **{k: getattr(base, k) for k in keys})
    if isinstance(result, RedLineParams):
        outer, core = result.ridge_hsv, result.ridge_core_hsv
        if any(max(outer[i], core[i]) > min(outer[i + 3], core[i + 3]) for i in range(3)):
            issues.append(f"{path}.ridge_hsv/ridge_core_hsv")
            result = replace(result, ridge_hsv=base.ridge_hsv, ridge_core_hsv=base.ridge_core_hsv)
    return result


def _section(parent: dict, key: str, path: str, issues: list[str]) -> dict:
    value = parent.get(key, {})
    if isinstance(value, dict):
        return value
    issues.append(path)
    return {}


def _merge_profile(base: CoastalEnvProfile, raw: dict, path: str, issues: list[str]) -> CoastalEnvProfile:
    changes = {}
    for group in raw:
        if group == "meta" and path != "defaults":
            continue
        if group not in _GROUPS:
            issues.append(f"{path}.{group}")
            continue
        group_path = f"{path}.{group}"
        params = _section(raw, group, group_path, issues)
        changes[group] = _merge_group(getattr(base, group), params, group_path, issues)
    return replace(base, **changes)


def load_coastal_settings(
    path: Path = CONFIG_PATH, *, mode_override=None, log: Callable[[str], None] | None = None,
) -> tuple[Mapping[str, CoastalEnvProfile], str]:
    """Read once per task. Invalid leaves inherit from the preceding valid layer."""
    issues: list[str] = []
    try:
        data = Path(path).read_bytes()
        raw = json.loads(data.decode("utf-8-sig"))
        version = raw.get("schema_version") if isinstance(raw, dict) else None
        if type(version) is not int or version not in (1, SCHEMA_VERSION):
            raise ValueError("schema_version")
        source = f"sha256={sha256(data).hexdigest()[:12]}"
    except (OSError, ValueError, RecursionError, TypeError) as exc:
        problem = type(exc).__name__
        if isinstance(exc, json.JSONDecodeError):
            problem += f" 第 {exc.lineno} 行第 {exc.colno} 列"
        elif str(exc) == "schema_version":
            problem = "schema_version 不匹配"
        source = f"内置标定回退({problem})"
        raw = DEFAULT_CONFIG
    issues.extend(k for k in raw if k not in ("schema_version", "env_mode", "notes", "defaults", "environments"))
    mode = resolve_env_mode(raw, mode_override)
    defaults = _section(raw, "defaults", "defaults", issues)
    base = _merge_profile(BASELINE, defaults, "defaults", issues)
    sections = _section(raw, "environments", "environments", issues)
    profiles = {}
    for bucket, builtin in DEFAULT_CONFIG["environments"].items():
        # Always start from the same frozen base, never the previous bucket.
        # Preserve the R2 opt-in and overcast exception even for incomplete files.
        prefix = f"environments.{bucket}"
        block = _section(sections, bucket, prefix, issues)
        meta = _section(block, "meta", f"{prefix}.meta", issues)
        valid_meta = {}
        for key, value in meta.items():
            if key in builtin["meta"] and type(value) is type(builtin["meta"][key]):
                valid_meta[key] = value
            else:
                issues.append(f"{prefix}.meta.{key}")
        locked = _META[bucket].locked
        start = replace(BASELINE if locked else base, bucket=bucket, meta=_META[bucket])
        if not locked and mode == "shadow":
            # Legacy non-daytime buckets all used unmodified R2 groups.
            profiles[bucket] = replace(BASELINE, bucket=bucket, meta=_META[bucket])
            continue
        start = _merge_profile(start, builtin, prefix, issues)
        if locked:
            profiles[bucket] = start
            continue
        start = replace(start, meta=replace(_META[bucket], **valid_meta))
        profiles[bucket] = _merge_profile(start, block, prefix, issues)
    issues.extend(f"environments.{k}" for k in sections if k not in profiles)
    if log is not None:
        fast = ",".join(k for k, p in profiles.items() if p.verify.fast_enabled) or "无"
        warning = ""
        if issues:
            paths = ", ".join(ascii(key) for key in issues[:6])
            warning = f"，回退或忽略 {len(issues)} 项（{paths[:320]}）"
        log(f"海岸环境配置 {path}，{source}，schema={raw['schema_version']}，env_mode={mode}，共 {len(profiles)} 桶，双帧开启={fast}{warning}")
    return MappingProxyType(profiles), mode


def load_coastal_env_profiles(path: Path = CONFIG_PATH, *, log=None) -> Mapping[str, CoastalEnvProfile]:
    """Compatibility API for tools reading only profile values."""
    return load_coastal_settings(path, log=log)[0]


class CoastalEnvironmentSelector:
    """Accept only idle coastal observations. A pause or a rejected scene cannot earn dwell time."""

    SAMPLE_INTERVAL_S = 1.0
    MAX_GAP_S = 3.0
    STABLE_S = 6.0
    MIN_SAMPLES = 4

    def __init__(self, profiles: Mapping[str, CoastalEnvProfile], log: Callable[[str], None], *, env_mode="active"):
        self.profiles = profiles
        self.env_mode = env_mode
        self._last_shadow = None
        self.log = log
        self.profile = BASELINE
        self._last_sample: float | None = None
        self.invalidate()

    def invalidate(self) -> None:
        """Discard candidate evidence without disturbing the current lock."""
        self.confirmed = False
        self._candidate: str | None = None
        self._since = 0.0
        self._count = 0

    def due(self, now: float) -> bool:
        return self.profile is BASELINE or self._last_sample is None or now - self._last_sample >= self.SAMPLE_INTERVAL_S

    def observe(self, frame, ocean_mask, now: float, *, safe: bool) -> bool:
        """Return True only on initial lock or a committed change. No captures or inference."""
        if not safe:
            self.invalidate()
            return False
        if not self.due(now):
            return False
        if self._last_sample is not None and now - self._last_sample > self.MAX_GAP_S:
            self.invalidate()
        self._last_sample = now

        # Keep configuration-only imports independent of OpenCV and the task runtime.
        import numpy as np
        from tidekit.coastal.samples import _scene_lighting_metrics_v2
        from tidekit.vision.env_optical_features import optical_log

        if (
            not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] not in (3, 4) or frame.dtype != np.uint8
            or not isinstance(ocean_mask, np.ndarray) or ocean_mask.ndim != 2 or ocean_mask.shape[:2] != frame.shape[:2]
            or np.count_nonzero(ocean_mask) < 15000
        ):
            self.invalidate()
            return False
        sample = _scene_lighting_metrics_v2(frame)
        if sample is None:
            self.invalidate()
            return False
        proposed, legacy, mean_v, features = sample
        bucket = legacy if self.env_mode == "shadow" else proposed
        if bucket not in self.profiles or not 20.0 <= mean_v <= 250.0:
            self.invalidate()
            return False
        details = f"env={bucket} legacy={legacy} proposed={proposed} {optical_log(features)}"
        if self.env_mode == "shadow" and proposed != self._last_shadow:
            self.log(f"海岸环境 shadow {details}")
            self._last_shadow = proposed
        previous = self.profile.bucket
        if bucket == previous:
            self.invalidate()
            self.confirmed = True
            return False
        self.confirmed = False
        if self.profile is not BASELINE:
            if self._candidate != bucket:
                self._candidate, self._since, self._count = bucket, now, 0
            self._count += 1
            if self._count < self.MIN_SAMPLES or now - self._since < self.STABLE_S:
                return False
            message = f"海岸光照环境切换：{previous} -> {bucket}"
        else:
            message = "海岸初始光照"
        self.profile = self.profiles[bucket]
        self.invalidate()
        self.confirmed = True
        self.log(f"{message} {details}")
        return True
