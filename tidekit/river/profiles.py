"""River-only tuning. Keep the legacy defaults fixed; tune individual entries below."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from types import MappingProxyType

from tidekit.core.client_config import resolve_env_mode


@dataclass(frozen=True)
class NightRecovery:
    """Fallback for patchy night water, not a separate weather classifier."""

    min_grass: float = 0.16
    max_seed: float = 0.10
    fill_below: float = 0.16
    twilight_votes: int = 12
    sweep_steps: int = 6
    leg_limit: int = 2
    cv_retry_s: tuple[float, float] = (5.0, 12.0)

    def applies(self, day: float, night: float, seed: float, water: float) -> bool:
        return (
            day < 0.03 and night >= self.min_grass and seed < self.max_seed
            and (water < self.fill_below or seed < 0.03)
        )


@dataclass(frozen=True)
class NightPatrol:
    """Night navigation limits and CV tuning for the normal (non-patchy) bank."""

    idle_s: float = 7.0
    idle_frames: int = 12
    cv_retry_s: tuple[float, float] = (1.5, 6.0)
    cv_repeat_window_s: float = 10.0
    rear_y: int = 485
    rear_reach: float = 0.77


@dataclass(frozen=True)
class WaterFill:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]
    bg: tuple[int, int]
    br_min: int
    min_high: int = 0
    max_high: int = 255


DIM_SNOW_NAMES = frozenset(("twilight_snow_ground", "night_snow_ground"))
EVENING_SNOW_NAMES = DIM_SNOW_NAMES | {"dusk_snow_ground"}
SNOW_GROUND_NAMES = EVENING_SNOW_NAMES | {"day_snow_ground"}


@dataclass(frozen=True)
class RiverProfile:
    name: str
    ai_confidence: float = 0.22
    empty_box_min_px: int | None = None
    cv_body_check: bool = False
    cv_rear_y: int | None = None
    cv_far_dx: int | None = None
    straight_start_s: float = 0.22
    crop_after_s: float | None = None
    crop_interval_s: float = 1.0
    crop_confidence: float = 0.48
    aim_timeout_s: float = 2.60
    confirm_fast_hit: bool = False
    bite_limit_s: float = 9.4
    strong_coverage: float = 0.70
    watch_start_s: float = 7.2
    settled_float_grace: bool = False
    repeat_guard_s: float = 0.0
    cv_retry_s: tuple[float, float] | None = None
    recover_bank: bool = False
    twilight_fill_below: float = 0.0
    twilight_sweep_steps: int | None = None
    twilight_night_frames: int = 4
    twilight_leg_limit: int = 0
    twilight_wall_step: int = 0
    night_recovery: NightRecovery | None = None
    night_patrol: NightPatrol | None = None
    water_fill: WaterFill | None = None
    rain_confirm_frames: int = 1
    rain_radius_px: int = 32

    @property
    def snow_ground(self) -> bool:
        return self.name in SNOW_GROUND_NAMES

    @property
    def warm_snow(self) -> bool:
        # Retain the warm-bank and zoom guards through mixed sunset / blue shade.
        return self.name in EVENING_SNOW_NAMES

    @property
    def dim_snow(self) -> bool:
        return self.name in DIM_SNOW_NAMES


UNCONFIRMED = RiverProfile("unconfirmed")
_SNOW_DAY = RiverProfile(
    "day_snow", empty_box_min_px=2200, cv_body_check=True,
    straight_start_s=0.22, crop_after_s=5.0, crop_interval_s=1.0,
    crop_confidence=0.48, confirm_fast_hit=True, settled_float_grace=True,
    repeat_guard_s=1.2, cv_retry_s=(4.0, 12.0), recover_bank=True,
)
_SNOW_DUSK = replace(
    _SNOW_DAY, name="dusk_snow_ground", straight_start_s=0.15,
    crop_after_s=2.4, crop_interval_s=0.90, crop_confidence=0.48,
)
_SNOW_TWILIGHT = replace(
    _SNOW_DUSK, name="twilight_snow_ground", twilight_sweep_steps=6,
    crop_after_s=2.0,
)
PROFILES = MappingProxyType({
    "day_sunny": RiverProfile(
        "day_sunny", empty_box_min_px=2400, cv_rear_y=440, cv_far_dx=380,
        straight_start_s=0.18, crop_after_s=3.8, crop_interval_s=0.85,
        crop_confidence=0.52, confirm_fast_hit=True, settled_float_grace=True,
        repeat_guard_s=1.2, recover_bank=True,
    ),
    "day_snow": _SNOW_DAY,
    # Snow on the ground changes the bank and water colours. Keep the tested cast timing.
    "day_snow_ground": replace(
        _SNOW_DAY, name="day_snow_ground", straight_start_s=0.15,
        crop_after_s=2.8, crop_interval_s=0.90,
    ),
    # Same dry-bank, braking and slow-bite guards. Look for small silhouettes
    # at a second scale a little earlier in the low-contrast olive pools.
    "dusk_snow_ground": _SNOW_DUSK,
    "twilight_snow_ground": _SNOW_TWILIGHT,
    "night_snow_ground": replace(
        _SNOW_TWILIGHT, name="night_snow_ground", twilight_sweep_steps=4,
        night_patrol=NightPatrol(idle_s=5.5, idle_frames=8), cv_retry_s=None,
    ),
    "day_overcast": RiverProfile(
        "day_overcast", recover_bank=True, repeat_guard_s=1.2, crop_after_s=4.2,
        crop_confidence=.48, water_fill=WaterFill((69, 78, 49), (87, 219, 174), (-44, 5), 20),
    ),
    "day_rain": RiverProfile(
        "day_rain", recover_bank=True, repeat_guard_s=1.2, crop_after_s=5.,
        crop_confidence=.52, cv_retry_s=(4., 12.), rain_confirm_frames=2,
        water_fill=WaterFill((78, 78, 49), (93, 219, 174), (-27, 5), 27),
    ),
    "dusk": RiverProfile(
        "dusk", recover_bank=True, repeat_guard_s=1.2, crop_after_s=4.2,
        crop_confidence=.48, water_fill=WaterFill((45, 78, 49), (96, 219, 174), (-54, 12), -10, max_high=136),
    ),
    "twilight": RiverProfile(
        "twilight", water_fill=WaterFill((84, 78, 49), (101, 219, 174), (-13, 19), 26, min_high=106),
        twilight_fill_below=0.18, twilight_sweep_steps=6,
        twilight_night_frames=16, twilight_leg_limit=2, twilight_wall_step=150,
        recover_bank=True, cv_rear_y=440, repeat_guard_s=1.2,
    ),
    "night": RiverProfile("night", night_recovery=NightRecovery(), night_patrol=NightPatrol()),
})


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "river_env_profiles.json"


def _fill_override(base, raw):
    if not isinstance(raw, dict):
        return base
    changes = {}
    for key, limits in (("lower", (179, 255, 255)), ("upper", (179, 255, 255)), ("bg", (255, 255))):
        value = raw.get(key)
        if (isinstance(value, list) and len(value) == len(limits)
                and all(type(x) is int and (-255 if key == "bg" else 0) <= x <= limit
                        for x, limit in zip(value, limits))):
            changes[key] = tuple(value)
    for key in ("min_high", "max_high", "br_min"):
        value = raw.get(key)
        if type(value) is int and (-255 if key == "br_min" else 0) <= value <= 255:
            changes[key] = value
    result = replace(base, **changes)
    if (result.min_high > result.max_high or result.bg[0] > result.bg[1]
            or any(a > b for a, b in zip(result.lower, result.upper))):
        return base
    return result


def load_river_settings(path=CONFIG_PATH, *, mode_override=None):
    """One immutable snapshot per patrol. Legacy night and both tested day buckets are sealed."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] not in (1, 2) or not isinstance(data.get("profiles", {}), dict)):
            data = {}
    except (OSError, ValueError, TypeError, RecursionError):
        data = {}
    result = dict(PROFILES)
    if resolve_env_mode(data, mode_override) == "shadow":
        result["dusk"] = RiverProfile("dusk")
        result["twilight"] = replace(PROFILES["twilight"], water_fill=None)
        return MappingProxyType(result), "shadow"
    for name, raw in data.get("profiles", {}).items():
        profile = PROFILES.get(name)
        if not profile or not profile.water_fill or not isinstance(raw, dict):
            continue
        changes = {"water_fill": _fill_override(profile.water_fill, raw.get("water_fill"))}
        if name != "twilight":
            for key, lo, hi in (("repeat_guard_s", 0, 10), ("crop_after_s", 1, 20), ("crop_confidence", .3, .85)):
                v = raw.get(key)
                if type(v) in (int, float) and lo <= v <= hi:
                    changes[key] = float(v)
            if type(raw.get("recover_bank")) is bool:
                changes["recover_bank"] = raw["recover_bank"]
        if name == "day_rain":
            for key, lo, hi in (("rain_confirm_frames", 1, 3), ("rain_radius_px", 8, 48)):
                v = raw.get(key)
                if type(v) is int and lo <= v <= hi:
                    changes[key] = v
            retry = raw.get("cv_retry_s")
            if (isinstance(retry, list) and len(retry) == 2 and all(type(x) in (float, int) for x in retry)
                    and 0 < retry[0] <= retry[1] <= 60):
                changes["cv_retry_s"] = tuple(map(float, retry))
        result[name] = replace(profile, **changes)
    return MappingProxyType(result), "active"


@dataclass
class RiverEnvironment:
    """Per run. Only a patrol frame may commit a new observation."""

    active: RiverProfile = UNCONFIRMED
    observed: str | None = None
    evidence: str = ""
    pending: str | None = None
    streak: int = 0
    weak_night: bool = False
    patchy_night: bool = False
    profiles: MappingProxyType = field(default_factory=lambda: PROFILES)
    env_mode: str = "active"
    legacy: str | None = None
    proposed: str | None = None

    @classmethod
    def from_config(cls, path=CONFIG_PATH, *, mode_override=None):
        profiles, mode = load_river_settings(path, mode_override=mode_override)
        return cls(profiles=profiles, env_mode=mode)

    @property
    def recovery(self) -> NightRecovery | None:
        return self.active.night_recovery if self.patchy_night else None

    def awaiting_night(self) -> bool:
        """Include this patrol vote, without committing during segmentation."""
        if self.active.name != "twilight" or self.observed != "night":
            return False
        votes = self.streak + 1 if self.pending == "night" else 1
        return votes < (self.active.twilight_night_frames if self.weak_night else 4)

    def select(self) -> RiverProfile:
        candidate = self.observed
        if not candidate or candidate == self.active.name:
            self.pending, self.streak = None, 0
            return self.active
        waiting = self.awaiting_night()
        # A thin strip of visible water can momentarily trip the twilight fallback.
        recovery = self.recovery
        votes = recovery.twilight_votes if recovery and candidate == "twilight" else 4
        self.streak = self.streak + 1 if self.pending == candidate else 1
        self.pending = candidate
        if self.active is UNCONFIRMED or (self.streak >= votes and not waiting):
            self.active = self.profiles[candidate]
            self.pending, self.streak = None, 0
        return self.active
