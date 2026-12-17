"""Registration-free OpenCV vision helpers for top-down coastal patrol fishing.

Provides four geometry- and optics-based detectors normalized to 1280x720:
1. `segment_open_ocean`: Segments deep fish-bearing ocean (strongly red-absorbed
   high-saturation cyan-blue water) while rejecting shallow green coral flats,
   dry/wet beach sand, rocks, and wooden piers.
2. `analyze_coastline`: Tracks the shoreline drop-off boundary on either side
   (`"left"` or `"right"`) and computes a pure-pursuit lookahead steering error
   so the character walks smoothly along curved coasts and shoals.
3. `detect_fish_shadows`: Finds dark single-fish silhouettes and fish schools
   inside the open ocean via local green-channel background subtraction.
4. `detect_cast_reticle`: Locates the held-LMB cast target indicator using
   high-pass bobber template matching + elliptical ring continuity to classify
   `"hit"` (solid glowing ring locked onto fish), `"miss"` (dashed ring on open
   water), or `"red"` (invalid hollow red ring on land).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
import math
from pathlib import Path

import cv2
import numpy as np

from tidekit.coastal.ai import get_coastal_segmenter, get_fish_detector, get_reticle_classifier
from tidekit.coastal.env_profiles import BASELINE, CoastalEnvProfile, FishDetectParams
from tidekit.core.runtime import RESOURCE


COAST_RED_LINE_ROI = (80, 100, 1120, 480)
PLAYER_SCREEN_CENTER = (640.0, 420.0)

_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_MATCH_THRESHOLD = 0.56
_ELLIPSE_THETAS = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
_ELLIPSE_COS = np.cos(_ELLIPSE_THETAS)
_ELLIPSE_SIN = np.sin(_ELLIPSE_THETAS)
_RED_THETAS = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
_RED_COS = np.cos(_RED_THETAS)
_RED_SIN = np.sin(_RED_THETAS)
_BEACON_THETAS = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
_BEACON_COS = np.cos(_BEACON_THETAS)
_BEACON_SIN = np.sin(_BEACON_THETAS)

_MICRO_SWEEP_OFFSETS: tuple[tuple[int, int], ...] = (
    (42, 0),
    (28, -32),
    (-28, -32),
    (-42, 0),
    (-28, 32),
    (28, 32),
)

_MICRO_SWEEP_OFFSETS_RIVER: tuple[tuple[int, int], ...] = (
    (42, 0),
    (0, -34),
    (-42, 0),
    (0, 34),
)

# Relative water-scan sweep for stationary fishing when no fish shadow is pre-localized.
# In Petit Planet, ~3.5-4.5 relative mouse counts move the reticle ~1 px on 1280x720, so
# ~280 counts steps ~70 px (~1 reticle radius) without skipping over a fish.
_STATIONARY_SWEEP_DELTAS: tuple[tuple[int, int], ...] = (
    (-280, 0),
    (-280, 0),
    (0, -210),
    (280, 0),
    (280, 0),
    (280, 0),
    (280, 0),
    (0, 210),
    (-280, 0),
    (-280, 0),
    (0, 200),
    (-280, 0),
    (520, 0),
)


@dataclass(frozen=True)
class CoastlineState:
    ocean_side: str  # "left" | "right"
    ocean_ratio: float
    ahead_x: float | None
    side_x: float | None
    steer_err_x: float | None  # >0: steer right, <0: steer left
    ahead_rows: int
    side_rows: int
    has_ahead_coast: bool
    front_ocean_ratio: float = 0.0  # deep-ocean fraction directly ahead (top-center band)
    inland_ocean_ratio: float = 0.0  # deep-ocean fraction on the inland half opposite `ocean_side`


@dataclass(frozen=True)
class Contour2DPlan:
    """2D 距离场等高线纯追踪规划结果（以俯视画面角色脚下为原点）。"""

    ocean_side: str
    bearing_deg: float  # [-180, +180]: >0 右转, <0 左转
    preview_bearing_deg: float  # 远处 280px 前瞻弯道偏角（用于提前降速/控奔跑）
    dist_to_lane_px: float  # 角色到等高线巡逻轨的最近欧氏距离（像素）
    player_ocean_dist_px: float  # 角色到最近深海/木码头边界的欧氏距离（像素）
    target_xy: tuple[float, float]
    nearest_xy: tuple[float, float]
    preview_xy: tuple[float, float]
    arc_ahead_px: float


@dataclass(frozen=True)
class FishShadow:
    cx: float
    cy: float
    area_px: int
    peak_contrast: float
    box: tuple[int, int, int, int]
    dist_to_player: float
    is_gold: bool = False
    source: str = "primary"


ADAPTIVE_FISH_BRANCHES: tuple[str, ...] = (
    "primary",
    "day_neutral",
    "gold",
    "dusk_chroma",
    "night_rim",
    "ai_fish",
    "ai_gold",
)


FISH_TARGET_QUALITIES = ("all", "gold_priority", "gold_only")
RECAST_SEARCH_RADIUS_PX = 260.0
COASTAL_FISH_MAX_Y = 665
_CAST_TARGET_SNAP_RADIUS = 210.0
_CAST_TARGET_HIT_RADIUS = 135.0


def normalize_fish_target_quality(raw: object) -> str:
    """Normalize fish quality policy to `"all" | "gold_priority" | "gold_only"`."""
    val = str(raw or "all").strip().lower()
    return val if val in FISH_TARGET_QUALITIES else "all"


def select_fish_shadows(
    fishes: list[FishShadow],
    target_quality: str = "all",
) -> list[FishShadow]:
    """Filter and prioritize detected fish shadows according to `target_quality`.

    - `"all"`: keep original distance/size ranking.
    - `"gold_priority"`: place gold-rimmed high-quality fish shadows ahead of ordinary
      ones while preserving relative ordering within each tier.
    - `"gold_only"`: keep only gold-rimmed high-quality fish shadows.
    """
    policy = normalize_fish_target_quality(target_quality)
    if not fishes or policy == "all":
        return list(fishes)
    if policy == "gold_only":
        return [f for f in fishes if f.is_gold]
    gold = [f for f in fishes if f.is_gold]
    normal = [f for f in fishes if not f.is_gold]
    return gold + normal


def match_fish_shadow(
    fishes: Iterable[FishShadow],
    xy: tuple[float, float],
    *,
    max_distance: float,
    is_gold: bool | None = None,
) -> FishShadow | None:
    """Find the closest compatible shadow within the expected screen displacement."""
    best = None
    best_distance = max_distance
    for fish in fishes:
        if is_gold is not None and fish.is_gold != is_gold:
            continue
        distance = math.hypot(fish.cx - xy[0], fish.cy - xy[1])
        if distance <= max_distance and (best is None or distance < best_distance):
            best, best_distance = fish, distance
    return best


def reacquire_nearby_fish(
    runtime,
    target: FishShadow,
    detect_candidates: Callable[[np.ndarray], Iterable[FishShadow]],
    *,
    first_frame: np.ndarray | None = None,
    search_radius_px: float = 145.0,
) -> tuple[FishShadow, np.ndarray] | None:
    """Look for the previous fish in fresh frames from the same spot."""
    for attempt in range(3):
        if attempt:
            runtime.sleep(0.15)
        if runtime.stopped:
            return None
        frame = first_frame if attempt == 0 and first_frame is not None else runtime.capture()
        nearest = match_fish_shadow(
            detect_candidates(frame), (target.cx, target.cy),
            max_distance=search_radius_px, is_gold=target.is_gold,
        )
        if nearest is not None:
            return nearest, frame
    return None


@dataclass(frozen=True)
class ShoreFeatures:
    """Rotation- and translation-invariant ORB features on static shore scenery."""

    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None


_SHORE_ORB = cv2.ORB_create(nfeatures=500)
_SHORE_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


@dataclass(frozen=True)
class CastReticle:
    state: str  # "hit" | "miss" | "red"
    cx: int
    cy: int
    score: float
    coverage: float
    transitions: int
    inner_bright: int


@dataclass(frozen=True)
class AimResult:
    status: str  # "hit_cast" | "fallback_cast" | "cancelled" | "stamina" | "stopped"
    frame: object
    drop_xy: tuple[int, int] | None = None
    cancel_reason: str | None = None  # e.g. "on_target_miss", "out_of_range", "no_reticle", "target_lost"
    target_source: str | None = None
    rejected_sources: tuple[str, ...] = ()
    aim_frame: object = None
    ring_diag: tuple[float, int, int] | None = None
    miss_frame: object = None
    miss_xy: tuple[int, int] | None = None
    red_frame: object = None
    red_xy: tuple[int, int] | None = None
    target_box: tuple[int, int, int, int] | None = None
    target_conf: float | None = None
    target_is_gold: bool = False
    cancel_no_red: bool = False


@dataclass
class _FishLearning:
    """All mutable detection feedback belongs to one lighting bucket and one task."""

    global_scale: float = 1.0
    branch_bias: dict[str, float] = field(default_factory=lambda: dict.fromkeys(ADAPTIVE_FISH_BRANCHES, 1.0))
    hit_count: int = 0
    false_positive_count: int = 0
    verify_reject_streak: int = 0
    verify_reject_source: str | None = None
    last_activity_at: float | None = None
    last_relax_at: float | None = None
    fp_times_global: list[float] = field(default_factory=list)
    fp_times_by_branch: dict[str, list[float]] = field(default_factory=dict)
    verify_reject_times_by_branch: dict[str, list[float]] = field(default_factory=dict)
    last_verify_tighten_at: dict[str, float] = field(default_factory=dict)
    last_fp_check_now: float | None = None
    paused_at: float | None = None

    def pause(self, now: float) -> None:
        if self.paused_at is None:
            self.paused_at = now

    def resume(self, now: float) -> None:
        # Only the dry-spell clocks pause. Misidentification windows age in task time.
        if self.paused_at is not None:
            pause = max(0.0, now - self.paused_at)
            if self.last_activity_at is not None:
                self.last_activity_at += pause
            if self.last_relax_at is not None:
                self.last_relax_at += pause
            self.paused_at = None
        self.last_fp_check_now = now


class CoastalAdaptiveTracker:
    """Session-scoped online adaptation complementing static coastal optical rules.

    Two strictly bounded closed-loop mechanisms:
    1. **Cross-frame EMA ocean appearance tracking**: Learns the calm interior color
       statistics (BGR, V, B-G, R-B and robust MAD spreads) from statically confirmed
       deep-ocean frames. Only activates as a transitional fallback when all static
       tiers collapse (`area < 20000`), while preserving hard physical rejections
       against glowing blue/pink surf foam, saturated red sand, green reefs/grass,
       and beige inland plazas, and staying bounded within an anchor drift envelope.
    2. **Reticle `hit / miss` closed-loop per-branch sensitivity**: Scales contrast
       thresholds per detection branch within tight safety bounds (`[0.78, 1.35]`,
       `[0.85, 1.35]` for `"gold"`) without ever loosening geometric, hue, surf, or
       shore-attachment guards:
       - Confirmed `on_target_miss` (reticle stayed dashed on candidate) tightens ONLY
         the offending branch and reels back any over-relaxed dry-spell probe.
       - Confirmed `hit_cast` (solid reticle on real fish) gently relaxes prior
         penalties and retains a working loosened probe under dim/low-contrast scenes.
       - Prolonged zero-candidate patrol over confirmed deep ocean gently lowers
         contrast thresholds step-by-step to recover faint fish shadows.
       - Coastal patrol swaps learned state by optical bucket. Other callers retain
         the legacy half-decay on a substantial change of ocean appearance.
    """

    MIN_CONFIRM_FRAMES = 3
    MIN_SCALE = BASELINE.fish_detect.min_scale
    GOLD_MIN_SCALE = BASELINE.fish_detect.gold_min_scale
    MAX_SCALE = BASELINE.fish_detect.max_scale

    def __init__(self) -> None:
        # Cross-frame ocean appearance EMA state.
        self.confirmed_frames: int = 0
        self.ema_b: float = 0.0
        self.ema_g: float = 0.0
        self.ema_r: float = 0.0
        self.ema_v: float = 0.0
        self.ema_s: float = 0.0
        self.ema_bg: float = 0.0
        self.ema_rb: float = 0.0
        self.ema_b_std: float = 10.0
        self.ema_g_std: float = 10.0
        self.ema_r_std: float = 10.0
        self.ema_v_std: float = 10.0
        self.ema_bg_std: float = 8.0
        self.ema_rb_std: float = 10.0
        self.anchor_v: float = 0.0
        self.anchor_bg: float = 0.0
        self.anchor_rb: float = 0.0
        self.fallback_streak: int = 0
        self.lost_frames: int = 0
        self.ema_rescues: int = 0
        self.last_ocean_mode: str = "init"

        self.profile = BASELINE
        self._learning = _FishLearning()
        self._by_env: dict[str, _FishLearning] = {}
        self._last_calib_v: float | None = None
        self._last_calib_rb: float | None = None
        # Learned mouse-delta -> 1280x720 reticle pixel ratio persisted across casts.
        self.reticle_gain_x: float | None = None
        self.reticle_gain_y: float | None = None

    @property
    def env_bucket(self) -> str:
        return self.profile.bucket

    @property
    def env_tag(self) -> str:
        # Identify the settings actually used, even in the middle of a transition.
        stable = self.feedback_enabled and self.profile is not BASELINE
        return f"env={self.env_bucket}" + ("" if stable else " env_stable=0")

    @property
    def feedback_enabled(self) -> bool:
        return self._learning.paused_at is None

    def set_feedback_enabled(self, enabled: bool, now: float) -> None:
        if not enabled:
            self._learning.pause(now)
        elif not self.feedback_enabled:
            self._learning.resume(now)

    def set_environment(self, profile: CoastalEnvProfile, now: float) -> None:
        """Swap only fish feedback. Keep the continuous ocean EMA and device calibration."""
        if self.profile is profile:
            return
        self._learning.pause(now)
        state = self._by_env.get(profile.bucket)
        if state is None:
            state = _FishLearning(global_scale=profile.fish_detect.initial_scale)
            self._by_env[profile.bucket] = state
        state.resume(now)
        self._learning = state
        self.profile = profile

    @property
    def global_scale(self) -> float:
        return self._learning.global_scale

    @global_scale.setter
    def global_scale(self, value: float) -> None:
        self._learning.global_scale = value

    @property
    def branch_bias(self) -> dict[str, float]:
        return self._learning.branch_bias

    @property
    def verify_reject_streak(self) -> int:
        return self._learning.verify_reject_streak

    @property
    def hit_count(self) -> int:
        return self._learning.hit_count

    @property
    def false_positive_count(self) -> int:
        return self._learning.false_positive_count

    @property
    def ocean_ready(self) -> bool:
        return self.confirmed_frames >= self.MIN_CONFIRM_FRAMES

    @staticmethod
    def _robust_stats(arr: np.ndarray) -> tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return med, max(3.0, 1.4826 * mad)

    def _decay_biases_on_lighting_shift(self) -> None:
        if self.profile is not BASELINE:
            return  # An ocean transition must never decay the outgoing or restored coastal state.
        if self._last_calib_v is None or self._last_calib_rb is None:
            self._last_calib_v = self.ema_v
            self._last_calib_rb = self.ema_rb
            return
        if abs(self.ema_v - self._last_calib_v) >= 18.0 or abs(self.ema_rb - self._last_calib_rb) >= 24.0:
            self.global_scale = round(1.0 + 0.5 * (self.global_scale - 1.0), 4)
            for name in list(self.branch_bias):
                self.branch_bias[name] = round(1.0 + 0.5 * (self.branch_bias[name] - 1.0), 4)
            self._learning.fp_times_global.clear()
            self._learning.fp_times_by_branch.clear()
            self._learning.verify_reject_times_by_branch.clear()
            self._last_calib_v = self.ema_v
            self._last_calib_rb = self.ema_rb

    def observe_static_ocean(
        self,
        b: np.ndarray,
        g: np.ndarray,
        r: np.ndarray,
        ss: np.ndarray,
        vv: np.ndarray,
        ocean_mask: np.ndarray,
    ) -> None:
        """Update ocean EMA and reset anchor from a statically confirmed ocean mask."""
        mask_s = ocean_mask[::8, ::8] > 0
        if int(np.count_nonzero(mask_s)) < 300:
            return
        bs = b[::8, ::8][mask_s]
        gs = g[::8, ::8][mask_s]
        rs = r[::8, ::8][mask_s]
        ss_s = ss[::8, ::8][mask_s].astype(np.float32)
        vs = vv[::8, ::8][mask_s].astype(np.float32)
        bgs = bs - gs
        rbs = rs - bs

        med_v, std_v = self._robust_stats(vs)
        if std_v > 32.0:
            return
        med_b, std_b = self._robust_stats(bs)
        med_g, std_g = self._robust_stats(gs)
        med_r, std_r = self._robust_stats(rs)
        med_s = float(np.median(ss_s))
        med_bg, std_bg = self._robust_stats(bgs)
        med_rb, std_rb = self._robust_stats(rbs)

        alpha = 1.0 if self.confirmed_frames == 0 else max(0.35, 1.0 / float(self.confirmed_frames + 1))
        self.ema_b = (1.0 - alpha) * self.ema_b + alpha * med_b
        self.ema_g = (1.0 - alpha) * self.ema_g + alpha * med_g
        self.ema_r = (1.0 - alpha) * self.ema_r + alpha * med_r
        self.ema_v = (1.0 - alpha) * self.ema_v + alpha * med_v
        self.ema_s = (1.0 - alpha) * self.ema_s + alpha * med_s
        self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * med_bg
        self.ema_rb = (1.0 - alpha) * self.ema_rb + alpha * med_rb

        self.ema_b_std = (1.0 - alpha) * self.ema_b_std + alpha * min(24.0, std_b)
        self.ema_g_std = (1.0 - alpha) * self.ema_g_std + alpha * min(24.0, std_g)
        self.ema_r_std = (1.0 - alpha) * self.ema_r_std + alpha * min(24.0, std_r)
        self.ema_v_std = (1.0 - alpha) * self.ema_v_std + alpha * min(24.0, std_v)
        self.ema_bg_std = (1.0 - alpha) * self.ema_bg_std + alpha * min(18.0, std_bg)
        self.ema_rb_std = (1.0 - alpha) * self.ema_rb_std + alpha * min(22.0, std_rb)

        self.anchor_v = med_v
        self.anchor_bg = med_bg
        self.anchor_rb = med_rb
        self.confirmed_frames += 1
        self.fallback_streak = 0
        self.lost_frames = 0
        self.last_ocean_mode = "static"
        self._decay_biases_on_lighting_shift()

    def observe_ema_ocean(
        self,
        med_b: float,
        med_g: float,
        med_r: float,
        med_v: float,
        med_s: float,
        med_bg: float,
        med_rb: float,
    ) -> None:
        """Gently blend ocean EMA on a validated transitional fallback frame."""
        alpha = 0.12
        self.ema_b = (1.0 - alpha) * self.ema_b + alpha * med_b
        self.ema_g = (1.0 - alpha) * self.ema_g + alpha * med_g
        self.ema_r = (1.0 - alpha) * self.ema_r + alpha * med_r
        self.ema_v = (1.0 - alpha) * self.ema_v + alpha * med_v
        self.ema_s = (1.0 - alpha) * self.ema_s + alpha * med_s
        self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * med_bg
        self.ema_rb = (1.0 - alpha) * self.ema_rb + alpha * med_rb
        self.fallback_streak += 1
        self.lost_frames = 0
        self.ema_rescues += 1
        self.last_ocean_mode = "ema_tracked"
        self._decay_biases_on_lighting_shift()

    def observe_ocean_lost(self) -> None:
        """Record a frame with no valid ocean; reset stale EMA if ocean disappears for long."""
        self.lost_frames += 1
        self.last_ocean_mode = "lost"
        if self.lost_frames >= 12:
            self.confirmed_frames = 0
            self.fallback_streak = 0

    def branch_scale(self, branch: str) -> float:
        """Return effective contrast threshold multiplier for `branch`."""
        raw = self.global_scale * self.branch_bias.get(branch, 1.0)
        cfg = self.profile.fish_detect
        lo = cfg.gold_min_scale if branch == "gold" else cfg.min_scale
        # [EFF-5b] Apply rolling false-positive floor PER-BRANCH only, so noisy `ai_fish` glare
        # at dusk/night never throttles `night_rim` / `primary` optical night-fish detection!
        br_floor = self._branch_fp_floor(branch, self._learning.last_fp_check_now)
        if br_floor > lo:
            lo = br_floor
        return float(min(cfg.max_scale, max(lo, raw)))

    @staticmethod
    def _prune_recent(times: list[float], now: float, window_s: float) -> list[float]:
        cutoff = now - window_s
        return [t for t in times if t >= cutoff]

    def _record_fp_time(self, branch: str, now: float | None) -> None:
        if now is None:
            return
        self._learning.last_fp_check_now = now
        self._learning.fp_times_global = self._prune_recent(self._learning.fp_times_global, now, 1500.0)
        self._learning.fp_times_global.append(now)
        br = self._prune_recent(self._learning.fp_times_by_branch.get(branch, []), now, 1500.0)
        br.append(now)
        self._learning.fp_times_by_branch[branch] = br

    def _recent_fp_count(self, now: float | None, branch: str | None = None, window_s: float = 1500.0) -> int:
        if now is None:
            return 0
        self._learning.last_fp_check_now = now
        if branch is None:
            self._learning.fp_times_global = self._prune_recent(self._learning.fp_times_global, now, window_s)
            return len(self._learning.fp_times_global)
        br = self._prune_recent(self._learning.fp_times_by_branch.get(branch, []), now, window_s)
        self._learning.fp_times_by_branch[branch] = br
        return len(br)

    def recent_branch_fp_count(self, now: float, branch: str = "ai_fish", window_s: float = 180.0) -> int:
        """Read a short window without pruning the adaptive floor's 1500 s history."""
        cutoff = now - window_s
        return sum(cutoff <= t <= now for t in self._learning.fp_times_by_branch.get(branch, ()))

    def _branch_fp_floor(self, branch: str, now: float | None) -> float:
        """Per-branch effective minimum scale when that specific branch had recent confirmed FPs.

        For YOLOv8n `ai_fish` (`conf = 0.20 * scale`), night wave glare causes repeated fake-fish
        aims whenever `scale` drops below `1.00` (`conf < 0.20`), while real night fish still
        detect cleanly at `1.05..1.14` (`conf = 0.210..0.228`). Keep optical/gold branches gentle.
        """
        if now is None or branch not in self._learning.fp_times_by_branch:
            return self.profile.fish_detect.min_scale
        cnt = self._recent_fp_count(now, branch=branch)
        if branch == "ai_fish":
            if cnt >= 4:
                return 1.14
            if cnt >= 2:
                return 1.05
            if cnt >= 1:
                return 0.96
            return self.profile.fish_detect.min_scale
        if cnt >= 4:
            return 0.96
        if cnt >= 2:
            return 0.90
        if cnt >= 1:
            return 0.84
        return self.profile.fish_detect.min_scale

    def record_patrol_tick(
        self,
        now: float,
        *,
        ocean_ratio: float,
        had_candidates: bool,
    ) -> str | None:
        """Gently relax contrast thresholds after prolonged zero-fish patrol over open ocean."""
        if not self.feedback_enabled:
            return None
        cfg = self.profile.fish_detect
        self._learning.last_fp_check_now = now
        if self._learning.last_activity_at is None:
            self._learning.last_activity_at = now
        if had_candidates or ocean_ratio < 0.06:
            self._learning.last_activity_at = now
            self._learning.last_relax_at = None
            return None
        elapsed = now - self._learning.last_activity_at
        if elapsed < cfg.relax_after_s:
            return None
        if self._learning.last_relax_at is not None and (now - self._learning.last_relax_at) < cfg.relax_interval_s:
            return None
        self._learning.last_relax_at = now
        prev = self.global_scale
        global_changed = False
        if self.global_scale > cfg.min_scale + 1e-6:
            self.global_scale = max(cfg.min_scale, round(self.global_scale - cfg.relax_step, 4))
            global_changed = True
        for name, bias in list(self.branch_bias.items()):
            recent_cnt = self._recent_fp_count(now, branch=name)
            br_floor = self._branch_fp_floor(name, now)
            min_bias_for_floor = (br_floor / max(self.global_scale, 0.5)) if recent_cnt >= 1 else 1.0
            branch_floor = max(1.08 if recent_cnt >= 2 else 1.0, min_bias_for_floor)
            decay_step = 0.02 if recent_cnt >= 1 else 0.03
            if bias > branch_floor + 1e-6:
                self.branch_bias[name] = max(branch_floor, round(bias - decay_step, 4))
        if global_changed:
            return (
                f"连续巡逻 {int(elapsed)}s 暂未发现鱼影（海面占比 {ocean_ratio * 100:.0f}%），"
                f"在线自适应微调识鱼灵敏度系数（{prev:.2f} -> {self.global_scale:.2f}）。"
            )
        return None

    def record_verify_result(
        self,
        *,
        verified: bool,
        candidate: FishShadow | None = None,
        now: float | None = None,
    ) -> str | None:
        """Tighten a branch if multi-angle verification rejects 3 in a row or >=4 within 5 minutes."""
        if not self.feedback_enabled:
            return None
        if verified:
            self._learning.verify_reject_streak = 0
            self._learning.verify_reject_source = None
            if now is not None:
                self._learning.last_activity_at = now
            return None
        src = candidate.source if candidate is not None else "primary"
        if self._learning.verify_reject_source == src:
            self._learning.verify_reject_streak += 1
        else:
            self._learning.verify_reject_source = src
            self._learning.verify_reject_streak = 1

        triggered_by_window = False
        if now is not None:
            vr = self._prune_recent(self._learning.verify_reject_times_by_branch.get(src, []), now, 300.0)
            vr.append(now)
            self._learning.verify_reject_times_by_branch[src] = vr
            last_t = self._learning.last_verify_tighten_at.get(src, -9999.0)
            if len(vr) >= 4 and (now - last_t) >= 180.0:
                triggered_by_window = True

        if self.verify_reject_streak < 3 and not triggered_by_window:
            return None

        reason_cn = (
            "连续 3 次换视角二次确认未命中（疑似水面反光）"
            if self.verify_reject_streak >= 3
            else "5 分钟内累计 4 次换视角二次确认未命中（疑似水面反光）"
        )
        self._learning.verify_reject_streak = 0
        self._learning.verify_reject_source = None
        if now is not None:
            self._learning.last_verify_tighten_at[src] = now
            if triggered_by_window:
                self._learning.verify_reject_times_by_branch[src] = []
        prev = self.branch_scale(src)
        cur_bias = self.branch_bias.get(src, 1.0)
        base_bias = max(cur_bias, prev / max(self.global_scale, 0.5))
        self.branch_bias[src] = min(1.55, round(base_bias + 0.04, 4))
        after = self.branch_scale(src)
        if abs(after - prev) >= 0.01:
            return f"{reason_cn}，温和收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
        return None

    def record_aim_outcome(
        self,
        aim_res: AimResult,
        *,
        candidate: FishShadow | None = None,
        now: float | None = None,
    ) -> str | None:
        """Update per-branch sensitivity from ground-truth reticle `hit_cast` / `on_target_miss`."""
        if not self.feedback_enabled:
            return None
        neutral = self.profile.fish_detect.initial_scale
        notes: list[str] = []
        for r_src in aim_res.rejected_sources:
            self._learning.false_positive_count += 1
            prev_r = self.branch_scale(r_src)
            self._record_fp_time(r_src, now)
            base_r = max(self.branch_bias.get(r_src, 1.0), prev_r / max(self.global_scale, 0.5))
            self.branch_bias[r_src] = min(1.65, round(base_r + 0.08, 4))
            after_r = self.branch_scale(r_src)
            if abs(after_r - prev_r) >= 0.01:
                notes.append(f"{r_src}({prev_r:.2f}->{after_r:.2f})")

        src = aim_res.target_source or (candidate.source if candidate is not None else "primary")
        if aim_res.status == "hit_cast":
            self._learning.hit_count += 1
            self._learning.verify_reject_streak = 0
            self._learning.verify_reject_source = None
            if now is not None:
                self._learning.last_activity_at = now
                self._learning.last_relax_at = None
            recent_br_fp = self._recent_fp_count(now, branch=src)
            br_floor = self._branch_fp_floor(src, now)
            min_bias_for_floor = (br_floor / max(self.global_scale, 0.5)) if recent_br_fp >= 1 else 1.0
            bias_floor = max(1.04 if recent_br_fp >= 2 else 1.0, min_bias_for_floor)
            bias_step = 0.015 if recent_br_fp >= 2 else (0.025 if recent_br_fp >= 1 else 0.04)
            cur_bias = self.branch_bias.get(src, 1.0)
            if cur_bias > bias_floor:
                self.branch_bias[src] = max(bias_floor, round(cur_bias - bias_step, 4))
            if self.global_scale > neutral:
                self.global_scale = max(neutral, round(self.global_scale - 0.04, 4))
            if notes:
                return f"定点瞄准过程中剔除误检分支并自动收紧：{', '.join(notes)}。"
            return None

        if aim_res.status == "cancelled" and aim_res.cancel_reason == "on_target_miss":
            self._learning.false_positive_count += 1
            prev = self.branch_scale(src)
            self._record_fp_time(src, now)
            if self.global_scale < neutral:
                self.global_scale = min(neutral, round(self.global_scale + 0.06, 4))
            cur_bias = self.branch_bias.get(src, 1.0)
            base_bias = max(cur_bias, prev / max(self.global_scale, 0.5))
            self.branch_bias[src] = min(1.65, round(base_bias + 0.09, 4))
            after = self.branch_scale(src)
            if abs(after - prev) >= 0.01:
                return (
                    f"浮标覆盖目标但未亮实心环（确认非真鱼），"
                    f"在线收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
                )
        return None

    def diagnostic_tag(self) -> str:
        """Compact diagnostic suffix for patrol logs when online adaptation is active."""
        parts: list[str] = []
        if self.last_ocean_mode == "ema_tracked":
            parts.append(f"EMA海面追踪中(V≈{self.ema_v:.0f})")
        if abs(self.global_scale - 1.0) >= 0.01:
            parts.append(f"灵敏度系数 {self.global_scale:.2f}")
        if self.hit_count > 0 or self.false_positive_count > 0:
            parts.append(f"闭环命中/误检 {self.hit_count}/{self.false_positive_count}")
        return "，".join(parts)


def build_hud_mask(h: int, w: int) -> np.ndarray:
    """Mask static HUD corners in 1280x720 (Esc/top bar, quest tracker, Q/C/Enter, Z/Tab)."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    # Left-top quest tracker (title + multi-line yellow objectives & counters + 'V 切换追踪' hint).
    hud[:272, :420] = 255
    hud[272:318, :245] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def _cast_hud_mask(h: int, w: int) -> np.ndarray:
    """Mask the opaque controls without cutting into water beside them."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    hud[633:, :192] = 255  # Q / C / Enter
    hud[515:, 1150:] = 255  # Tab / equipped tool and actions
    return hud


def _fish_hud_mask(bgr: np.ndarray) -> np.ndarray:
    hud = _cast_hud_mask(*bgr.shape[:2])
    quest = bgr[90:318, :420]
    if quest.size:
        # The tracker is drawn over the scene. Mask its warm glyphs and their outlines.
        hsv = cv2.cvtColor(quest, cv2.COLOR_BGR2HSV)
        glyphs = cv2.inRange(hsv, (13, 30, 155), (45, 255, 255))
        glyphs[182:, 245:] = 0
        hud[90:318, :420] = cv2.dilate(glyphs, np.ones((5, 7), dtype=np.uint8))
    return hud


def whiteness_highpass(bgr: np.ndarray, *, hsv: np.ndarray | None = None) -> np.ndarray:
    """Extract sharp white outlines invariant to cyan surf waves and deep-water gradients."""
    hsv_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    v = hsv_arr[:, :, 2].astype(np.float32)
    s = hsv_arr[:, :, 1].astype(np.float32)
    wmap = np.clip(v - 0.45 * s, 0.0, 255.0)
    h, w = wmap.shape[:2]
    # 0.5x downsampled Gaussian blur for sigma=5.0 matches full-res to <1 gray level at ~4x speed.
    small = cv2.resize(wmap, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap - bg, 0.0, 255.0).astype(np.uint8)


def _fast_morph_close(mask: np.ndarray, ksize: int) -> np.ndarray:
    """Run large elliptical MORPH_CLOSE at 0.5x resolution (~8x faster than full 720p)."""
    h, w = mask.shape[:2]
    if h < 120 or w < 120 or ksize < 15:
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
    hk = max(3, (ksize // 2) | 1)
    small = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    closed = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
    )
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST)


def _segment_open_ocean_static(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    r_ratio: np.ndarray,
    fh: int,
    fw: int,
) -> np.ndarray:
    """Static multi-tier coastal ocean segmentation (strict / muted / dusk / bright-dusk / plum)."""
    def _extract_ocean(seed_mask: np.ndarray, s_min: int, r_cap: float) -> np.ndarray:
        bg = b - g
        seed_vs = vv[seed_mask]
        seed_bgs = bg[seed_mask]
        if seed_vs.size >= 3000:
            med_v = float(np.median(seed_vs))
            med_bg = float(np.median(seed_bgs))
            v_floor = max(32.0, min(95.0, med_v * 0.65))
            # Reject glowing bioluminescent/electric-blue breaking surf crests that are
            # simultaneously much brighter and far more blue-excessive than calm deep ocean.
            glow_surf = (
                (hh >= 95)
                & (hh <= 118)
                & (ss >= 140)
                & (vv >= med_v + 38.0)
                & (bg >= med_bg + 16.0)
            )
        else:
            v_floor = 48.0
            glow_surf = np.zeros((fh, fw), dtype=bool)

        if int(np.count_nonzero(glow_surf)) >= 400:
            # Strip tiny 2-6px floating fireflies/starlight dots and isolated bright-rim fish
            # highlights before dilating real glowing surf ribbons (large continuous bands).
            surf_clean = cv2.morphologyEx(
                glow_surf.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            n_sf, lbl_sf, st_sf, _ = cv2.connectedComponentsWithStats(surf_clean)
            surf_bands = np.zeros_like(surf_clean)
            for s_lbl in range(1, n_sf):
                if st_sf[s_lbl, cv2.CC_STAT_AREA] >= 250:
                    surf_bands[lbl_sf == s_lbl] = 255
            if np.any(surf_bands):
                surf_u8 = cv2.dilate(
                    surf_bands,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                )
                not_surf = surf_u8 == 0
            else:
                not_surf = np.ones((fh, fw), dtype=bool)
        else:
            not_surf = np.ones((fh, fw), dtype=bool)

        core = (
            (hh >= 92)
            & (hh <= 122)
            & (ss >= s_min)
            & (vv >= v_floor)
            & (r_ratio <= r_cap)
            & (bg >= 10.0)
            & not_surf
        ).astype(np.uint8) * 255

        core = cv2.morphologyEx(
            core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

        num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        ocean = np.zeros_like(core)
        for lbl in range(1, num):
            if stats[lbl, cv2.CC_STAT_AREA] >= 8000:
                ocean[labels == lbl] = 255

        if not np.any(ocean):
            return ocean

        ocean = _fast_morph_close(ocean, 31)
        # Never let MORPH_CLOSE bridge back across glowing surf foam ribbons.
        ocean[~not_surf] = 0

        # Fill enclosed interior holes (fish shadows, reticles, small wave foam / moon spots),
        # but never swallow dark lacy pockets enclosed by glowing surf bands.
        inv = cv2.bitwise_not(ocean)
        num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
        for lbl in range(1, num_h):
            if st_h[lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = st_h[lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_surf[lbl_h == lbl])) < 0.25:
                        ocean[lbl_h == lbl] = 255

        # Reject moonlit teal-blue inland grass (H ~ 94, B-G ~ 11..18, S ~ 198..223 reflecting
        # ambient moonlight red, textured grass blades) under cool night ambient lighting (no
        # sunlit warm sand or sunlit green grass in the surrounding scene), while keeping
        # daytime sunlit turquoise ocean (surrounded by warm golden sand/green grass), genuine
        # deep-blue night ocean (H >= 98, B-G >= 24), and shallow underwater night seagrass
        # (water absorbs red light so S >= 235, R/B <= 0.08).
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(ocean)
        suspicious: list[int] = []
        for c_lbl in range(1, num_c):
            if st_c[c_lbl, cv2.CC_STAT_AREA] < 8000:
                continue
            cm = lbl_c == c_lbl
            if (
                float(np.median(hh[cm])) < 98.0
                and float(np.median(bg[cm])) < 20.0
                and float(np.median(ss[cm])) < 230.0
            ):
                suspicious.append(c_lbl)
        if suspicious:
            hud_m = build_hud_mask(fh, fw)
            non_oc = (ocean == 0) & (hud_m == 0)
            non_oc_n = int(np.count_nonzero(non_oc))
            if non_oc_n >= 120000:
                day_land = non_oc & (
                    ((r > b + 15.0) & (vv >= 70.0)) | ((g > b + 15.0) & (vv >= 70.0))
                )
                if (float(np.count_nonzero(day_land)) / float(non_oc_n)) < 0.25:
                    lap_v = np.abs(cv2.Laplacian(vv, cv2.CV_32F, ksize=3))
                    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    for c_lbl in suspicious:
                        cm_u8 = (lbl_c == c_lbl).astype(np.uint8) * 255
                        er = cv2.erode(cm_u8, er_k) > 0
                        if int(np.count_nonzero(er)) >= 500 and float(np.median(lap_v[er])) >= 2.5:
                            ocean[lbl_c == c_lbl] = 0
        return ocean

    # Clear/sunlit/night ocean has high blue purity (R/B <= 0.24, S >= 165). Under snow,
    # overcast mist, or deep-navy twilight, atmospheric haze lifts open-ocean R/B to
    # ~0.27..0.38; fall back to the adaptive muted-ocean pass whenever the strict pass fails
    # to produce a full open-ocean component (avoiding the case where a small 3k-7k px strip
    # satisfied strict_seed yet got discarded by the 8k component filter).
    strict_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 165)
        & (vv >= 32)
        & (r_ratio <= 0.24)
        & ((b - g) >= 14.0)
    )
    ocean = (
        _extract_ocean(strict_seed, 165, 0.24)
        if int(np.count_nonzero(strict_seed)) >= 3000
        else np.zeros((fh, fw), dtype=np.uint8)
    )
    strict_area = int(np.count_nonzero(ocean))
    # Bright sunlit ocean (median V > 125) has R/B <= 0.24 everywhere in deep water;
    # returning early avoids creeping into bright turquoise shallow reefs (R/B ~ 0.25..0.32).
    # In dark night/overcast ocean (median V <= 125), atmospheric horizon haze often lifts
    # outer deep ocean R/B from ~0.23 nearshore to ~0.26..0.32 offshore while nearshore strict
    # water still exceeds 20k px; allow the muted pass to recover the full deep ocean when it
    # expands the ocean area by >= 2x.
    def _extend_sunlit_teal_shelf(base_ocean: np.ndarray) -> np.ndarray:
        """Geodesically extend bright sunlit open ocean (median V >= 150) into adjacent smooth
        turquoise/cyan-teal nearshore water where daytime coastal fish swim, stopping cleanly
        before surf foam, sand, grass, and darker overcast/night seagrass reefs."""
        if int(np.count_nonzero(base_ocean)) < 12000:
            return base_ocean
        if float(np.median(vv[base_ocean > 0])) < 150.0:
            return base_ocean
        white_foam = ((ss <= 52.0) & (vv >= 168.0)).astype(np.uint8) * 255
        white_foam = cv2.morphologyEx(
            white_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        not_foam = white_foam == 0
        rg_ratio = r / np.maximum(g, 1.0)
        shelf = (
            (hh >= 78.0)
            & (hh <= 97.0)
            & (ss >= 145.0)
            & (vv >= 118.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.42)
            & (rg_ratio <= 0.37)
            & ((b - g) >= -32.0)
            & ((b - g) <= 22.0)
            & not_foam
        ).astype(np.uint8) * 255
        shelf = cv2.morphologyEx(
            shelf, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(shelf)) < 4000:
            return base_ocean
        merged = _fast_morph_close(cv2.bitwise_or(base_ocean, shelf), 21)
        merged[~not_foam] = 0
        merged_anchor = cv2.bitwise_or(base_ocean, merged)
        num_s, lbl_s, _, _ = cv2.connectedComponentsWithStats(merged_anchor)
        ext = np.zeros_like(base_ocean)
        for s_lbl in range(1, num_s):
            cm = lbl_s == s_lbl
            if np.any(base_ocean[cm] > 0):
                ext[cm] = 255
        added = (ext > 0) & (base_ocean == 0)
        if int(np.count_nonzero(added)) < 4000:
            return base_ocean
        vv_f = vv.astype(np.float32)
        vv_hf_s = np.abs(vv_f - cv2.GaussianBlur(vv_f, (0, 0), 2.0))
        if float(np.median(vv_hf_s[added])) > 1.45 or float(np.median(vv_f[added])) < 128.0:
            return base_ocean
        inv_s = cv2.bitwise_not(ext)
        nh_s, lh_s, sh_s, _ = cv2.connectedComponentsWithStats(inv_s)
        for h_lbl in range(1, nh_s):
            if sh_s[h_lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = sh_s[h_lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_foam[lh_s == h_lbl])) < 0.30:
                        ext[lh_s == h_lbl] = 255
        return ext

    strict_med_v = float(np.median(vv[strict_seed])) if strict_area >= 20000 else 0.0
    if strict_area >= 20000 and strict_med_v > 125.0:
        return _extend_sunlit_teal_shelf(ocean)

    muted_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 140)
        & (vv >= 32)
        & (r_ratio <= 0.42)
        & ((b - g) >= 14.0)
    )
    muted_seed_count = int(np.count_nonzero(muted_seed))
    if muted_seed_count >= max(3000, int(strict_area * 1.6)):
        s_min = max(135, int(np.percentile(ss[muted_seed], 10)) - 10)
        r_cap = min(0.44, float(np.median(r_ratio[muted_seed])) + 0.09)
        muted_ocean = _extract_ocean(muted_seed, s_min, r_cap)
        if int(np.count_nonzero(muted_ocean)) >= max(20000, strict_area * 2):
            return _extend_sunlit_teal_shelf(muted_ocean)
        if strict_area == 0:
            return _extend_sunlit_teal_shelf(muted_ocean)

    # When a dark night/overcast ocean already covers >= 50% of visible water in strict_seed,
    # muted_ocean cannot reach 2x area even if 25-45% of the offshore deep-navy ocean is sliced
    # off by horizon haze (R/B ~ 0.24..0.34). Recover connected dark deep-navy water
    # (V <= strict_med_v + 10) without pulling in brighter nearshore surf/shallow shelves.
    if strict_area >= 20000 and strict_med_v <= 125.0:
        dark_haze_ext = (
            (ocean == 0)
            & (hh >= 100)
            & (hh <= 122)
            & (ss >= 165)
            & (vv >= 32)
            & (vv <= min(105.0, strict_med_v + 10.0))
            & (r_ratio <= 0.34)
            & ((b - g) >= 20.0)
        )
        if int(np.count_nonzero(dark_haze_ext)) >= 25000:
            merged_seed = strict_seed | dark_haze_ext
            r_cap_dh = min(0.36, max(0.30, float(np.median(r_ratio[merged_seed])) + 0.08))
            dh_ocean = _extract_ocean(merged_seed, 165, r_cap_dh)
            if int(np.count_nonzero(dh_ocean)) >= max(strict_area + 25000, int(strict_area * 1.25)):
                return dh_ocean

    # Sunset/dusk fallback: warm magenta/amber sky reflection lifts ocean R/B to 0.60..1.15
    # and drops saturation to 18..110 while deep water remains cool-slate relative to green
    # (B - G >= 4, H >= 95, V in [30, 108]), cleanly separated from red sunset sand (R >> B,
    # B < G), green shallow reef/grass (G >= B), and bright pink/white sunset surf foam.
    if strict_area < 20000:
        dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 108.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        dusk_foam = ((vv >= 106.0) & (ss <= 135) & ((b - g) >= 0.0)).astype(np.uint8) * 255
        # Remove tiny 2-4px floating firefly/petal specks before dilating real surf foam bands.
        dusk_foam = cv2.morphologyEx(
            dusk_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(dusk_foam)) >= 200:
            dusk_foam = cv2.dilate(
                dusk_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            dusk_core[dusk_foam > 0] = 0
        dusk_core = cv2.morphologyEx(
            dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dusk_core)
        dusk_ocean = np.zeros_like(dusk_core)
        for lbl in range(1, num_d):
            if st_d[lbl, cv2.CC_STAT_AREA] >= 12000:
                cm = lbl_d == lbl
                # True sunset/dusk water stays distinctly cooler than neutral night sand
                # (median B - G >= 7.5 vs ~6.0 on dark moonlit sand beaches).
                if float(np.median((b - g)[cm])) >= 7.5:
                    dusk_ocean[cm] = 255
        if int(np.count_nonzero(dusk_ocean)) >= max(20000, strict_area * 2):
            dusk_ocean = cv2.morphologyEx(
                dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            dusk_ocean[dusk_foam > 0] = 0
            inv_d = cv2.bitwise_not(dusk_ocean)
            nh_d, lh_d, sh_d, _ = cv2.connectedComponentsWithStats(inv_d)
            for lbl in range(1, nh_d):
                if sh_d[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_d[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(dusk_foam[lh_d == lbl] > 0)) < 0.25:
                            dusk_ocean[lh_d == lbl] = 255
            return dusk_ocean

        # Brighter cool-slate sunset ocean fallback (V up to 128, edge-touching large water body).
        bright_dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 128.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        bright_foam = ((vv >= 132.0) & (ss <= 125) & ((b - g) >= -4.0)).astype(np.uint8) * 255
        bright_foam = cv2.morphologyEx(
            bright_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(bright_foam)) >= 200:
            bright_foam = cv2.dilate(
                bright_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            bright_dusk_core[bright_foam > 0] = 0
        bright_dusk_core = cv2.morphologyEx(
            bright_dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_bd, lbl_bd, st_bd, _ = cv2.connectedComponentsWithStats(bright_dusk_core)
        bright_dusk_ocean = np.zeros_like(bright_dusk_core)
        for lbl in range(1, num_bd):
            x, y, bw, bh, area = st_bd[lbl]
            if area >= 20000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                cm = lbl_bd == lbl
                if float(np.median((b - g)[cm])) >= 7.5:
                    bright_dusk_ocean[cm] = 255
        if int(np.count_nonzero(bright_dusk_ocean)) >= max(25000, strict_area * 2):
            bright_dusk_ocean = cv2.morphologyEx(
                bright_dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            bright_dusk_ocean[bright_foam > 0] = 0
            return bright_dusk_ocean

        # Peak crimson/plum sunset reflection fallback: intense warm sky reflection turns
        # calm deep ocean into muted low-saturation plum/mauve (S in [18, 105], V in [40, 122],
        # |B - G| <= 10, R - B in [-5, 38], R - G in [8, 35], low spatial variance), staying
        # separated from saturated red sunset sand (S >= 120, R - B >= 50), green grass (G > R),
        # and beige inland plazas (G - B >= 15).
        plum_core = (
            (ss >= 18)
            & (ss <= 105)
            & (vv >= 40.0)
            & (vv <= 122.0)
            & ((g - b) <= 10.0)
            & ((b - g) >= -10.0)
            & ((r - b) >= -5.0)
            & ((r - b) <= 38.0)
            & ((r - g) >= 8.0)
            & ((r - g) <= 35.0)
        ).astype(np.uint8) * 255
        plum_foam = ((vv >= 125.0) & (ss <= 120)).astype(np.uint8) * 255
        plum_foam = cv2.morphologyEx(
            plum_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(plum_foam)) >= 200:
            plum_foam = cv2.dilate(
                plum_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            plum_core[plum_foam > 0] = 0
        plum_core = cv2.morphologyEx(
            plum_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plum_core)
        plum_ocean = np.zeros_like(plum_core)
        for lbl in range(1, num_p):
            x, y, bw, bh, area = st_p[lbl]
            if area >= 25000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                sub_mask = lbl_p == lbl
                if float(np.std(vv[sub_mask])) <= 22.0:
                    plum_ocean[sub_mask] = 255
        if int(np.count_nonzero(plum_ocean)) >= max(30000, strict_area * 2):
            plum_ocean = cv2.morphologyEx(
                plum_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            plum_ocean[plum_foam > 0] = 0
            inv_p = cv2.bitwise_not(plum_ocean)
            nh_p, lh_p, sh_p, _ = cv2.connectedComponentsWithStats(inv_p)
            for lbl in range(1, nh_p):
                if sh_p[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_p[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(plum_foam[lh_p == lbl] > 0)) < 0.25:
                            plum_ocean[lh_p == lbl] = 255
            return plum_ocean

        # Sunlit morning / shallow tropical-teal coastal ocean fallback: under dawn or
        # tropical coastal lighting, open ocean shifts from deep royal blue (B - G >= 10)
        # into bright turquoise/emerald-teal (H in [78, 96], S >= 140, B - G in [-36, +16])
        # while remaining strongly red-absorbed (R/B <= 0.46, R/G <= 0.43), optically smooth,
        # and bordered by sunlit beach sand and white breaking surf foam — separating true
        # tropical beaches from textured moonlit grass, sunlit lawns, and inland town plazas.
        teal_seed = (
            (hh >= 75.0)
            & (hh <= 96.0)
            & (ss >= 140.0)
            & (vv >= 85.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.48)
            & ((r / np.maximum(g, 1.0)) <= 0.43)
            & ((b - g) >= -38.0)
            & ((b - g) <= 18.0)
        ).astype(np.uint8) * 255
        teal_seed = cv2.morphologyEx(
            teal_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        num_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(teal_seed)
        if num_t > 1:
            teal_ocean = np.zeros_like(teal_seed)
            vv_hf: np.ndarray | None = None
            wet_sand_all: np.ndarray | None = None
            white_foam_all: np.ndarray | None = None
            hud_t: np.ndarray | None = None
            for lbl in range(1, num_t):
                if st_t[lbl, cv2.CC_STAT_AREA] < 18000:
                    continue
                cm = lbl_t == lbl
                cm_v = vv[cm]
                med_v = float(np.median(cm_v))
                p90_v = float(np.percentile(cm_v, 90))
                if med_v < 100.0 or p90_v < 110.0:
                    continue
                if vv_hf is None:
                    vv_f_t = vv.astype(np.float32)
                    vv_hf = np.abs(vv_f_t - cv2.GaussianBlur(vv_f_t, (0, 0), 2.0))
                med_hf = float(np.median(vv_hf[cm]))
                if wet_sand_all is None:
                    wet_sand_all = (hh >= 6.0) & (hh <= 35.0) & (vv >= 55.0) & ((r - b) >= 15.0)
                    white_foam_all = (ss <= 55.0) & (vv >= 160.0)
                    hud_t = build_hud_mask(fh, fw)
                cm_u8 = cm.astype(np.uint8) * 255
                border_raw = (
                    cv2.dilate(cm_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
                ) & (~cm)
                if not np.any(border_raw):
                    continue
                if med_v < 120.0 or p90_v < 134.0:
                    # Lower-luminance warm-morning teal beach requires genuine non-HUD beach sand
                    # and breaking surf foam directly along its border so shaded inland meadows
                    # near corner HUD buttons can never pass.
                    border_clean = border_raw & (hud_t == 0)
                    if int(np.count_nonzero(border_clean)) < 400:
                        continue
                    sand_r = float(np.mean(wet_sand_all[border_clean]))
                    foam_r = float(np.mean(white_foam_all[border_clean]))
                    if sand_r < 0.09 or foam_r < 0.08 or med_hf > 0.70:
                        continue
                else:
                    sand_r = float(np.mean(wet_sand_all[border_raw]))
                    foam_r = float(np.mean(white_foam_all[border_raw]))
                    if sand_r < 0.06 or foam_r < 0.04:
                        continue
                    hf_cap = 1.05 if (sand_r >= 0.12 and foam_r >= 0.08) else 0.78
                    if med_hf > hf_cap:
                        continue
                teal_ocean[cm] = 255
            if int(np.count_nonzero(teal_ocean)) >= 18000:
                teal_ocean = _fast_morph_close(teal_ocean, 31)
                inv_t = cv2.bitwise_not(teal_ocean)
                nh_t, lh_t, sh_t, _ = cv2.connectedComponentsWithStats(inv_t)
                for lbl in range(1, nh_t):
                    if sh_t[lbl, cv2.CC_STAT_AREA] <= 28000:
                        x, y, bw, bh, _ = sh_t[lbl]
                        if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                            teal_ocean[lh_t == lbl] = 255
                return teal_ocean
    return _extend_sunlit_teal_shelf(ocean)


def _extract_ema_tracked_ocean(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    tracker: CoastalAdaptiveTracker,
    *,
    min_area: int = 22000,
) -> np.ndarray | None:
    """Continuity fallback using the session's confirmed ocean EMA during lighting transitions.

    Never overrides successful static tiers; enforces hard anti-surf/anti-sand/anti-grass/
    anti-plaza guardrails, edge-touching large-body calm uniformity, and a bounded anchor
    drift envelope so EMA tracking can bridge dusk/midnight gaps without drifting onto land.
    """
    if not tracker.ocean_ready:
        return None
    fh, fw = b.shape[:2]
    vf = vv.astype(np.float32)
    bg = b - g
    rb = r - b

    # Hard anti-surf & anti-land physical guardrails (never relaxed by EMA).
    glow_surf = (
        (hh >= 95)
        & (hh <= 118)
        & (ss >= 140)
        & (vf >= tracker.ema_v + 38.0)
        & (bg >= tracker.ema_bg + 16.0)
    )
    bright_foam = (vf >= max(tracker.ema_v + 34.0, 118.0)) & (ss <= 135)
    foam_u8 = (glow_surf | bright_foam).astype(np.uint8) * 255
    foam_u8 = cv2.morphologyEx(
        foam_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    if int(np.count_nonzero(foam_u8)) >= 200:
        foam_u8 = cv2.dilate(
            foam_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        not_foam = foam_u8 == 0
    else:
        not_foam = np.ones((fh, fw), dtype=bool)

    not_red_sand = ~((ss >= 115) & (rb >= 40.0))
    not_green_land = (g - b) < 12.0
    not_beige_plaza = ~(((g - b) >= 10.0) & ((r - g) >= 8.0))

    tol_b = max(22.0, min(36.0, 3.2 * tracker.ema_b_std))
    tol_g = max(22.0, min(36.0, 3.2 * tracker.ema_g_std))
    tol_r = max(22.0, min(36.0, 3.2 * tracker.ema_r_std))
    tol_bg = max(16.0, min(28.0, 2.8 * tracker.ema_bg_std))
    tol_rb = max(24.0, min(36.0, 3.0 * tracker.ema_rb_std))

    ema_core = (
        (np.abs(b - tracker.ema_b) <= tol_b)
        & (np.abs(g - tracker.ema_g) <= tol_g)
        & (np.abs(r - tracker.ema_r) <= tol_r)
        & (np.abs(bg - tracker.ema_bg) <= tol_bg)
        & (np.abs(rb - tracker.ema_rb) <= tol_rb)
        & (vf >= max(14.0, tracker.ema_v - 30.0))
        & (vf <= min(235.0, tracker.ema_v + 30.0))
        & not_foam
        & not_red_sand
        & not_green_land
        & not_beige_plaza
    ).astype(np.uint8) * 255

    ema_core = cv2.morphologyEx(
        ema_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    num_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(ema_core)
    ema_ocean = np.zeros_like(ema_core)
    lap_vf: np.ndarray | None = None
    for lbl in range(1, num_e):
        x, y, bw, bh, area = st_e[lbl]
        if area >= 22000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
            sub_mask = lbl_e == lbl
            if float(np.std(vf[sub_mask])) <= 24.0 and float(np.std(bg[sub_mask])) <= 18.0:
                # Reject high-frequency tufted night grass blades under tree/cliff shadows
                # (median |Laplacian(V)| ~ 4.0 vs smooth calm twilight/night water <= 2.0).
                if lap_vf is None:
                    lap_vf = np.abs(cv2.Laplacian(vf, cv2.CV_32F, ksize=3))
                if float(np.median(lap_vf[sub_mask])) <= 3.0:
                    ema_ocean[sub_mask] = 255

    if int(np.count_nonzero(ema_ocean)) < min_area:
        return None

    ema_ocean = cv2.morphologyEx(
        ema_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    ema_ocean[~not_foam] = 0
    inv_e = cv2.bitwise_not(ema_ocean)
    nh_e, lh_e, sh_e, _ = cv2.connectedComponentsWithStats(inv_e)
    for lbl in range(1, nh_e):
        if sh_e[lbl, cv2.CC_STAT_AREA] <= 22000:
            x, y, bw, bh, _ = sh_e[lbl]
            if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                if float(np.mean(~not_foam[lh_e == lbl])) < 0.25:
                    ema_ocean[lh_e == lbl] = 255

    mask_s = ema_ocean[::8, ::8] > 0
    if int(np.count_nonzero(mask_s)) < 300:
        return None
    new_b = float(np.median(b[::8, ::8][mask_s]))
    new_g = float(np.median(g[::8, ::8][mask_s]))
    new_r = float(np.median(r[::8, ::8][mask_s]))
    new_v = float(np.median(vf[::8, ::8][mask_s]))
    new_s = float(np.median(ss[::8, ::8][mask_s]))
    new_bg = new_b - new_g
    new_rb = new_r - new_b

    # Enforce bounded drift envelope relative to the last static-confirmed ocean anchor.
    if (
        abs(new_v - tracker.anchor_v) > 45.0
        or abs(new_bg - tracker.anchor_bg) > 28.0
        or abs(new_rb - tracker.anchor_rb) > 45.0
    ):
        return None

    tracker.observe_ema_ocean(new_b, new_g, new_r, new_v, new_s, new_bg, new_rb)
    return ema_ocean


def segment_coastal_scene(
    bgr: np.ndarray,
    *,
    tracker: CoastalAdaptiveTracker | None = None,
    use_ai: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return `(ocean_mask, pier_mask)` using AI coastal segmentation when available.

    When `CoastalSegmenterAI` is ready and `use_ai=True`, performs a single lightweight
    ONNX forward pass (`~20 ms` CPU) yielding both lighting-invariant open ocean
    (including morning shallow-teal water while rejecting inland grass/snow/plazas)
    and wooden coastal piers/ramps for proactive obstacle bypass. Falls back cleanly
    to legacy OpenCV segmentation when `use_ai=False` or weights are absent.
    """
    if use_ai:
        seg_ai = get_coastal_segmenter()
        if seg_ai is not None:
            res = seg_ai.segment(bgr, ocean_thr=0.50, pier_thr=0.50)
            if res is not None:
                if tracker is not None:
                    tracker.last_ocean_mode = "ai_seg" if res.ocean_px >= 15000 else "ai_lost"
                return res.ocean_mask, res.pier_mask
    return segment_open_ocean(bgr, tracker=tracker, use_ai=False), None


def segment_open_ocean(
    bgr: np.ndarray,
    *,
    tracker: CoastalAdaptiveTracker | None = None,
    use_ai: bool = True,
) -> np.ndarray:
    """Return binary uint8 mask (0/255) of deep fish-bearing ocean water across lighting modes.

    Defaults to the bundled ONNX coastal segmentation model (`CoastalSegmenterAI`) when
    available, falling back to multi-tier OpenCV optical rules + cross-frame EMA tracking
    when `use_ai=False` or ONNX weights are unavailable.
    """
    if use_ai:
        seg_ai = get_coastal_segmenter()
        if seg_ai is not None:
            res = seg_ai.segment(bgr, ocean_thr=0.50, pier_thr=0.50)
            if res is not None:
                if tracker is not None:
                    tracker.last_ocean_mode = "ai_seg" if res.ocean_px >= 15000 else "ai_lost"
                return res.ocean_mask

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    r_ratio = r / np.maximum(b, 1.0)
    fh, fw = bgr.shape[:2]

    ocean = _segment_open_ocean_static(b, g, r, hh, ss, vv, r_ratio, fh, fw)
    if tracker is None:
        return ocean

    static_area = int(np.count_nonzero(ocean))
    if static_area >= 20000:
        tracker.observe_static_ocean(b, g, r, ss, vv, ocean)
        return ocean

    ema_ocean = _extract_ema_tracked_ocean(
        b, g, r, hh, ss, vv, tracker, min_area=max(22000, static_area * 2)
    )
    if ema_ocean is not None:
        return ema_ocean

    tracker.observe_ocean_lost()
    return ocean


def detect_ocean_side(bgr: np.ndarray, ocean_mask: np.ndarray | None = None) -> str | None:
    """Infer whether deep ocean lies on the `"left"` or `"right"` half of the screen."""
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    band = ocean[110:600, :]
    mid = band.shape[1] // 2
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0))
    if max(left_ratio, right_ratio) < 0.04:
        return None
    if abs(left_ratio - right_ratio) < 0.02:
        return "left" if left_ratio >= right_ratio else "right"
    return "left" if left_ratio > right_ratio else "right"


def extend_ocean_with_surf(
    bgr: np.ndarray,
    ocean_mask: np.ndarray,
    *,
    pier_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Attach connected bright cool-white nearshore surf foam to `ocean_mask` for steering only.

    On sunlit beaches (e.g. daytime bright surf), animated white/pale-aqua surf foam can span
    180-260 px between the invisible water collider and the deep turquoise ocean mask. Including
    only cool/neutral bright surf pixels strictly connected to an already-confirmed ocean body
    (within a bounded nearshore strip, excluding piers, warm dry sand, and the player avatar)
    keeps coastline steering on walkable sand instead of driving head-first into the water wall.
    """
    if (
        bgr is None
        or ocean_mask is None
        or bgr.size == 0
        or ocean_mask.size == 0
        or not hasattr(cv2, "connectedComponentsWithStats")
        or int(np.count_nonzero(ocean_mask)) < 15000
    ):
        return ocean_mask

    h, w = ocean_mask.shape[:2]
    sw, sh = max(16, w // 2), max(16, h // 2)
    bgr_s = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    oc_s = cv2.resize(ocean_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)

    b = bgr_s[:, :, 0].astype(np.int16)
    g = bgr_s[:, :, 1].astype(np.int16)
    r = bgr_s[:, :, 2].astype(np.int16)
    v = np.maximum(np.maximum(b, g), r)

    # Cool/neutral bright white surf foam or pale-aqua sunlit surf:
    # - V >= 175 and R >= 120 require genuine bright white/pale foam, excluding night shadows,
    #   dark boulders, wet sand, and glowing cyan night water caustics (high B/G, low R);
    # - B >= R - 10 & G >= R - 5 excludes warm dry/sunset sand (B - R ~ -55..-80);
    # - B - G >= -18 excludes bright yellow-green inland grass.
    cool_surf = (
        (v >= 175)
        & (r >= 120)
        & ((b - r) >= -10)
        & ((g - r) >= -5)
        & ((b - g) >= -18)
    ).astype(np.uint8) * 255

    if pier_mask is not None and pier_mask.size > 0:
        pr_s = cv2.resize(pier_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        cool_surf[pr_s > 0] = 0
    # Exclude the player avatar silhouette so bright white/cyan outfits never bridge surf inland.
    cv2.circle(cool_surf, (sw // 2, int(sh * 0.58)), max(12, int(sw * 0.038)), 0, -1)

    near_oc = cv2.dilate(oc_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)), iterations=5)
    cand = cv2.bitwise_and(cool_surf, near_oc)
    if int(np.count_nonzero(cand)) < 400:
        return ocean_mask

    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    union = cv2.bitwise_or(oc_s, cand)
    num, lbl, _, _ = cv2.connectedComponentsWithStats(union)
    out_s = oc_s.copy()
    for comp in range(1, num):
        if np.any(oc_s[lbl == comp] > 0):
            out_s[lbl == comp] = 255
    return cv2.resize(out_s, (w, h), interpolation=cv2.INTER_NEAREST)


def _row_shoreline_edge(
    row: np.ndarray,
    ocean_side: str,
    *,
    center_x: int,
    bridge_px: int = 48,
    min_run_px: int = 25,
) -> float | None:
    """提取单行内属于当前巡逻海侧（`ocean_side`）的陆海交界点 `x`。

    在细长半岛、岬角或圆弧凸滩尖端，海面会从画面顶端同时绕到角色左右两侧并连成同一连通域；
    若简单取整行最左/最右像素，会将半岛另一侧的对岸海面错当成本侧岸线，导致镜头左右来回抖动。
    此处先合并 `< bridge_px` 的碎浪空隙得到连续海面区段，再以角色所在陆地中心列 `center_x`
    为参考，只选取当前海侧的陆海交界，同时完整保留 90° 内凹深水墙横跨画面时的内陆转向信号。
    """
    xs = np.nonzero(row)[0]
    if xs.size < min_run_px:
        return None
    gaps = np.nonzero(np.diff(xs) >= bridge_px)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [xs.size - 1]))
    runs = [
        (int(xs[s]), int(xs[e]))
        for s, e in zip(starts, ends)
        if (int(xs[e]) - int(xs[s]) + 1) >= min_run_px
    ]
    if not runs:
        return None

    w = int(row.size)
    if ocean_side == "right":
        for idx, (r0, r1) in enumerate(runs):
            if r0 <= center_x <= r1:
                if idx + 1 < len(runs) and (runs[idx + 1][0] - r1) >= 100 and r0 <= 120:
                    return float(runs[idx + 1][0])
                return float(r0)
        right_runs = [r for r in runs if r[0] > center_x]
        return float(right_runs[0][0]) if right_runs else None

    for idx, (r0, r1) in enumerate(runs):
        if r0 <= center_x <= r1:
            if idx - 1 >= 0 and (r0 - runs[idx - 1][1]) >= 100 and r1 >= (w - 120):
                return float(runs[idx - 1][1])
            return float(r1)
    left_runs = [r for r in runs if r[1] < center_x]
    return float(left_runs[-1][1]) if left_runs else None


def analyze_coastline(
    bgr: np.ndarray,
    ocean_side: str,
    *,
    desired_offset_px: float = 140.0,
    ocean_mask: np.ndarray | None = None,
) -> CoastlineState:
    """Measure the shoreline drop-off boundary and compute pure-pursuit steering error.

    When `ocean_side == "left"`, we trace the rightmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 - desired_offset_px`.
    When `ocean_side == "right"`, we trace the leftmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 + desired_offset_px`.
    In both orientations, `steer_err_x > 0` means yaw right (`dx > 0`) and
    `steer_err_x < 0` means yaw left (`dx < 0`).
    """
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    fh, fw = ocean.shape[:2]
    ocean_ratio = float(np.mean(ocean[110:600, :] > 0))
    front_band = ocean[110:260, 480:800]
    front_ocean_ratio = float(np.mean(front_band > 0)) if front_band.size else 0.0
    inland_band = ocean[140:560, 680:] if ocean_side == "left" else ocean[140:560, :600]
    inland_ocean_ratio = float(np.mean(inland_band > 0)) if inland_band.size else 0.0

    # Select connected ocean component(s) belonging to the active coast side.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ocean)
    side_ocean = np.zeros_like(ocean)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 8000:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if ocean_side == "left" and x0 < fw // 2:
            side_ocean[labels == lbl] = 255
        elif ocean_side == "right" and x1 > fw // 2:
            side_ocean[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    center_x = fw // 2
    for y in range(140, 500, 10):
        edge_x = _row_shoreline_edge(side_ocean[y, :], ocean_side, center_x=center_x)
        if edge_x is None:
            continue
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    side_sign = 1.0 if ocean_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        blended_x = 0.72 * ahead_x + 0.28 * side_x
        steer_err_x = blended_x - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return CoastlineState(
        ocean_side=ocean_side,
        ocean_ratio=ocean_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_coast=len(ahead_xs) >= 4,
        front_ocean_ratio=front_ocean_ratio,
        inland_ocean_ratio=inland_ocean_ratio,
    )


def plan_coastal_contour_2d(
    ocean_mask: np.ndarray | None,
    ocean_side: str,
    *,
    pier_mask: np.ndarray | None = None,
    desired_offset_px: float = 55.0,
    lookahead_px: float = 165.0,
    preview_px: float = 280.0,
    player_xy: tuple[float, float] = (640.0, 420.0),
) -> Contour2DPlan | None:
    """基于 2D 欧氏距离场等高线与有向弧长纯追踪计算海岸巡逻转向目标。

    相比传统一维水平扫描线，此方法在俯视 2D 平面内直接提取距深海与木码头 `desired_offset_px`
    的等高线，按 `ocean_side` 利用距离场梯度确定唯一顺/逆时针巡逻方向，再沿等高线向前量取
    固定弧长的前瞻点：天然统一处理尖峰岬角、圆弧半岛、90° 内凹直角湾与岸边木码头。
    """
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return None
    h, w = ocean_mask.shape[:2]
    scale = 0.25
    sw = max(32, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))

    # 1. 去噪：仅保留接触画面外缘且面积足够的真实深海连通域（自动剔除内陆孤立水洼/发蓝礁石假海面），
    #    防止孤立假海面在陆地内部形成闭合等高环把巡逻箭头反向拉偏。
    oc_s = cv2.resize((ocean_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    num_o, lbl_o, stats_o, _ = cv2.connectedComponentsWithStats(oc_s)
    min_oc_s = max(20, int(round(4000.0 * scale * scale)))
    border_s = np.zeros((sh, sw), dtype=np.uint8)
    fallback_s = np.zeros((sh, sw), dtype=np.uint8)
    for lbl in range(1, num_o):
        if int(stats_o[lbl, cv2.CC_STAT_AREA]) < min_oc_s:
            continue
        x0 = int(stats_o[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats_o[lbl, cv2.CC_STAT_TOP])
        bw = int(stats_o[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_o[lbl, cv2.CC_STAT_HEIGHT])
        fallback_s[lbl_o == lbl] = 255
        if x0 <= 1 or y0 <= 1 or (x0 + bw) >= (sw - 1) or (y0 + bh) >= (sh - 1):
            border_s[lbl_o == lbl] = 255
    blocked_s = border_s if int(np.count_nonzero(border_s)) >= min_oc_s else fallback_s
    if int(np.count_nonzero(blocked_s)) < min_oc_s:
        return None

    # 2. 合并木码头障碍并轻微膨胀约 20px，使等高线自然沿码头内陆侧平滑绕过。
    if pier_mask is not None and getattr(pier_mask, "ndim", 0) >= 2 and pier_mask.size > 0:
        pr_s = cv2.resize((pier_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        num_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(pr_s)
        min_pr_s = max(12, int(round(1200.0 * scale * scale)))
        clean_pr = np.zeros((sh, sw), dtype=np.uint8)
        for lbl in range(1, num_p):
            if int(stats_p[lbl, cv2.CC_STAT_AREA]) >= min_pr_s:
                clean_pr[lbl_p == lbl] = 255
        if np.any(clean_pr):
            clean_pr = cv2.dilate(clean_pr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            blocked_s = cv2.bitwise_or(blocked_s, clean_pr)

    # 3. 2D 欧氏距离场：每个陆地像素到最近深海/木码头的真实像素距离（1/4 尺度）。
    dist = cv2.distanceTransform((blocked_s == 0).astype(np.uint8), cv2.DIST_L2, 5)
    px_s = float(player_xy[0]) * scale
    py_s = float(player_xy[1]) * scale
    p_ix = int(np.clip(round(px_s), 0, sw - 1))
    p_iy = int(np.clip(round(py_s), 0, sh - 1))
    player_ocean_dist_px = float(dist[p_iy, p_ix]) / scale

    d_target = max(6.0, float(desired_offset_px) * scale)

    def _extract_shore_chains(d_thr: float) -> list[tuple[np.ndarray, bool]]:
        safe = (dist >= d_thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(safe, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        chains: list[tuple[np.ndarray, bool]] = []
        margin = 3
        for cnt in cnts:
            pts = cnt[:, 0, :]
            if len(pts) < 12:
                continue
            is_shore = (
                (pts[:, 0] >= margin)
                & (pts[:, 0] <= sw - 1 - margin)
                & (pts[:, 1] >= margin)
                & (pts[:, 1] <= sh - 1 - margin)
            )
            if not np.any(is_shore):
                continue
            if np.all(is_shore):
                chains.append((pts.astype(np.float32), True))
                continue
            first_off = int(np.nonzero(~is_shore)[0][0])
            pts_r = np.roll(pts, -first_off, axis=0)
            sh_r = np.roll(is_shore, -first_off)
            idx = np.nonzero(sh_r)[0]
            splits = np.nonzero(np.diff(idx) > 1)[0]
            starts = np.concatenate(([0], splits + 1))
            ends = np.concatenate((splits, [len(idx) - 1]))
            for s, e in zip(starts, ends):
                seg = pts_r[idx[s] : idx[e] + 1]
                if len(seg) >= 10:
                    chains.append((seg.astype(np.float32), False))
        return chains

    chains = _extract_shore_chains(d_target)
    if not chains:
        chains = _extract_shore_chains(max(4.0, d_target * 0.55))
    if not chains:
        return None

    long_chains = [ch for ch in chains if len(ch[0]) >= 16]
    if long_chains:
        chains = long_chains

    # 4. 用距离场法向梯度定向每条等高线：确保前行方向始终把深海保持在 `ocean_side`。
    oriented: list[tuple[np.ndarray, bool]] = []
    for pts, is_closed in chains:
        n = len(pts)
        step = max(2, min(6, n // 4))
        votes = 0.0
        for i in range(0, n, max(1, n // 12)):
            p0 = pts[(i - step) % n] if is_closed else pts[max(0, i - step)]
            p1 = pts[(i + step) % n] if is_closed else pts[min(n - 1, i + step)]
            tx, ty = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            norm = math.hypot(tx, ty)
            if norm < 1e-3:
                continue
            tx /= norm
            ty /= norm
            rx, ry = -ty, tx  # 画面坐标系 (+x 右, +y 下) 下切线右侧法向
            cx, cy = float(pts[i, 0]), float(pts[i, 1])
            probe = 3.0
            rx_p = int(np.clip(round(cx + rx * probe), 0, sw - 1))
            ry_p = int(np.clip(round(cy + ry * probe), 0, sh - 1))
            lx_p = int(np.clip(round(cx - rx * probe), 0, sw - 1))
            ly_p = int(np.clip(round(cy - ry * probe), 0, sh - 1))
            diff = float(dist[ly_p, lx_p] - dist[ry_p, rx_p])
            votes += diff if ocean_side == "right" else -diff
        if votes < 0.0:
            pts = pts[::-1].copy()
        oriented.append((pts, is_closed))

    # 5. 选取距角色最近的等高线轨道及其垂足点 `i0`。
    best: tuple[float, int, np.ndarray, bool] | None = None
    for pts, is_closed in oriented:
        d2 = (pts[:, 0] - px_s) ** 2 + (pts[:, 1] - py_s) ** 2
        i0 = int(np.argmin(d2))
        min_d = math.sqrt(float(d2[i0]))
        if best is None or min_d < best[0]:
            best = (min_d, i0, pts, is_closed)
    assert best is not None
    min_d_s, i0, pts, is_closed = best
    dist_to_lane_px = min_d_s / scale

    # 离岸较远时适当缩短前瞻弧长，优先拉回贴岸轨道；在轨上时使用完整前瞻弧长平滑过弯。
    eff_look_px = max(95.0, float(lookahead_px) - 0.35 * max(0.0, dist_to_lane_px - 100.0))

    def _march_arc(arc_px: float) -> tuple[float, float, float]:
        n = len(pts)
        target_s = max(8.0, arc_px * scale)
        acc = 0.0
        cur = i0
        steps = 0
        while acc < target_s and steps < n - 1:
            nxt = (cur + 1) % n if is_closed else cur + 1
            if nxt >= n:
                break
            acc += math.hypot(float(pts[nxt, 0] - pts[cur, 0]), float(pts[nxt, 1] - pts[cur, 1]))
            cur = nxt
            steps += 1
        end_x, end_y = float(pts[cur, 0]), float(pts[cur, 1])
        # 若角色已逼近开链末端（贴近画面边缘），沿末端切线外推，防止夹角塌缩或反转。
        if (not is_closed) and acc < 7.5 and n >= 4:
            back = max(0, cur - min(8, n - 1))
            tx = float(pts[cur, 0] - pts[back, 0])
            ty = float(pts[cur, 1] - pts[back, 1])
            norm = math.hypot(tx, ty)
            if norm > 1e-3:
                rem = max(0.0, 28.0 - acc)
                end_x += (tx / norm) * rem
                end_y += (ty / norm) * rem
        return end_x / scale, end_y / scale, acc / scale

    tx_full, ty_full, arc_ahead_px = _march_arc(eff_look_px)
    px_far, py_far, _ = _march_arc(max(eff_look_px, float(preview_px)))
    nx_full = float(pts[i0, 0]) / scale
    ny_full = float(pts[i0, 1]) / scale

    bearing_deg = math.degrees(math.atan2(tx_full - float(player_xy[0]), float(player_xy[1]) - ty_full))
    preview_bearing_deg = math.degrees(math.atan2(px_far - float(player_xy[0]), float(player_xy[1]) - py_far))

    return Contour2DPlan(
        ocean_side=ocean_side,
        bearing_deg=bearing_deg,
        preview_bearing_deg=preview_bearing_deg,
        dist_to_lane_px=dist_to_lane_px,
        player_ocean_dist_px=player_ocean_dist_px,
        target_xy=(tx_full, ty_full),
        nearest_xy=(nx_full, ny_full),
        preview_xy=(px_far, py_far),
        arc_ahead_px=arc_ahead_px,
    )


def _masked_local_means(
    fields: tuple[np.ndarray, ...],
    weight: np.ndarray,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> tuple[np.ndarray, ...]:
    """Compute smooth masked local Gaussian means for multiple fields sharing one weight mask."""
    h, w = weight.shape[:2]
    sw = max(8, w // scale)
    sh = max(8, h // scale)
    s_small = sigma / float(scale)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.GaussianBlur(w_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
    den_up = cv2.resize(den, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = den_up > 0.05
    inv_den = np.where(valid, 1.0 / np.maximum(den_up, 1e-4), 0.0)
    results: list[np.ndarray] = []
    for field in fields:
        f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(f_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
        num_up = cv2.resize(num, (w, h), interpolation=cv2.INTER_LINEAR)
        results.append(np.where(valid, num_up * inv_den, field))
    return tuple(results)


def _masked_local_mean(
    field: np.ndarray,
    weight: np.ndarray,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> np.ndarray:
    """Compute a smooth masked local Gaussian mean via 1/scale downsampling (~10x faster)."""
    return _masked_local_means((field,), weight, sigma=sigma, scale=scale)[0]


def _coastal_gain_sample(current: float, sent: int, observed: int) -> float | None:
    # A clipped displacement can look like a consistent but much higher gain.
    # Bound both the update and the value used by this cast, not just persistence.
    if abs(sent) < 40 or abs(observed) < 10:
        return None
    ratio = sent / observed
    if not 1.2 <= ratio <= 7.5:
        return None
    delta = max(-0.40, min(0.40, 0.30 * (ratio - current)))
    return max(1.8, min(6.5, current + delta))


def _coastal_pull_target(
    cx: int,
    cy: int,
    land_dir: int,
    waypoint: tuple[int, int],
    *,
    forced_vertical_side: int | None = None,
    player_x: int = 640,
) -> tuple[int, int]:
    """Cross the player's column outside the observed ~108 px inner cast limit."""
    inland = (cx - player_x) * land_dir
    if inland >= 125:
        return waypoint
    # Stay on the same side vertically so even a ring already on the inner
    # boundary can leave tangentially. When `forced_vertical_side` (-1=up, +1=down)
    # is set after stalling against a cast boundary, commit to that absolute lane
    # so crossing y=420 never oscillates back into the blocked edge.
    if forced_vertical_side in (-1, 1):
        go_down = forced_vertical_side > 0
    else:
        go_down = cy > 420
    bypass_y = 420 + (160 if go_down else -160)
    if inland < 0 and abs(cy - 420) < 112:
        return (player_x - land_dir * 125, bypass_y)
    return (waypoint[0], bypass_y)


def _split_reticle_move(
    dx: int,
    dy: int,
    *,
    max_dy_chunk: int = 260,
    max_dx_chunk: int | None = None,
) -> list[tuple[int, int]]:
    """Split large reticle deltas into legal per-event chunks within safe camera step bounds."""
    if dx == 0 and dy == 0:
        return []
    cap_x = min(480, max_dx_chunk) if max_dx_chunk and max_dx_chunk > 0 else 480
    cap_y = min(260, max_dy_chunk) if max_dy_chunk > 0 else 260
    n_y = (abs(dy) + cap_y - 1) // cap_y
    n_x = (abs(dx) + cap_x - 1) // cap_x
    chunks = max(n_x, n_y)
    if chunks <= 1:
        return [(dx, dy)]
    out: list[tuple[int, int]] = []
    rem_x, rem_y = dx, dy
    for k in range(chunks, 0, -1):
        step_x = int(round(rem_x / k))
        step_y = int(round(rem_y / k))
        out.append((step_x, step_y))
        rem_x -= step_x
        rem_y -= step_y
    return out


def _has_nearby_bullseye_beacon(
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    cx: float,
    cy: float,
    *,
    search_radius: int = 68,
    min_max_dist: float = 36.0,
    dist_scale: float = 2.45,
) -> bool:
    """Detect whether (cx, cy) sits next to a floating 「寻找友邻」 cyan bullseye beacon (`◎`).

    `◎` has a unique scale-invariant 3-layer concentric profile (white center dot ->
    dark charcoal ring -> vivid bright cyan outer ring) that natural water/fish never match.
    Used to reject the attached solid yellow off-screen arrow (`▸`) in both AI and CV gold-fish
    branches without masking real dark fish swimming nearby.
    """
    h, w = vv.shape[:2]
    x0 = max(0, int(round(cx)) - search_radius)
    x1 = min(w, int(round(cx)) + search_radius + 1)
    y0 = max(0, int(round(cy)) - search_radius)
    y1 = min(h, int(round(cy)) + search_radius + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    ph = hh[y0:y1, x0:x1]
    ps = ss[y0:y1, x0:x1]
    pv = vv[y0:y1, x0:x1]
    dk = ((pv <= 105.0) & (ps <= 95.0)).astype(np.uint8)
    if int(np.count_nonzero(dk)) < 25:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(dk)
    pw, ph_h = pv.shape[1], pv.shape[0]
    for lbl in range(1, n):
        bx, by, bw, bh, area = stats[lbl]
        if area < 35 or area > 480 or bw < 8 or bh < 8 or bw > 28 or bh > 28:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 1.45:
            continue
        pcx = bx + bw * 0.5
        pcy = by + bh * 0.5
        pr = max(bw, bh) * 0.5
        beacon_r = pr * 1.85
        if math.hypot((x0 + pcx) - cx, (y0 + pcy) - cy) > max(min_max_dist, beacon_r * dist_scale):
            continue
        cx_i, cy_i = int(round(pcx)), int(round(pcy))
        center_v = float(
            np.max(pv[max(0, cy_i - 2) : min(ph_h, cy_i + 3), max(0, cx_i - 2) : min(pw, cx_i + 3)])
        )
        if center_v < 155.0:
            continue
        rd = max(3.0, pr * 0.68)
        rxd = np.round(pcx + rd * _BEACON_COS).astype(int)
        ryd = np.round(pcy + rd * _BEACON_SIN).astype(int)
        okd = (rxd >= 0) & (rxd < pw) & (ryd >= 0) & (ryd < ph_h)
        if int(okd.sum()) < 14:
            continue
        if float(np.mean((pv[ryd[okd], rxd[okd]] <= 115.0) & (ps[ryd[okd], rxd[okd]] <= 105.0))) < 0.75:
            continue
        for sc in (1.32, 1.50):
            rc = max(6.5, pr * sc)
            rxc = np.round(pcx + rc * _BEACON_COS).astype(int)
            ryc = np.round(pcy + rc * _BEACON_SIN).astype(int)
            okc = (rxc >= 0) & (rxc < pw) & (ryc >= 0) & (ryc < ph_h)
            if int(okc.sum()) < 14:
                continue
            frac = float(
                np.mean(
                    (ph[ryc[okc], rxc[okc]] >= 80.0)
                    & (ph[ryc[okc], rxc[okc]] <= 108.0)
                    & (ps[ryc[okc], rxc[okc]] >= 90.0)
                    & (pv[ryc[okc], rxc[okc]] >= 195.0)
                )
            )
            if frac >= 0.80:
                return True
    return False


def detect_coastal_fish_crop(
    frame: np.ndarray, ocean_side: str, ocean: np.ndarray, pier: np.ndarray | None,
    *, params: FishDetectParams = BASELINE.fish_detect,
) -> list[FishShadow]:
    """Second scale for patrol only. Keep all gates in the same image coordinates."""
    if not params.crop_enabled or frame is None or ocean is None or frame.shape[:2] != (720, 1280):
        return []
    detector = get_fish_detector()
    if detector is None:
        return []
    # 800x480 -> 640x384, 1.6x the linear sampling of the full-frame pass.
    x, y = (416 if ocean_side == "right" else 64), 110
    roi = np.s_[y:y + 480, x:x + 800]
    water = ocean[roi]
    if cv2.countNonZero(water) < 48000:
        return []
    hits = detector.detect(
        frame[roi], conf_fish=params.crop_conf, conf_gold=0.55, min_y=24, max_y=454,
        hud_mask=_fish_hud_mask(frame)[roi], water_mask=water, max_water_dist_px=8.0,
        pier_mask=pier[roi] if pier is not None else None, player_xy=(640 - x, 420 - y),
    )
    result = []
    for hit in hits:
        bx, by, bw, bh = hit.box
        if (
            hit.is_gold or not 470 <= hit.area_px <= 8500 or not 110 <= hit.dist_to_player <= 490
            or bx < 3 or by < 3 or bx + bw >= 797 or by + bh >= 477
            or (hit.cy + y < 180 and hit.dist_to_player > 400)
        ):
            continue
        result.append(FishShadow(
            cx=hit.cx + x, cy=hit.cy + y, box=(bx + x, by + y, bw, bh),
            area_px=hit.area_px, peak_contrast=round(hit.confidence * 100, 1),
            dist_to_player=hit.dist_to_player, source="ai_fish",
        ))
    return result


def confirm_rain_fish(candidates, previous, *, frames, radius, stable):
    """A patrol owns the previous observations for one stationary view only."""
    from tidekit.vision.env_optical_features import match_positions
    if frames <= 1 or not stable:
        return candidates, []
    ai = [f for f in candidates if f.source.startswith("ai_")]
    weak = [f for f in candidates if not f.source.startswith("ai_")
            and not any(q.peak_contrast >= 65 and math.hypot(f.cx-q.cx, f.cy-q.cy) <= radius for q in ai)]
    positions = match_positions(previous, [(f.cx, f.cy) for f in weak], radius)
    pending = {id(f) for f, (_, _, n) in zip(weak, positions) if n < frames}
    return [f for f in candidates if id(f) not in pending], positions


def detect_fish_shadows(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    tracker: CoastalAdaptiveTracker | None = None,
    exclude_xy: tuple[float, float] | None = None,
    pier_mask: np.ndarray | None = None,
    use_ai: bool = True,
) -> list[FishShadow]:
    """Detect fish shadows, schools, and gold-rimmed fish across all weather/lighting modes.

    Defaults to the bundled ONNX YOLOv8n detector (`FishDetectorAI`) paired with the
    coastal ocean/pier segmentation guardrail when available, falling back to legacy
    multi-branch OpenCV contrast/hue heuristics when `use_ai=False` or weights are absent.
    """
    cfg = tracker.profile.fish_detect if tracker is not None else BASELINE.fish_detect
    h, w = bgr.shape[:2]
    if ocean_mask is not None:
        ocean = ocean_mask
    else:
        ocean, seg_pier = segment_coastal_scene(bgr, tracker=tracker, use_ai=use_ai)
        if pier_mask is None:
            pier_mask = seg_pier

    hud = _fish_hud_mask(bgr)
    if use_ai:
        fish_ai = get_fish_detector()
        if fish_ai is not None:
            # Gate detections tightly to segmented open ocean (22px nearshore buffer covers
            # 100% of real shallow-edge fish while rejecting wet-sand beach creatures such as
            # sea urchins, starfish, shells, crabs, and inland traps).
            ocean_gate = ocean if int(np.count_nonzero(ocean)) >= 8000 else np.zeros((h, w), dtype=np.uint8)
            s_fish = tracker.branch_scale("ai_fish") if tracker is not None else 1.0
            s_gold = tracker.branch_scale("ai_gold") if tracker is not None else 1.0
            conf_fish = max(cfg.ai_conf_min, min(cfg.ai_conf_max, cfg.ai_conf * s_fish))
            conf_gold = max(0.20, min(0.55, cfg.ai_gold_conf * s_gold))
            ai_hits = fish_ai.detect(
                bgr,
                conf_fish=conf_fish,
                conf_gold=conf_gold,
                min_y=65,
                max_y=max_y,
                hud_mask=hud,
                exclude_xy=exclude_xy,
                water_mask=ocean_gate,
                max_water_dist_px=22.0,
                pier_mask=pier_mask,
                player_xy=player_xy,
            )
            # Lazily convert HSV only when compact AI gold candidates exist, filtering out the
            # yellow off-screen arrow `▸` attached to a floating 「寻找友邻」 cyan bullseye beacon (`◎`)
            # without suppressing larger real gold fish swimming nearby.
            hsv_ai = (
                cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in ai_hits)
                else None
            )
            filtered_ai: list[FishShadow] = []
            for d in ai_hits:
                if (
                    d.is_gold
                    and hsv_ai is not None
                    and max(d.box[2], d.box[3]) <= 45
                    and _has_nearby_bullseye_beacon(
                        hsv_ai[:, :, 0], hsv_ai[:, :, 1], hsv_ai[:, :, 2], d.cx, d.cy
                    )
                ):
                    continue
                filtered_ai.append(
                    FishShadow(
                        cx=d.cx,
                        cy=d.cy,
                        area_px=d.area_px,
                        peak_contrast=round(d.confidence * 100.0, 1),
                        box=d.box,
                        dist_to_player=d.dist_to_player,
                        is_gold=d.is_gold,
                        source="ai_gold" if d.is_gold else "ai_fish",
                    )
                )
            return filtered_ai

    s_pri = tracker.branch_scale("primary") if tracker is not None else 1.0
    s_day = tracker.branch_scale("day_neutral") if tracker is not None else 1.0
    s_gold = tracker.branch_scale("gold") if tracker is not None else 1.0
    s_dusk = tracker.branch_scale("dusk_chroma") if tracker is not None else 1.0
    s_rim = tracker.branch_scale("night_rim") if tracker is not None else 1.0
    if exclude_xy is not None:
        # Mask the active cast reticle & its outer glow halo during aiming so the bright
        # aiming ring on dark night water is never self-detected as a moving fish shadow.
        cv2.ellipse(
            hud,
            (int(round(exclude_xy[0])), int(round(exclude_xy[1]))),
            (78, 54),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)

    # Only treat desaturated pixels outside the segmented ocean as shore sand;
    # otherwise emissive pale-gold fish outlines in deep water self-mask as sand.
    sand_like = ((ocean == 0) & (ss <= 85.0) & (vv <= 220.0)).astype(np.uint8) * 255
    sand_like = cv2.morphologyEx(
        sand_like, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    dist_from_shore = cv2.distanceTransform(ocean, cv2.DIST_L2, 5)
    dist_from_sand = cv2.distanceTransform(cv2.bitwise_not(sand_like), cv2.DIST_L2, 5)

    search = (dist_from_shore >= 8.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search[:105, :] = False
    if max_y < h:
        search[max_y:, :] = False

    # Adaptive local water baseline covering dark night through bright sunlit/moonlit/overcast water.
    r_ratio = r / np.maximum(b, 1.0)
    bg_diff = b - g
    ocean_px = ocean > 0
    ocean_px_s = ocean[::4, ::4] > 0
    if np.any(ocean_px_s):
        ocean_r_med = float(np.median(r_ratio[::4, ::4][ocean_px_s]))
        ocean_v_med = float(np.median(vv[::4, ::4][ocean_px_s]))
        ocean_h_med = float(np.median(hh[::4, ::4][ocean_px_s]))
        ocean_bg_med = float(np.median(bg_diff[::4, ::4][ocean_px_s]))
    else:
        ocean_r_med = float(np.median(r_ratio[ocean_px])) if np.any(ocean_px) else 0.12
        ocean_v_med = float(np.median(vv[ocean_px])) if np.any(ocean_px) else 120.0
        ocean_h_med = float(np.median(hh[ocean_px])) if np.any(ocean_px) else 98.0
        ocean_bg_med = float(np.median(bg_diff[ocean_px])) if np.any(ocean_px) else 20.0
    is_tropical_teal = ocean_h_med < 92.0 and ocean_v_med >= 120.0
    w_r_cap = max(0.20, min(0.46, ocean_r_med + 0.08))
    w_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 89.0
    w_f = (
        ocean_px
        & (vv >= 28.0)
        & (vv <= 220.0)
        & (r_ratio <= w_r_cap)
        & (hh >= w_h_min)
        & (hh <= 118.0)
    ).astype(np.float32)
    if int(np.count_nonzero(w_f)) < 2000 and np.any(ocean_px):
        w_f = ocean_px.astype(np.float32)
    bg_g, bg_v, bg_h = _masked_local_means((g, vv, hh), w_f, sigma=30.0)

    # Bioluminescent / bright cyan breaking surf strips used to reject dark cavities
    # sandwiched inside glowing surf ribbons without harming open-water fish shadows
    # or calm shallow shelves.
    glow_surf_mask = (
        (hh >= 92.0)
        & (hh <= 122.0)
        & (ss >= 120.0)
        & (vv >= max(ocean_v_med + 42.0, 135.0))
        & (bg_diff >= 22.0)
    )
    has_glow_surf = ocean_v_med >= 70.0 and int(np.count_nonzero(glow_surf_mask)) >= 300
    glow_ray_thetas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
    glow_ray_rs = np.arange(8.0, 61.0, 4.0, dtype=np.float32)
    glow_ray_dx = np.outer(np.cos(glow_ray_thetas), glow_ray_rs)
    glow_ray_dy = np.outer(np.sin(glow_ray_thetas), glow_ray_rs)

    def _glow_surf_enclosure(
        cx_f: float, cy_f: float, bx: int, by: int, bbw: int, bbh: int
    ) -> tuple[float, int]:
        if not has_glow_surf:
            return 0.0, 0
        ex0, ey0 = max(0, bx - 24), max(0, by - 24)
        ex1, ey1 = min(w, bx + bbw + 24), min(h, by + bbh + 24)
        near_ratio = float(np.mean(glow_surf_mask[ey0:ey1, ex0:ex1]))
        if near_ratio < 0.025:
            return near_ratio, 0
        rxs_g = np.clip(np.round(cx_f + glow_ray_dx).astype(int), 0, w - 1)
        rys_g = np.clip(np.round(cy_f + glow_ray_dy).astype(int), 0, h - 1)
        dirs = int(np.count_nonzero(np.any(glow_surf_mask[rys_g, rxs_g], axis=1)))
        return near_ratio, dirs

    g_drop = bg_g - g
    g_rel_drop = g_drop / np.maximum(bg_g, 1.0)
    v_drop = bg_v - vv
    h_shift = hh - bg_h
    dark_scale = float(np.clip(ocean_v_med / cfg.dark_reference_v, 0.55, 1.0))
    min_bg_diff = np.maximum(10.0 * dark_scale, 0.17 * bg_v)

    fish_px = (
        search
        & (g_drop >= cfg.primary_g_drop * dark_scale * s_pri)
        & (g_rel_drop >= 0.17 * s_pri)
        & (v_drop >= 7.0 * dark_scale * s_pri)
        & (h_shift >= 2.2)
        & (hh >= 99.0)
        & (hh <= 130.0)
        & ((b - g) >= min_bg_diff)
        & (r >= 2.0)
        & (r_ratio <= 0.44)
    ).astype(np.uint8) * 255

    fish_px = cv2.morphologyEx(
        fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    grouped = cv2.dilate(
        fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    )
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)

    # Compute unclipped dark silhouettes across the entire ocean (without shore-distance
    # cropping) so shadows cast from curbs, lampposts, planters, piers, or boulders remain
    # visibly attached to the water boundary instead of getting severed into fake "fish".
    # Use a 16-unit drop threshold and query the candidate's own pixels (`sub_raw`) so gentle
    # reef drop-off brightness gradients near glowing surf don't falsely merge offshore fish.
    unclipped_dark = ocean_px & ((v_drop >= 16.0) | (g_drop >= 16.0))
    _, dark_labels, _, _ = cv2.connectedComponentsWithStats(unclipped_dark.astype(np.uint8))
    shore_edge_mask = dist_from_shore <= 3.0
    shore_touch_cache: dict[int, bool] = {}

    def _is_shore_attached_shadow(
        bx: int,
        by: int,
        bbw: int,
        bbh: int,
        raw_mask: np.ndarray | None = None,
    ) -> bool:
        patch = dark_labels[by : by + bbh, bx : bx + bbw]
        nonzero = patch[raw_mask & (patch > 0)] if raw_mask is not None else patch[patch > 0]
        if nonzero.size == 0:
            return False
        u_lbls, counts = np.unique(nonzero, return_counts=True)
        dom = int(u_lbls[int(np.argmax(counts))])
        cached = shore_touch_cache.get(dom)
        if cached is not None:
            return cached
        attached = int(np.count_nonzero((dark_labels == dom) & shore_edge_mask)) >= 12
        shore_touch_cache[dom] = attached
        return attached

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    candidates: list[FishShadow] = []
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 200:
            continue
        sub_lbl = labels[y : y + bh, x : x + bw] == lbl
        sub_raw = (fish_px[y : y + bh, x : x + bw] > 0) & sub_lbl
        raw_px = int(np.sum(sub_raw))
        if raw_px < 75 or raw_px > 4500:
            continue
        if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
            continue
        ys, xs = np.nonzero(sub_raw)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
        peak_rel = float(np.percentile(g_rel_drop[y + ys, x + xs], 90))
        med_dh = float(np.median(h_shift[y + ys, x + xs]))
        if peak_dg < 11.0 * dark_scale * s_pri or peak_rel < 0.22 * s_pri or med_dh < 3.0:
            continue
        # A dark aquatic silhouette cannot sit inside a glowing surf/shallow pocket far
        # brighter than the open ocean itself.
        body_v_vals = vv[y + ys, x + xs]
        body_g_vals = g[y + ys, x + xs]
        body_v_med = float(np.median(body_v_vals))
        if body_v_med > ocean_v_med + 25.0:
            continue
        shore_d = float(dist_from_shore[int(round(cy)), int(round(cx))])
        if shore_d < 18.0 and med_dh < 4.2:
            continue
        pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
        rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
        oc_ring = ocean[rys, rxs] > 0
        if float(np.mean(oc_ring)) < 0.50:
            continue
        # True 2D dark-island check against the 360-deg surrounding ocean ring: rejects
        # 1D bright-shallow-to-dark-deep reef drop-off steps and diffuse dark wave troughs
        # where the seaward side of the ring is just as dark or bluer than the candidate.
        ring_v_p25 = float(np.percentile(vv[rys[oc_ring], rxs[oc_ring]], 25))
        ring_g_p25 = float(np.percentile(g[rys[oc_ring], rxs[oc_ring]], 25))
        ring_h_p75 = float(np.percentile(hh[rys[oc_ring], rxs[oc_ring]], 75))
        body_v_dark = float(np.percentile(body_v_vals, 15))
        body_g_dark = float(np.percentile(body_g_vals, 15))
        body_h_med = float(np.median(hh[y + ys, x + xs]))
        if (
            (ring_v_p25 - body_v_med) < 3.5 * s_pri
            or (ring_v_p25 - body_v_dark) < 7.5 * s_pri
            or (ring_g_p25 - body_g_dark) < 6.0 * s_pri
            or (body_h_med - ring_h_p75) < -0.5
        ):
            continue
        # Reject bright-pocket "dark" cavities sandwiched between glowing cyan surf ribbons:
        # a surf trough only appears darker relative to blinding adjacent surf foam (V~160..210),
        # while its own luminance stays at or above calm open ocean (or washed out in saturation),
        # whereas genuine submerged dark fish shadows remain darker than the open ocean itself.
        if has_glow_surf:
            near_glow, glow_dirs = _glow_surf_enclosure(cx, cy, int(x), int(y), int(bw), int(bh))
            if near_glow >= 0.025 and glow_dirs >= 4:
                if body_v_med >= ocean_v_med + 2.0 or (
                    body_v_med >= ocean_v_med - 4.0 and float(np.median(ss[y + ys, x + xs])) < 216.0
                ):
                    continue
        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dg,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
                source="primary",
            )
        )

    # Secondary branch A: neutral-hue / daytime dark aquatic silhouettes surrounded 360deg
    # by brighter open ocean (including morning/shallow tropical-teal beaches where fish
    # retain the water's turquoise hue while dropping sharply in luminance).
    # Requiring the 25th percentile of the 24-point surrounding ocean ring to remain clearly
    # brighter than the fish body separates real fish islands from wave troughs & shore edges.
    v_rel_drop = v_drop / np.maximum(bg_v, 1.0)
    search_day = (dist_from_shore >= 12.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search_day[:105, :] = False
    if max_y < h:
        search_day[max_y:, :] = False
    dn_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 85.0
    dn_bg_min = min(2.0, ocean_bg_med - 14.0) if is_tropical_teal else 2.0
    day_px = (
        search_day
        & (v_drop >= cfg.day_v_drop * dark_scale * s_day)
        & (v_rel_drop >= 0.15 * s_day)
        & (g_drop >= 10.0 * dark_scale * s_day)
        & (g_rel_drop >= 0.14 * s_day)
        & (hh >= dn_h_min)
        & (hh <= 130.0)
        & (bg_diff >= dn_bg_min)
        & (r_ratio <= 0.48)
    ).astype(np.uint8) * 255
    day_px = cv2.morphologyEx(
        day_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    if int(np.count_nonzero(day_px)) >= 95:
        day_grouped = cv2.dilate(
            day_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        d_num, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(day_grouped)
        for lbl in range(1, d_num):
            x, y, bw, bh, _ = d_stats[lbl]
            if max(bw, bh) > 220:
                continue
            sub_lbl = d_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (day_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 95 or raw_px > 5000:
                continue
            if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            body_v = float(np.median(vv[y + ys, x + xs]))
            body_g = float(np.median(g[y + ys, x + xs]))
            pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            # Reject shoreline boulders and surf-edge dark pockets enclosed by bright cyan surf.
            if has_glow_surf:
                near_glow_d, glow_dirs_d = _glow_surf_enclosure(
                    cx, cy, int(x), int(y), int(bw), int(bh)
                )
                if near_glow_d >= 0.03 and glow_dirs_d >= 4:
                    continue
            ring_v_p25 = float(np.percentile(vv[rys, rxs], 25))
            ring_g_p25 = float(np.percentile(g[rys, rxs], 25))
            dv25 = ring_v_p25 - body_v
            dg25 = ring_g_p25 - body_g
            min_dg25 = min(20.0 * dark_scale, max(8.0, 0.17 * ring_g_p25)) * s_day
            if (
                dv25 < 22.0 * dark_scale * s_day
                or dg25 < min_dg25
                or (dv25 / max(ring_v_p25, 1.0)) < 0.19 * s_day
                or (dg25 / max(ring_g_p25, 1.0)) < 0.17 * s_day
            ):
                continue
            if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                continue
            dist = float(np.hypot(cx - px0, cy - py0))
            candidates.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=raw_px,
                    peak_contrast=dv25,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=dist,
                    source="day_neutral",
                )
            )

    # Secondary branch B: gold-rimmed high-quality fish silhouettes inside cool deep ocean.
    # Open ocean has B > G >> R (r - b << 0), while an emissive golden rim blended over cool
    # cyan-blue water produces a yellow/chartreuse-gold outline (H in [24, 60], S in [42, 98]
    # median, G >= R) rather than desaturated white sun-glint ripples (S ~ 26..33), red-orange
    # bobber floats (H ~ 13..20, R >> G), or hyper-saturated opaque UI waypoint/buff icons
    # (S > 105, R > G).
    search_gold = (dist_from_shore >= 10.0) & (dist_from_sand >= 50.0) & (hud == 0)
    search_gold[:105, :] = False
    if max_y < h:
        search_gold[max_y:, :] = False
    # Exclude the player's own body and floating yellow overhead nameplate/title directly
    # above player_xy (default (640, 420); nameplate sits around y ~ 285..310) when wading
    # into shallow underwater seagrass surrounded by ocean_mask.
    px_i, py_i = int(round(px0)), int(round(py0))
    search_gold[
        max(0, py_i - 145) : min(h, py_i + 45),
        max(0, px_i - 48) : min(w, px_i + 48),
    ] = False
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search_gold
        & (
            (
                (hh >= 24.0)
                & (hh <= 60.0)
                & (ss >= 34.0)
                & (vv >= np.maximum(bg_v + cfg.gold_v_boost * s_gold, 115.0))
                & (rb_diff >= 4.0 * s_gold)
                & (gb_diff >= 18.0 * s_gold)
            )
            | (
                (hh >= 45.0)
                & (hh <= 67.0)
                & (ss >= 32.0)
                & (vv >= np.maximum(bg_v + 65.0 * s_gold, 200.0))
                & (rb_diff >= 1.5 * s_gold)
                & (gb_diff >= 28.0 * s_gold)
            )
        )
    ).astype(np.uint8) * 255

    if int(np.count_nonzero(gold_px)) >= 12:
        gold_grouped = cv2.dilate(
            gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_lbl = g_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 12 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            # Player nameplates & shore-edge sparkles sit within ~35px of non-ocean shore/avatar.
            if float(dist_from_shore[int(round(cy)), int(round(cx))]) < 38.0:
                continue
            med_s = float(np.median(ss[y + ys, x + xs]))
            p90_s = float(np.percentile(ss[y + ys, x + xs], 90))
            if med_s < 35.0 or med_s > 98.0 or p90_s < 46.0:
                continue
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            peak_v = float(np.percentile(vv[y + ys, x + xs], 90))
            ok_classic = peak_gold >= 6.0 * s_gold and peak_gb >= 40.0 * s_gold
            ok_bright_chartreuse = peak_v >= 210.0 and peak_gold >= 2.5 * s_gold and peak_gb >= 32.0 * s_gold
            if not (ok_classic or ok_bright_chartreuse) or peak_gb < peak_gold - 6.0:
                continue
            raw_span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            if raw_px <= 280 and raw_span <= 38 and _has_nearby_bullseye_beacon(hh, ss, vv, cx, cy):
                continue
            pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.85:
                continue
            # Ensure the surrounding ring is genuinely cool blue/cyan water, not warm sunset shore/sand.
            if float(np.median(rb_diff[rys, rxs])) > -18.0:
                continue

            # Merge with an overlapping dark-body fish shadow if both interior and gold rim matched.
            merged = False
            for idx, existing in enumerate(candidates):
                if float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 55.0:
                    ex0, ey0, ebw, ebh = existing.box
                    nx0 = min(ex0, int(x))
                    ny0 = min(ey0, int(y))
                    nx1 = max(ex0 + ebw, int(x + bw))
                    ny1 = max(ey0 + ebh, int(y + bh))
                    candidates[idx] = FishShadow(
                        cx=existing.cx,
                        cy=existing.cy,
                        area_px=existing.area_px + raw_px,
                        peak_contrast=max(existing.peak_contrast, peak_gold),
                        box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                        dist_to_player=existing.dist_to_player,
                        is_gold=True,
                        source=existing.source,
                    )
                    merged = True
                    break
            if not merged:
                if raw_px < 40:
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_gold,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        is_gold=True,
                        source="gold",
                    )
                )

    # Secondary branch C: dusk/sunset cool-chroma & plum-contrast fish silhouettes in warm-reflected water.
    # Under dusk/sunset lighting, red/magenta sky reflection mutes the ocean surface
    # (ocean R/B >= 0.48, S ~ 30..95), while underwater fish silhouettes suppress sky glare
    # and stand out as noticeably more saturated, cooler steel-blue islands (`S - bg_S`,
    # `(B - R) - bg_(B - R)`) or darkened cool-contrast shapes against crimson-plum water.
    if ocean_r_med >= cfg.dusk_rb_min and int(np.count_nonzero(ocean_px)) >= 15000:
        br = b - r
        w_dusk = (ocean_px & (vv >= 30.0) & (vv <= 125.0)).astype(np.float32)
        if tracker is not None and int(np.count_nonzero(w_dusk)) < 2000:
            w_dusk = ocean_px.astype(np.float32)
        bg_s_d = _masked_local_mean(ss, w_dusk, sigma=30.0)
        bg_br_d = _masked_local_mean(br, w_dusk, sigma=30.0)
        s_boost = ss - bg_s_d
        br_boost = br - bg_br_d
        dusk_v_cap = 105.0 if tracker is None else max(105.0, min(160.0, ocean_v_med + 12.0))

        search_dusk = (dist_from_shore >= 10.0) & (hud == 0)
        search_dusk[:95, :] = False
        if max_y < h:
            search_dusk[max_y:, :] = False
        dusk_cool_px = (
            search_dusk
            & (hh >= 97.0)
            & (hh <= 118.0)
            & (ss >= 58.0)
            & (vv >= 40.0)
            & (vv <= dusk_v_cap)
            & (s_boost >= cfg.dusk_s_boost * s_dusk)
            & (br_boost >= 7.0 * s_dusk)
            & ((b - g) >= 11.0)
        )
        dusk_dark_px = (
            search_dusk
            & (ocean_r_med >= 0.68)
            & (v_drop >= 10.0 * s_dusk)
            & ((br_boost >= 10.0 * s_dusk) | (v_drop >= 16.0 * s_dusk))
            & (vv >= 30.0)
            & (vv <= 95.0)
            & ((r - b) <= 18.0)
        )
        dusk_px = (dusk_cool_px | dusk_dark_px).astype(np.uint8) * 255
        dusk_px = cv2.morphologyEx(
            dusk_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(dusk_px)) >= 75:
            dusk_grouped = cv2.dilate(
                dusk_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            )
            dk_num, dk_labels, dk_stats, _ = cv2.connectedComponentsWithStats(dusk_grouped)
            for lbl in range(1, dk_num):
                x, y, bw, bh, _ = dk_stats[lbl]
                if max(bw, bh) > 200:
                    continue
                sub_raw = (dusk_px[y : y + bh, x : x + bw] > 0) & (
                    dk_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 75 or raw_px > 4500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                peak_s = float(np.percentile(s_boost[y + ys, x + xs], 90))
                peak_br = float(np.percentile(br_boost[y + ys, x + xs], 90))
                peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
                if not (
                    (peak_s >= 24.0 * s_dusk and peak_br >= 10.0 * s_dusk)
                    or (ocean_r_med >= 0.90 and peak_br >= 14.0 * s_dusk and peak_dv >= 12.0 * s_dusk)
                    or (ocean_r_med >= 0.68 and peak_dv >= 18.0 * s_dusk)
                ):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.70:
                    continue
                body_s = float(np.median(ss[y + ys, x + xs]))
                body_br = float(np.median(br[y + ys, x + xs]))
                body_v = float(np.median(vv[y + ys, x + xs]))
                ring_s_p75 = float(np.percentile(ss[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_br_p75 = float(np.percentile(br[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_v_p25 = float(np.percentile(vv[rys[oc_ring_mask], rxs[oc_ring_mask]], 25))
                ok_cool = (body_s - ring_s_p75) >= 14.0 * s_dusk and (body_br - ring_br_p75) >= 6.0 * s_dusk
                ok_plum = (
                    ocean_r_med >= 0.90
                    and (body_br - ring_br_p75) >= 10.0 * s_dusk
                    and (ring_v_p25 - body_v) >= 8.0 * s_dusk
                )
                ok_slate_dark = ocean_r_med >= 0.68 and (
                    ((ring_v_p25 - body_v) >= 15.0 * s_dusk and (body_br - ring_br_p75) >= 2.0)
                    or (ring_v_p25 - body_v) >= 20.0 * s_dusk
                )
                if not (ok_cool or ok_plum or ok_slate_dark):
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=max(peak_s, peak_br),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="dusk_chroma",
                    )
                )

    # Secondary branch D: dark blue-hour / night bright-rim fish & fish schools.
    # In deep dark night or blue-hour ocean (ocean_v_med <= 88, ocean R/B < 0.72), underwater
    # fish lose dark-shadow contrast and instead appear via a crisp pale-cyan/blue Fresnel rim
    # (+6..+42 V above local dark water). Underwater Fresnel rims stay neutral or slightly
    # cyan-shifted (`H - bg_H <= +1.0`) with sharp silhouette gradients (`Sobel grad p90 >= 26`),
    # cleanly separating real fish from purple-indigo moonlight surf foam (`H - bg_H >= +1.8`)
    # and smooth rolling wave swells (`grad p90 < 22`).
    if ocean_v_med <= cfg.night_v_max and ocean_r_med < 0.72 and int(np.count_nonzero(ocean_px)) >= 15000:
        if int(np.count_nonzero(w_f)) < int(np.count_nonzero(ocean_px)) // 2:
            w_rim = ocean_px.astype(np.float32)
            bg_v_rim, bg_b_rim, bg_h_rim = _masked_local_means((vv, b, hh), w_rim, sigma=30.0)
        else:
            bg_v_rim = bg_v
            bg_b_rim = _masked_local_mean(b, w_f, sigma=30.0)
            bg_h_rim = bg_h
        v_boost = vv - bg_v_rim
        b_boost = b - bg_b_rim
        h_shift_rim = hh - bg_h_rim
        gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
        v_grad = np.hypot(gx, gy)
        rim_r_cap = max(0.48, ocean_r_med + 0.08)
        search_rim = (dist_from_shore >= 20.0) & (dist_from_sand >= 46.0) & (hud == 0)
        search_rim[:95, :] = False
        if max_y < h:
            search_rim[max_y:, :] = False
        rim_px = (
            search_rim
            & (v_boost >= cfg.night_v_boost * s_rim)
            & (b_boost >= 6.0 * s_rim)
            & (v_boost <= 42.0)
            & (vv <= 124.0)
            & (h_shift_rim <= 1.2)
            & (h_shift_rim >= -4.5)
            & (hh >= 95.0)
            & (hh <= 112.0)
            & (ss >= 95.0)
            & (ss <= 215.0)
            & ((b - g) >= 8.0)
            & (r_ratio <= rim_r_cap)
        ).astype(np.uint8) * 255
        rim_px = cv2.morphologyEx(
            rim_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(rim_px)) >= 45:
            rim_grouped = cv2.dilate(
                rim_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
            rm_num, rm_labels, rm_stats, _ = cv2.connectedComponentsWithStats(rim_grouped)
            for lbl in range(1, rm_num):
                x, y, bw, bh, _ = rm_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (rim_px[y : y + bh, x : x + bw] > 0) & (
                    rm_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 45 or raw_px > 3800:
                    continue
                ys, xs = np.nonzero(sub_raw)
                span_x = float(xs.max() - xs.min() + 1)
                span_y = float(ys.max() - ys.min() + 1)
                aspect = max(span_x, span_y) / max(min(span_x, span_y), 1.0)
                if aspect > 4.0:
                    continue
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                if cx < 40.0 or cx > w - 40.0:
                    continue
                peak_dv = float(np.percentile(v_boost[y + ys, x + xs], 90))
                peak_db = float(np.percentile(b_boost[y + ys, x + xs], 90))
                if peak_dv < 10.0 * s_rim or peak_db < 10.0 * s_rim:
                    continue
                # Keep gradient floor strictly above smooth wave swells (< 22) even when loosened;
                # sparse thin wave-ripple streaks (< 6% fill inside the dilated box) also lack the
                # crisp Fresnel silhouette edge (>= 56) of a thin-rim underwater fish.
                grad_p90 = float(np.percentile(v_grad[y + ys, x + xs], 90))
                if grad_p90 < 26.0 * max(0.86, s_rim):
                    continue
                if (raw_px / max(float(bw * bh), 1.0)) < 0.06 and grad_p90 < 56.0:
                    continue
                # Underwater fish Fresnel rims shift cyan/neutral (H - bg_H <= +0.05), whereas
                # moonlight-lit surface wave lace & swells reflect indigo sky (H - bg_H >= +0.07).
                if float(np.median(h_shift_rim[y + ys, x + xs])) > 0.05:
                    continue
                if float(np.median(ss[y + ys, x + xs])) < 105.0:
                    continue
                # Reject smooth diffuse swells and tiny bobber/ripple specks on brighter moonlit
                # night water (ocean_v_med >= 70) that lack the area, deep-indigo hue, and crisp
                # high-pass rim contrast of an underwater fish silhouette.
                if ocean_v_med >= 70.0:
                    if ocean_v_med > 72.0 and raw_px < 110:
                        continue
                    sub_vg_box = v_grad[y : y + bh, x : x + bw]
                    if float(np.percentile(sub_vg_box, 95)) < 35.0 * s_rim:
                        continue
                    py0_b, py1_b = max(0, y - 8), min(h, y + bh + 8)
                    px0_b, px1_b = max(0, x - 8), min(w, x + bw + 8)
                    v_blur = cv2.GaussianBlur(vv[py0_b:py1_b, px0_b:px1_b], (0, 0), 3.0)
                    v_hp = vv[y : y + bh, x : x + bw] - v_blur[y - py0_b : y - py0_b + bh, x - px0_b : x - px0_b + bw]
                    if float(np.percentile(v_hp, 98)) < 7.0 * s_rim:
                        continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.80:
                    continue
                ring_v = vv[rys[oc_ring_mask], rxs[oc_ring_mask]]
                ring_v_p75 = float(np.percentile(ring_v, 75))
                body_v_p90 = float(np.percentile(vv[y + ys, x + xs], 90))
                body_v_p50 = float(np.percentile(vv[y + ys, x + xs], 50))
                if ring_v_p75 > ocean_v_med + 16.0:
                    continue
                if (body_v_p90 - ring_v_p75) < 8.5 * s_rim or (body_v_p50 - float(np.median(ring_v))) < 4.5 * s_rim:
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_dv,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="night_rim",
                    )
                )

    # Prefer closer, well-positioned targets within castable range.
    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates


def coastal_scene_motion(
    prev: np.ndarray | None,
    curr: np.ndarray,
    *,
    ocean_side: str | None = None,
    ocean_mask: np.ndarray | None = None,
) -> float:
    """Measure static-shore scrolling speed in top-down view (immune to surf caustics).

    Restricts sampling to the inland/shore half opposite `ocean_side` and filters to dry/solid
    scenery (`S <= 95`: sand, wooden piers, boulders, grass, coral tips) so shimmering shallow
    water and breaking surf waves beside a pier corner never mask a genuine movement stall.
    Falls back to Hann-windowed phase correlation on pure underwater shoals.
    """
    if prev is None or prev.shape != curr.shape:
        return 99.0

    if ocean_side == "left":
        p_roi = prev[130:580, 700:1180]
        c_roi = curr[130:580, 700:1180]
    elif ocean_side == "right":
        p_roi = prev[130:580, 100:580]
        c_roi = curr[130:580, 100:580]
    else:
        p_roi = prev[130:580, 180:1100]
        c_roi = curr[130:580, 180:1100]

    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    # Widened V range covers dark midnight boulders/piers through bright sunlit dry sand
    # while still rejecting all blue/green water and breaking surf foam.
    solid = (hsv[:, :, 1] <= 105) & (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 238)
    if ocean_side is None:
        solid[200:380, 380:540] = False

    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(solid)) >= 3000:
        return float(np.mean(diff[solid]))

    # Pure underwater coral flat fallback: coherent translation via phase correlation.
    pg = cv2.cvtColor(p_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(c_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hann = cv2.createHanningWindow((pg.shape[1], pg.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(pg, cg, hann)
    shift_mag = float(math.hypot(sx, sy))
    if resp >= 0.22 and shift_mag <= 2.5:
        return 0.0
    ocean = segment_open_ocean(curr) if ocean_mask is None else ocean_mask
    if ocean_side == "left":
        o_roi = ocean[130:580, 700:1180]
    elif ocean_side == "right":
        o_roi = ocean[130:580, 100:580]
    else:
        o_roi = ocean[130:580, 180:1100]
    non_ocean = o_roi == 0
    if int(np.count_nonzero(non_ocean)) >= 3000:
        return float(np.mean(diff[non_ocean]))
    return float(np.mean(diff))


def extract_shore_features(
    frame: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
) -> ShoreFeatures:
    """Extract spatially bucketed ORB landmarks from static shore scenery.

    Masks HUD, dilated ocean + nearshore surf foam, and player/shadow, then caps
    keypoints to at most 3 strongest responses per 32x32 cell (640x360) so a single
    high-contrast floating quest beacon / NPC badge cannot dominate RANSAC odometry
    on smooth beaches.
    """
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ocean = segment_open_ocean(frame) if ocean_mask is None else ocean_mask
    ocean_s = cv2.resize(ocean, (640, 360), interpolation=cv2.INTER_NEAREST)
    if np.any(ocean_s > 0):
        ocean_s = cv2.dilate(
            ocean_s,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
    hud_s = cv2.resize(
        build_hud_mask(frame.shape[0], frame.shape[1]),
        (640, 360),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = np.full((360, 640), 255, dtype=np.uint8)
    mask[ocean_s > 0] = 0
    mask[hud_s > 0] = 0
    # Generous exclusion margins for top/bottom HUD, left quest memo, right Tab icon, and player+shadow.
    mask[:65, :] = 0
    mask[300:, :] = 0
    mask[:165, :185] = 0
    mask[235:, 555:] = 0
    cv2.circle(mask, (320, 205), 75, 0, -1)
    kps, desc = _SHORE_ORB.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return ShoreFeatures(keypoints=(), descriptors=None)
    buckets: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for idx, kp in enumerate(kps):
        cell = (int(kp.pt[0] // 32), int(kp.pt[1] // 32))
        buckets.setdefault(cell, []).append((float(kp.response), idx))
    keep: list[int] = []
    for items in buckets.values():
        items.sort(key=lambda item: item[0], reverse=True)
        keep.extend(idx for _, idx in items[:3])
    keep.sort()
    kps_kept = tuple(kps[i] for i in keep)
    desc_kept = np.ascontiguousarray(desc[keep]) if keep else None
    return ShoreFeatures(keypoints=kps_kept, descriptors=desc_kept)


def match_shore_progress(
    old: ShoreFeatures,
    curr: ShoreFeatures,
) -> tuple[bool, int, float, float, float]:
    """Estimate rigid 2D shore displacement at player feet between an older keyframe and `curr`.

    Uses ORB + RANSAC 4-DOF similarity (`estimateAffinePartial2D`), making it invariant to
    camera yaw rotation and wide lateral sliding (`+-450 px`) along diagonal boulders/cliffs
    while accurately measuring true forward walking progress (`dy_1280 > 0`) on textured shores.
    Requires spatially distributed inliers (`>= 4` distinct 48x48 cells and `>= 120 px` span
    in 640x360) so single floating HUD/quest markers cannot spoof stationary ground.

    Returns `(matched, inliers, dy_1280, dx_1280, angle_deg)`.
    """
    if (
        old.descriptors is None
        or curr.descriptors is None
        or len(old.keypoints) < 12
        or len(curr.keypoints) < 12
    ):
        return (False, 0, 0.0, 0.0, 0.0)
    raw_matches = _SHORE_BF.knnMatch(old.descriptors, curr.descriptors, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 10:
        return (False, 0, 0.0, 0.0, 0.0)
    pts1 = np.float32([old.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([curr.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=500,
    )
    if M is None or inliers is None:
        return (False, 0, 0.0, 0.0, 0.0)
    in_mask = inliers.ravel() > 0
    n_in = int(np.sum(in_mask))
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if n_in < 14 or not (0.85 <= scale <= 1.18):
        return (False, n_in, 0.0, 0.0, angle_deg)
    in_pts = pts1[in_mask].reshape(-1, 2)
    n_cells = len({(int(x // 48), int(y // 48)) for x, y in in_pts})
    span_px = math.hypot(
        float(in_pts[:, 0].max() - in_pts[:, 0].min()),
        float(in_pts[:, 1].max() - in_pts[:, 1].min()),
    )
    if n_cells < 4 or span_px < 120.0:
        return (False, n_in, 0.0, 0.0, angle_deg)
    # Measure ground displacement directly under the player's feet (640, 420) -> (320, 210) in 640x360.
    px2 = float(M[0, 0] * 320.0 + M[0, 1] * 210.0 + M[0, 2])
    py2 = float(M[1, 0] * 320.0 + M[1, 1] * 210.0 + M[1, 2])
    dx_1280 = (px2 - 320.0) * 2.0
    dy_1280 = (py2 - 210.0) * 2.0
    return (True, n_in, dy_1280, dx_1280, angle_deg)


def sky_visible_ratio(frame: np.ndarray) -> float:
    """Return sky pixel fraction in the top band (should be ~0 in full top-down view)."""
    hsv = cv2.cvtColor(frame[60:220, 140:1140], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    # Exclude deep ocean (S >= 210) so looking at distant ocean isn't mistaken for sky.
    sky = sky & (hsv[:, :, 1] < 210)
    return float(np.mean(sky))


class CoastalVision:
    """Stateful template-backed detector for coastal cast reticles and coastline cues."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing"):
        self._image_root = image_root
        self._bobber_templates: list[tuple[str, float, np.ndarray]] = []
        self._bobber_templates_half: list[tuple[str, float, np.ndarray]] = []
        self._last_bobber_scale: float | None = None
        self._load_templates()

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self, vertical_scale: float = 1.0) -> None:
        self._template_vertical_scale = vertical_scale
        self._last_bobber_scale = None
        self._bobber_templates.clear()
        self._bobber_templates_half.clear()
        for name, filename in (
            ("miss", "cast_bobber_miss.png"),
            ("hit", "cast_bobber_hit.png"),
        ):
            base = self._load_gray(filename)
            if base is None:
                continue
            th, tw = base.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, int(round(tw * scale)))
                sh = max(8, int(round(th * scale * vertical_scale)))
                if (sw, sh) == (tw, th):
                    scaled = base
                else:
                    interp = cv2.INTER_AREA if sw <= tw and sh <= th else cv2.INTER_CUBIC
                    scaled = cv2.resize(base, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bobber_templates.append((name, scale, scaled_c))
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bobber_templates_half.append((name, scale, np.ascontiguousarray(half)))

    @property
    def reticle_ready(self) -> bool:
        return bool(self._bobber_templates)

    def _match_bobber_in_crop(
        self,
        hp_crop: np.ndarray,
        ox: int,
        oy: int,
        best: tuple[float, float, int, int] | None = None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[float, float, int, int] | None:
        ch, cw = hp_crop.shape[:2]
        templates = self._bobber_templates
        if fast_scale is not None:
            # Try templates near the last matched scale first and early-exit on a crisp match.
            near = [t for t in templates if abs(t[1] - fast_scale) <= 0.14]
            rest = [t for t in templates if abs(t[1] - fast_scale) > 0.14]
            for _, scale, tpl in near:
                th, tw = tpl.shape[:2]
                if ch < th or cw < tw:
                    continue
                res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                score = float(mv)
                if best is None or score > best[0]:
                    best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
            if best is not None and best[0] >= max(_BOBBER_MATCH_THRESHOLD + 0.12, 0.72):
                return best
            templates = rest
        for _, scale, tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            score = float(mv)
            if best is None or score > best[0]:
                best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
        return best

    def _classify_bobber_ring(
        self,
        hsv_roi: np.ndarray,
        ox: int,
        oy: int,
        score: float,
        scale: float,
        cx: int,
        cy: int,
    ) -> CastReticle | None:
        rh, rw = hsv_roi.shape[:2]
        lx = cx - ox
        ly = cy - oy
        vertical_scale = self._template_vertical_scale
        y_offset = int(round(8.0 * scale * vertical_scale))
        ry_center_l = ly + y_offset
        v = hsv_roi[:, :, 2].astype(np.float32)
        s = hsv_roi[:, :, 1].astype(np.float32)
        ring_map = np.clip(v - 0.35 * s, 0.0, 255.0)
        val_floor = max(118.0, min(145.0, float(np.median(ring_map)) + 52.0))
        best_ring: dict[str, float | int] | None = None
        rx_lo = max(36, int(round(48.0 * scale)))
        rx_hi = min(92, int(round(72.0 * scale)))
        dr_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
        cos_row = _ELLIPSE_COS[None, :]
        sin_row = _ELLIPSE_SIN[None, :]
        for rx in range(rx_lo, rx_hi, 2):
            x2 = np.clip(np.round(lx + (rx + dr_vec) * cos_row).astype(np.intp), 0, rw - 1)
            xi = np.clip(np.round(lx + rx * 0.72 * _ELLIPSE_COS).astype(np.intp), 0, rw - 1)
            for base_aspect in (0.48, 0.56, 0.64, 0.72, 0.80):
                aspect = base_aspect * vertical_scale
                ry = rx * aspect
                y2 = np.clip(
                    np.round(ry_center_l + (ry + dr_vec * aspect) * sin_row).astype(np.intp),
                    0,
                    rh - 1,
                )
                vals = ring_map[y2, x2].max(axis=0)
                yi = np.clip(np.round(ry_center_l + ry * 0.72 * _ELLIPSE_SIN).astype(np.intp), 0, rh - 1)
                contrast = vals - ring_map[yi, xi]
                mean_c = float(np.mean(contrast))
                if best_ring is None or mean_c > best_ring["mean_c"]:
                    # Keep vals >= val_floor (145 in bright day water, adapting smoothly down to 118
                    # in dark night/shaded river pools so dim rings are not blind-dropped to None).
                    on = (contrast >= 32.0) & (vals >= val_floor)
                    cov72 = float(np.mean(on))
                    tr = int(np.sum(on != np.roll(on, 1)))
                    best_ring = {
                        "mean_c": mean_c,
                        "cov72": cov72,
                        "tr": tr,
                        "p50": float(np.percentile(contrast, 50)),
                    }
        if best_ring is not None and best_ring["cov72"] >= 0.30 and (
            best_ring["mean_c"] >= 22.0 or (best_ring["cov72"] >= 0.42 and best_ring["mean_c"] >= 16.0)
        ):
            p_v = v[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            p_s = s[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            ib = int(np.sum((p_v >= 200.0) & (p_s <= 130.0)))
            tr = int(best_ring["tr"])
            cov = float(best_ring["cov72"])
            p50 = float(best_ring["p50"])
            is_hit = (
                (cov >= 0.58 and tr <= 10)
                or (cov >= 0.50 and tr <= 6)
                or (tr <= 10 and ib >= 170 * vertical_scale and p50 >= 65.0)
            )
            self._last_bobber_scale = scale
            return CastReticle(
                state="hit" if is_hit else "miss",
                cx=cx,
                cy=cy + y_offset,
                score=score,
                coverage=cov,
                transitions=tr,
                inner_bright=ib,
            )
        return None

    def _refine_white_reticle(
        self,
        bgr: np.ndarray,
        hit_ret: CastReticle | None,
        score: float,
        scale: float,
        cx: int,
        cy: int,
        vertical_scale: float,
    ) -> CastReticle | None:
        """Refine white bobber ring classification with ultra-light 4-class AI crop classifier."""
        ret_ai = get_reticle_classifier()
        if ret_ai is None:
            return hit_ret
        y_offset = int(round(8.0 * scale * vertical_scale))
        rcx = hit_ret.cx if hit_ret is not None else cx
        rcy = hit_ret.cy if hit_ret is not None else (cy + y_offset)
        if hit_ret is None and score < 0.72:
            return None
        cls = ret_ai.classify(bgr, rcx, rcy, vertical_scale=vertical_scale)
        if cls is None:
            return hit_ret
        if cls.label == "none" and cls.confidence >= 0.80:
            return None
        if hit_ret is not None:
            clearly_dashed = hit_ret.coverage < 0.55 and hit_ret.transitions >= 14
            if cls.label == "solid" and cls.confidence >= 0.72 and not clearly_dashed:
                return CastReticle(
                    state="hit",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=hit_ret.score,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            strong_opencv_hit = (
                hit_ret.state == "hit"
                and (
                    (
                        hit_ret.coverage >= 0.68
                        and hit_ret.transitions <= 8
                        and hit_ret.inner_bright >= int(110 * vertical_scale)
                    )
                    or (hit_ret.coverage >= 0.80 and hit_ret.transitions <= 6)
                )
            )
            miss_veto_conf = 0.90 if strong_opencv_hit else 0.72
            if cls.label == "miss" and cls.confidence >= miss_veto_conf:
                return CastReticle(
                    state="miss",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=hit_ret.score,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            if cls.label == "red" and cls.confidence >= 0.78:
                return CastReticle(
                    state="red",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=cls.confidence,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            return hit_ret
        # Recover strong bobber match over extreme bright/dark river water when ring contrast dipped.
        if cls.label == "solid" and cls.confidence >= 0.76:
            self._last_bobber_scale = scale
            return CastReticle(state="hit", cx=rcx, cy=rcy, score=score, coverage=cls.confidence, transitions=0, inner_bright=0)
        if cls.label == "miss" and cls.confidence >= 0.85:
            self._last_bobber_scale = scale
            return CastReticle(state="miss", cx=rcx, cy=rcy, score=score, coverage=cls.confidence, transitions=30, inner_bright=0)
        return None

    def detect_cast_reticle(
        self,
        bgr: np.ndarray,
        *,
        hint_xy: tuple[int, int] | None = None,
        vertical_scale: float = 1.0,
        local_only: bool = False,
        river_cancel: bool = False,
    ) -> CastReticle | None:
        """Locate and classify the fishing cast reticle."""
        if vertical_scale != self._template_vertical_scale:
            self._load_templates(vertical_scale)
        h, w = bgr.shape[:2]
        hud = _cast_hud_mask(h, w)
        pending_miss = None

        # Fast path A: when previous reticle position is known, only run HSV + highpass +
        # scale-prioritized template match inside a local 360x280 crop (~5 ms vs ~225 ms!).
        if self._bobber_templates and hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0 = max(0, hx - 180)
            y0 = max(0, hy - 140)
            x1 = min(w, hx + 180)
            y1 = min(h, hy + 140)
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                sub_bgr = bgr[y0:y1, x0:x1]
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                sub_hp = whiteness_highpass(sub_bgr, hsv=sub_hsv)
                sub_hp[hud[y0:y1, x0:x1] > 0] = 0
                local_best = self._match_bobber_in_crop(
                    sub_hp, x0, y0, fast_scale=self._last_bobber_scale
                )
                if local_best is not None and local_best[0] >= _BOBBER_MATCH_THRESHOLD:
                    score, scale, cx, cy = local_best
                    # Expand ring check ROI slightly if matched near local crop edge.
                    if (cx - x0) >= 95 and (x1 - cx) >= 95 and (cy - y0) >= 95 and (y1 - cy) >= 95:
                        hit_ret = self._classify_bobber_ring(sub_hsv, x0, y0, score, scale, cx, cy)
                    else:
                        rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                        rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                        ring_hsv = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                        hit_ret = self._classify_bobber_ring(ring_hsv, rx0, ry0, score, scale, cx, cy)
                    hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy, vertical_scale)
                    if hit_ret is not None:
                        if not river_cancel or hit_ret.state != "miss":
                            return hit_ret
                        pending_miss = hit_ret

        if local_only:
            return None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Full-frame 0.5x coarse-to-fine bobber match + elliptical ring continuity check.
        if self._bobber_templates and pending_miss is None:
            hp = whiteness_highpass(bgr, hsv=hsv)
            hp[hud > 0] = 0
            best: tuple[float, float, int, int] | None = None
            if self._bobber_templates_half and h >= 120 and w >= 120:
                hp_half = cv2.resize(hp, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                hh_img, hw_img = hp_half.shape[:2]
                peaks: list[tuple[float, int, int]] = []
                coarse_floor = _BOBBER_MATCH_THRESHOLD - 0.16
                # Extract up to 3 spatially separated local maxima per coarse template so a bright
                # waterfall or flower glare peak never hides the real reticle across all scales.
                for idx_t, (_, _, tpl_h) in enumerate(self._bobber_templates_half):
                    if len(self._bobber_templates_half) >= 12 and (idx_t % 2 == 1):
                        continue
                    th, tw = tpl_h.shape[:2]
                    if hh_img < th or hw_img < tw:
                        continue
                    res_h = cv2.matchTemplate(hp_half, tpl_h, cv2.TM_CCOEFF_NORMED)
                    rh_m, rw_m = res_h.shape[:2]
                    for _k in range(3):
                        _, mv, _, ml = cv2.minMaxLoc(res_h)
                        if float(mv) < coarse_floor:
                            break
                        mx, my = int(ml[0]), int(ml[1])
                        peaks.append((float(mv), (mx + tw // 2) * 2, (my + th // 2) * 2))
                        res_h[
                            max(0, my - 10) : min(rh_m, my + 11),
                            max(0, mx - 10) : min(rw_m, mx + 11),
                        ] = -1.0
                peaks.sort(key=lambda item: item[0], reverse=True)
                chosen: list[tuple[int, int]] = []
                for _, px, py in peaks:
                    if all(abs(px - ox) > 28 or abs(py - oy) > 28 for ox, oy in chosen):
                        chosen.append((px, py))
                        if len(chosen) >= 5:
                            break
                cand_matches: list[tuple[float, float, int, int]] = []
                for px, py in chosen:
                    x0 = max(0, px - 52)
                    y0 = max(0, py - 52)
                    x1 = min(w, px + 52)
                    y1 = min(h, py + 52)
                    c_best = self._match_bobber_in_crop(hp[y0:y1, x0:x1], x0, y0, None)
                    if c_best is not None and c_best[0] >= _BOBBER_MATCH_THRESHOLD:
                        cand_matches.append(c_best)
                cand_matches.sort(key=lambda item: item[0], reverse=True)
                for score, scale, cx, cy in cand_matches:
                    rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                    rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                    hit_ret = self._classify_bobber_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                    hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy, vertical_scale)
                    if hit_ret is not None:
                        if not river_cancel or hit_ret.state != "miss":
                            return hit_ret
                        pending_miss = hit_ret
                        break
            else:
                best = self._match_bobber_in_crop(hp, 0, 0)
                if best is not None and best[0] >= _BOBBER_MATCH_THRESHOLD:
                    score, scale, cx, cy = best
                    rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                    rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                    hit_ret = self._classify_bobber_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                    hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy, vertical_scale)
                    if hit_ret is not None:
                        if not river_cancel or hit_ret.state != "miss":
                            return hit_ret
                        pending_miss = hit_ret

        # 2. Hollow red invalid cast indicator on dry land (rejects solid red lanterns/props).
        ret_ai = get_reticle_classifier()
        min_red_px = (90 if ret_ai is not None else 120) * vertical_scale
        min_red_fill = 0.032 if ret_ai is not None else 0.042
        max_red_aspect = 1.68 if ret_ai is not None else 1.55

        def _scan_red_mask(red_mask: np.ndarray, *, require_ai: bool = False) -> tuple[CastReticle | None, bool]:
            if int(cv2.countNonZero(red_mask)) < min_red_px:
                return (None, False)
            dil_r = cv2.dilate(red_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            num_r, _, stats_r, _ = cv2.connectedComponentsWithStats(dil_r)
            had_oversized = False
            for lbl in range(1, num_r):
                x, y, bw, bh, _ = stats_r[lbl]
                if bw > 130 or bh / vertical_scale > 115:
                    had_oversized = True
                    continue
                if not (42 <= bw <= 130 and 32 <= bh / vertical_scale <= 115):
                    continue
                aspect = bw * vertical_scale / max(1, bh)
                if not (0.85 <= aspect <= max_red_aspect):
                    continue
                sub = red_mask[y : y + bh, x : x + bw]
                px = int(cv2.countNonZero(sub))
                if px > 2200 * vertical_scale:
                    had_oversized = True
                    continue
                fill_ratio = px / float(bw * bh)
                if not (min_red_px <= px <= 2200 * vertical_scale and min_red_fill <= fill_ratio <= 0.34):
                    continue
                rcx = x + bw / 2.0
                rcy = y + bh / 2.0
                if pending_miss is not None and hint_xy is not None and (
                    abs(rcx - hint_xy[0]) > 180 or abs(rcy - hint_xy[1]) > 140
                ):
                    continue
                rx_e = bw * 0.40
                ry_e = bh * 0.40
                ring_hits = 0
                mid_hits = 0
                for c_th, s_th in zip(_RED_COS, _RED_SIN):
                    px1 = int(round(rcx + rx_e * float(c_th)))
                    py1 = int(round(rcy + ry_e * float(s_th)))
                    if (
                        0 <= px1 < w
                        and 0 <= py1 < h
                        and np.any(red_mask[max(0, py1 - 2) : py1 + 3, max(0, px1 - 2) : px1 + 3] > 0)
                    ):
                        ring_hits += 1
                    px2 = int(round(rcx + rx_e * 0.52 * float(c_th)))
                    py2 = int(round(rcy + ry_e * 0.52 * float(s_th)))
                    if 0 <= px2 < w and 0 <= py2 < h and red_mask[py2, px2] > 0:
                        mid_hits += 1
                cx_i = int(round(rcx))
                cy_i = int(round(rcy))
                cy_pad = max(6, int(round(10 * vertical_scale)))
                center_px = int(
                    cv2.countNonZero(
                        red_mask[
                            max(0, cy_i - cy_pad) : min(h, cy_i + cy_pad + 1),
                            max(0, cx_i - 12) : min(w, cx_i + 13),
                        ]
                    )
                )
                if ret_ai is not None:
                    if ring_hits >= 11 and mid_hits <= 9 and center_px >= 6 * vertical_scale:
                        cls = ret_ai.classify(bgr, cx_i, cy_i, vertical_scale=vertical_scale)
                        if cls is not None:
                            ai_red = cls.label == "red" and cls.confidence >= 0.65
                            strict_grass_ring = (
                                ring_hits >= 16
                                and mid_hits <= 4
                                and center_px >= 12 * vertical_scale
                                and not (cls.label == "none" and cls.confidence >= 0.85)
                            )
                            if ai_red or strict_grass_ring:
                                return (
                                    CastReticle(
                                        state="red",
                                        cx=cx_i,
                                        cy=cy_i,
                                        score=cls.confidence if ai_red else fill_ratio,
                                        coverage=ring_hits / 36.0,
                                        transitions=mid_hits,
                                        inner_bright=px,
                                    ),
                                    had_oversized,
                                )
                            continue
                if (not require_ai) and ring_hits >= 16 and mid_hits <= 6 and center_px >= 12 * vertical_scale:
                    return (
                        CastReticle(
                            state="red",
                            cx=cx_i,
                            cy=cy_i,
                            score=fill_ratio,
                            coverage=ring_hits / 36.0,
                            transitions=mid_hits,
                            inner_bright=px,
                        ),
                        had_oversized,
                    )
            return (None, had_oversized)

        red = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 150)
        ).astype(np.uint8) * 255
        red[hud > 0] = 0
        red_hit, _ = _scan_red_mask(red, require_ai=False)
        if red_hit is not None:
            return red_hit

        # Green river grass / shadow / sunset warm-sand fallback: isolate locally prominent thin
        # red strokes via morphological top-hat and verify via AI or strict hollow-ring geometry.
        if ret_ai is not None or river_cancel:
            b_ch = bgr[:, :, 0].astype(np.int16)
            g_ch = bgr[:, :, 1].astype(np.int16)
            r_ch = bgr[:, :, 2].astype(np.int16)
            red_prom = np.clip(r_ch - np.maximum(g_ch, b_ch), 0, 255).astype(np.uint8)
            red_th = cv2.morphologyEx(
                red_prom,
                cv2.MORPH_TOPHAT,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            red_local = (
                (red_th >= (14 if river_cancel else 17))
                & ((r_ch - g_ch) >= 12)
                & ((hsv[:, :, 0] <= (20 if river_cancel else 16)) | (hsv[:, :, 0] >= 166))
                & (hsv[:, :, 1] >= (65 if river_cancel else 80))
                & (hsv[:, :, 2] >= (90 if river_cancel else 105))
            ).astype(np.uint8) * 255
            red_local[hud > 0] = 0
            red_hit_local, _ = _scan_red_mask(red_local, require_ai=ret_ai is not None)
            if red_hit_local is not None:
                return red_hit_local
            if river_cancel and hint_xy is not None:
                # Bright yellow grass mixes green into the stroke. Recover thin
                # warm edges near the predicted ring, keeping the hollow-ring test.
                hx, hy = hint_xy
                roi = np.s_[max(0, hy - 135):min(h, hy + 135), max(0, hx - 165):min(w, hx + 165)]
                if not r_ch[roi].size:
                    return pending_miss
                # Orange ground can already have a high red channel. Look for
                # a narrow rise in red relative to green within the predicted ROI.
                rg = r_ch[roi] - g_ch[roi]
                local_red = rg - cv2.blur(rg, (13, 13))
                sunset = (
                    (local_red >= 16) & (rg >= 14) & (r_ch[roi] >= 106)
                    & (hsv[roi][:, :, 0] <= 19) & (hsv[roi][:, :, 1] >= 75)
                    & (r_ch[roi] - b_ch[roi] >= 28) & (hud[roi] == 0)
                )
                warm = (
                    (red_th[roi] >= 9) & (r_ch[roi] - b_ch[roi] >= 32)
                    & (hsv[roi][:, :, 0] <= 27) & (r_ch[roi] >= 135) & (hud[roi] == 0)
                ) | sunset
                # Dim red over green grass can fall below V=90. Only add local
                # strokes near the predicted ring; keep the hollow-ring/AI checks.
                hue, sat, val = cv2.split(hsv[roi])
                dim = (
                    (val >= 52) & (val < 110) & (sat >= 52) & ((hue <= 16) | (hue >= 168))
                    & (local_red >= 14) & (rg >= 9) & (red_th[roi] >= 8)
                    & (r_ch[roi] - b_ch[roi] >= 10) & (hud[roi] == 0)
                )
                if np.any(warm | dim):
                    red_local[roi][warm | dim] = 255
                    red_hit_local, _ = _scan_red_mask(red_local, require_ai=ret_ai is not None)
                    if red_hit_local is not None:
                        return red_hit_local
        return pending_miss


def _river_solid_arc(frame: np.ndarray, ret: CastReticle, vertical_scale: float) -> bool:
    """Recheck a fragmented bright-water ring against its local background."""
    if not (ret.coverage >= 0.64 and 10 < ret.transitions <= 18 and ret.inner_bright >= 16):
        return False
    x, y = ret.cx, ret.cy
    pad = max(84, int(84 * vertical_scale))
    if min(x, y, frame.shape[1] - x, frame.shape[0] - y) < pad:
        return False
    patch = frame[y-pad:y+pad, x-pad:x+pad]
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    warm_water = np.mean((h >= 48) & (h <= 87) & (v >= 105)) < 0.50
    if warm_water:
        olive = (h >= 37) & (h <= 66) & (s >= 65) & (s <= 172) & (v >= 54) & (v <= 148)
        if np.mean(olive) < 0.55:
            return False
    # Caustics can brighten the inner reference used by the regular ring test.
    # Look for a thin, locally desaturated stroke on one continuous ellipse.
    white = v.astype(np.float32) - 0.45 * s
    stroke = (white >= (108 if warm_water else 125)) & (white - cv2.blur(white, (11, 11)) >= 22)
    band = cv2.dilate(stroke.astype(np.uint8), np.ones((5, 5), np.uint8))
    rx = np.arange(48, 77, 2)[:, None, None]
    ry = rx * np.arange(0.48, 0.83, 0.04)[None, :, None] * vertical_scale
    xs = np.rint(pad + rx * _ELLIPSE_COS).astype(np.intp)
    ys = np.rint(pad + ry * _ELLIPSE_SIN).astype(np.intp)
    arc = band[ys, xs]
    gaps = np.count_nonzero(arc != np.roll(arc, 1, axis=-1), axis=-1)
    return bool(np.any((arc.mean(axis=-1) >= (0.90 if warm_water else 0.86)) & (gaps <= 10)))


def detect_runtime_reticle(
    coastal: CoastalVision, runtime, frame: np.ndarray, *, hint_xy: tuple[int, int] | None = None,
) -> CastReticle | None:
    scale = getattr(runtime, "capture_vertical_scale", 1.0)
    if scale != 1.0:
        return coastal.detect_cast_reticle(frame, hint_xy=hint_xy, vertical_scale=scale)
    if hint_xy is not None:
        try:
            return coastal.detect_cast_reticle(frame, hint_xy=hint_xy)
        except TypeError:
            pass
    return coastal.detect_cast_reticle(frame)


def _fish_tracking_radius(dt: float) -> float:
    return max(75.0, min(145.0, 55.0 + 180.0 * max(0.0, dt)))


def _river_zoom_shift(patrol: FishShadow, outward: int) -> float:
    return min(155.0, max(0.0, (patrol.cx - 640) * outward * 0.40))


def _match_river_zoom_fish(
    fishes: list[FishShadow], patrol: FishShadow, ret: CastReticle, side: str,
) -> FishShadow | None:
    """Associate against the patrol frame after the lateral camera pan."""
    outward = 1 if side == "right" else -1
    expected = _river_zoom_shift(patrol, outward)
    best, best_cost = None, math.inf
    for fish in fishes:
        shift = (patrol.cx - fish.cx) * outward
        dy = abs(fish.cy - patrol.cy)
        if fish.is_gold != patrol.is_gold or not (-90 <= shift <= 270 and dy <= 135):
            continue
        if not 155 <= fish.cy <= 535 or (fish.cy < 190 and dy > 60):
            continue
        if (fish.cx - 640) * outward > 385:
            continue
        if shift > 155 and fish.source == "river_cv" and (fish.peak_contrast < 22 or fish.area_px < 100):
            continue
        # Prefer a compatible body near the projected centre. Size can change
        # with zoom, and a CV silhouette is smaller than an AI bounding box.
        cost = math.hypot(shift - expected, dy * 1.35)
        cost += 0.20 * math.hypot(fish.cx - ret.cx, fish.cy - ret.cy)
        if fish.source == patrol.source:
            cost += 18 * abs(math.log(max(1, fish.area_px) / max(1, patrol.area_px)))
        elif fish.source == "river_cv":
            cost += 22
        if cost < best_cost:
            best, best_cost = fish, cost
    return best


def _match_radial_inward_fish(
    fishes: list[FishShadow],
    target_xy: tuple[float, float],
    *,
    target_is_gold: bool,
    target_area: int,
    max_perp: float = BASELINE.aim.radial_perp_px,
    area_ratio: float = BASELINE.aim.radial_area_ratio,
) -> FishShadow | None:
    """Reacquire a coastal fish that shrank radially toward the player during LMB zoom-out."""
    if not fishes:
        return None
    cx0, cy0 = PLAYER_SCREEN_CENTER
    vx = target_xy[0] - cx0
    vy = target_xy[1] - cy0
    r_old = math.hypot(vx, vy)
    if r_old < 85.0:
        return None
    ux = vx / r_old
    uy = vy / r_old
    max_dist = min(340.0, max(240.0, 0.55 * r_old))
    area_floor = max(200, int(target_area * area_ratio)) if target_area > 0 else 200
    area_ceil = max(1200, int(target_area * 1.9)) if target_area > 0 else 999999
    perp_limit = max(58.0, min(max_perp, 0.26 * r_old))
    scored: list[tuple[float, FishShadow]] = []
    for f in fishes:
        if target_is_gold and not f.is_gold:
            continue
        if f.area_px < area_floor or f.area_px > area_ceil:
            continue
        d_old = math.hypot(f.cx - target_xy[0], f.cy - target_xy[1])
        if d_old > max_dist:
            continue
        fx = f.cx - cx0
        fy = f.cy - cy0
        proj = fx * ux + fy * uy
        perp = abs(fx * (-uy) + fy * ux)
        if proj < 0.38 * r_old or proj > 1.03 * r_old:
            continue
        if perp > perp_limit:
            continue
        score = perp + 0.30 * abs(proj - 0.68 * r_old) + 0.15 * d_old
        scored.append((score, f))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    if len(scored) == 1:
        return scored[0][1]
    if scored[1][0] - scored[0][0] >= 32.0:
        return scored[0][1]
    return None


def _coastal_zoom_point(anchor: FishShadow) -> tuple[float, float]:
    """Estimate a settled ring location from the first live 720p sea detection.

    A coarse steering hint only. The observed 720p hit points shrink more
    horizontally, with the vertical centre slightly above the player's feet.
    Never replace the measured fish coordinates or authorize release from it.
    """
    cx, cy = PLAYER_SCREEN_CENTER
    return cx + 0.56 * (anchor.cx - cx), cy + 0.60 * (anchor.cy - cy) - 28.0



def aim_and_cast_reticle(
    runtime,
    adapter,
    coastal: CoastalVision,
    fishing_vision,
    *,
    mode: str = "stationary",
    initial_target: FishShadow | None = None,
    ocean_side: str | None = None,
    fallback_hold_s: float = 0.35,
    timeout_s: float = 4.5,
    min_center_nudge_px: float = 16.0,
    target_quality: str = "all",
    fish_detector=None,
    cancel_direction: str | None = None,
    tracker: CoastalAdaptiveTracker | None = None,
    abort_check=None,
    river_trace: list[dict] | None = None,
    river_cancel_bank=None,
    river_cool_day: bool = False,
) -> AimResult:
    """Hold Left Mouse Button and closed-loop steer the cast reticle onto a fish until solid HIT.

    Shared by both fixed-spot fishing (`mode="stationary"`) and coastal patrol fishing
    (`mode="strict"`):
    - While holding LMB, the camera locks in place and mouse deltas move the 2D cast reticle.
    - Tracks live fish velocity `(vx, vy)` on the frozen camera and applies a bounded predictive
      lead (`~0.55s` flight time, capped at `55 px`) so moving fish are intercepted ahead of
      their nose rather than behind their tail.
    - When `hit` (solid glowing ring) triggers on a swimming fish while the reticle is trailing
      behind its movement vector, applies one fast lead nudge before releasing.
    - `mode="strict"`: Servos onto `initial_target` (or live deep-water fish); fast-fails if
      the reticle covers the candidate without turning solid (proving it is not a real fish)
      or hits max cast radius, then drags onto dry land (`red`) before release to cancel cleanly.
    - `mode="stationary"`: Releases immediately if already solid; otherwise servos onto any
      detected fish shadow, and if none is detected (or target wasn't locked), sweeps across
      castable water watching for solid `hit` on every frame. If no fish is in range after the
      sweep, returns off dry land (`red`) onto valid water before releasing as a safe fallback.
    """
    from tidekit.vision.fishing_vision import (
        CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS, is_cast_line_active, is_idle_hud, retract_cast_and_wait,
        retract_if_line_still_active, set_left_hold,
    )
    from tidekit.navigation.controller import relative_camera
    from tidekit.core.task_control import task_time

    strict = mode == "strict"
    river = strict and cancel_direction == "river"
    track_coastal_target = strict and ocean_side in ("left", "right") and initial_target is not None
    sea = track_coastal_target and fish_detector is None and cancel_direction is None
    profile = tracker.profile if sea and tracker is not None else BASELINE
    aim_cfg = profile.aim
    snap_radius = aim_cfg.snap_radius_px if sea else _CAST_TARGET_SNAP_RADIUS
    quality_policy = normalize_fish_target_quality(target_quality)
    adapter.release()
    adapter.check()

    def _ai_conf_of(fish: FishShadow | None) -> float | None:
        if fish is not None and fish.source in ("ai_fish", "ai_gold"):
            return round(float(fish.peak_contrast) / 100.0, 3)
        return None

    target_x = initial_target.cx if initial_target is not None else None
    target_y = initial_target.cy if initial_target is not None else None
    target_area = int(initial_target.area_px) if initial_target is not None else 0
    target_is_gold = bool(initial_target.is_gold) if initial_target is not None else False
    target_source: str | None = initial_target.source if initial_target is not None else None
    target_box: tuple[int, int, int, int] | None = initial_target.box if initial_target is not None else None
    target_conf: float | None = _ai_conf_of(initial_target)
    cancel_reason: str | None = None
    rejected_sources: list[str] = []
    fish_vx = 0.0
    fish_vy = 0.0
    vel_samples = 0
    last_fish_at = task_time.monotonic()
    # Verified from live SeizeInput telemetry: ~3.5-4.5 mouse counts per 1280x720 reticle px.
    # Start slightly conservative (3.2) on cast #1, self-calibrate on observed displacement,
    # and reuse the learned per-PC ratio across subsequent casts via `tracker`.
    gain_x = 3.2
    gain_y = 3.2
    gain_calibrated = False
    if tracker is not None:
        if tracker.reticle_gain_x is not None and 0.5 <= tracker.reticle_gain_x <= 6.5:
            gain_x = float(tracker.reticle_gain_x)
            gain_calibrated = True
        if tracker.reticle_gain_y is not None and 0.5 <= tracker.reticle_gain_y <= 6.5:
            gain_y = float(tracker.reticle_gain_y)
            gain_calibrated = True
    prev_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None
    last_water_ret: tuple[int, int] | None = None
    drop_xy: tuple[int, int] | None = None
    cached_ocean: np.ndarray | None = None
    best_ring_diag: tuple[float, int, int] = (0.0, 99, 0)
    hit_ring_diag: tuple[float, int, int] | None = None
    last_aim_frame = None
    last_miss_frame = None
    last_miss_xy: tuple[int, int] | None = None
    last_red_frame = None
    last_red_xy: tuple[int, int] | None = None
    clamped_streak = 0
    missing_ret_streak = 0
    red_only_streak = 0
    red_start_dist: float | None = None
    on_target_miss_steps = 0
    micro_probe_active = False
    probe_anchor: tuple[float, float] | None = None
    probe_scale = 1.0
    probe_stuck_steps = 0
    lead_nudges_done = 0
    center_nudges_done = 0
    sweep_step = 0
    sweeping = False
    hit_cast = False
    abort_triggered = False
    last_ret: CastReticle | None = None
    # Holding LMB pans/zooms the aiming camera in both coastal and Bazaar modes, so
    # `initial_target` is in pre-aim coordinates until re-anchored on the locked aiming camera.
    first_live_snap = True
    live_fish_synced = False
    last_frame = None if river or sea else runtime.capture()
    vertical_scale = getattr(runtime, "capture_vertical_scale", 1.0)
    gain_y /= vertical_scale
    learn_sea_gain = sea and vertical_scale == 1.0
    probe_scans = probe_matches = 0
    recenter_after_probe = False
    snap_misses = 0
    inner_stalls = 0
    zoom_point = None
    zoom_probe_used = False
    ring_overlap = False
    tried_snap_crop = False

    def _sea_candidates(raw):
        # A full ring exclusion also hides the fish under it, and LMB camera zoom-out
        # shrinks coastal fish pixel area to ~0.40-0.50x. Keep plausible sizes while
        # still rejecting tiny noise specks.
        floor = max(220, int(min(target_area, initial_target.area_px) * aim_cfg.radial_area_ratio))
        eligible = [f for f in raw if f.area_px >= floor]
        if target_is_gold or ret.state != "miss":
            return eligible
        # During zoom the AI can merge a ~1700 px fish and the dashed
        # reticle into a ~10000 px box. Prefer a separate fish if visible.
        separate = [
            f for f in eligible
            if not (f.source == "ai_fish" and f.area_px >= max(7800, 2.6 * initial_target.area_px)
                    and math.hypot(f.cx - ret.cx, f.cy - ret.cy) <= 20)
        ]
        if first_live_snap and not any(
            not f.is_gold and math.dist((f.cx, f.cy), (target_x, target_y)) <= snap_radius
            for f in separate
        ):
            return eligible
        return separate

    def _detect_reticle(
        img: np.ndarray | None, hint: tuple[int, int] | None = None, *, pulling: bool = False,
    ) -> CastReticle | None:
        if img is None:
            return None
        if pulling and river and isinstance(coastal, CoastalVision):
            return coastal.detect_cast_reticle(
                img, hint_xy=hint, vertical_scale=vertical_scale, river_cancel=True,
            )
        return detect_runtime_reticle(coastal, runtime, img, hint_xy=hint)

    if runtime.stopped:
        return AimResult("stopped", last_frame, None)
    set_left_hold(adapter, True, allow_background=False)
    aim_started_at = task_time.monotonic()
    ocean_zoom_refreshed = False
    early_ocean_refresh = False
    try:
        runtime.sleep(max(0.18, min(0.225 if sea else 0.25, fallback_hold_s)))
        aim_deadline = task_time.monotonic() + timeout_s

        river_scan_after = 0.0
        river_scan_cost = 0.0
        river_edge_stalls = 0
        river_empty_scans = 0
        river_seen: list[FishShadow] = []
        river_seen_at = -math.inf
        blocked_river_xy = None
        spawn_hint = None
        if river and ocean_side in ("left", "right"):
            spawn_hint = (865 if ocean_side == "right" else 415, int(round(556 * vertical_scale)))
        elif sea and vertical_scale == 1.0:
            # The initial ring is usually just above the player. Local search
            # falls back to the full frame in the same detector call.
            spawn_hint = (640, 245)
        move_pending = False
        while not runtime.stopped:
            final_check = task_time.monotonic() >= aim_deadline
            if final_check and not move_pending:
                break
            # One observation for the last commanded move, even on a slow capture loop.
            # This pass may release a real hit but may never issue another aim step.
            move_pending = False
            adapter.check()
            frame = runtime.capture()
            now_t = task_time.monotonic()
            if sea and frame is None:
                prev_ret = prev_move = last_ret = None
                clamped_streak = probe_stuck_steps = 0
                runtime.sleep(0.067)
                continue
            last_frame = frame
            last_aim_frame = frame

            hint_xy = spawn_hint if last_water_ret is None and missing_ret_streak == 0 else None
            if prev_ret is not None and prev_ret.state in ("hit", "miss"):
                if prev_move is not None:
                    hint_xy = (
                        int(round(prev_ret.cx + prev_move[0] / max(gain_x, 1.0))),
                        int(round(prev_ret.cy + prev_move[1] / max(gain_y, 1.0))),
                    )
                else:
                    hint_xy = (prev_ret.cx, prev_ret.cy)
            # A moving ring may be transparent for one frame. Refresh that frame
            # before paying for a full-frame search and a red-land fallback.
            local_retry = (
                river and hint_xy is not None and prev_move is not None
                and not final_check and missing_ret_streak == 0 and frame is not None
                and isinstance(coastal, CoastalVision) and coastal.reticle_ready
            )
            if local_retry:
                ret = coastal.detect_cast_reticle(
                    frame, hint_xy=hint_xy, vertical_scale=vertical_scale, local_only=True,
                )
            else:
                ret = _detect_reticle(frame, hint_xy)
            recovered_arc = (
                river and ret is not None and ret.state == "miss" and live_fish_synced
                and target_x is not None and target_y is not None
                and math.hypot(ret.cx - target_x, ret.cy - target_y) <= 92.0
                and _river_solid_arc(frame, ret, vertical_scale)
            )
            if recovered_arc:
                ret = replace(ret, state="hit")
            last_ret = ret
            if river and river_trace is not None:
                river_trace.append(dict(
                    ms=round((now_t - aim_deadline + timeout_s) * 1000),
                    hold_ms=round((now_t - aim_started_at) * 1000),
                    ret=[ret.state, ret.cx, ret.cy] if ret else None,
                    target=[target_x, target_y], gain=[round(gain_x, 2), round(gain_y, 2)],
                    probe=on_target_miss_steps, synced=live_fish_synced, final=final_check,
                    arc=recovered_arc, local=local_retry,
                ))
            if abort_check is not None:
                abort_reason = abort_check(frame, ret)
                if abort_reason:
                    cancel_reason = str(abort_reason)
                    abort_triggered = True
                    break
            if ret is None:
                if sea:
                    prev_ret, prev_move = None, None
                    clamped_streak = probe_stuck_steps = 0
                if final_check:
                    break
                missing_ret_streak += 1
                if local_retry:
                    move_pending = True
                    runtime.sleep(0.022)
                    continue
                # Only run OCR for zero-stamina toast when reticle failed to appear
                # (keeps the active aiming loop running at ~10-12 FPS instead of ~1.8 FPS).
                if missing_ret_streak == 2:
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                        return AimResult("stamina", frame, None)
                # Behind a pillar the game may never enter cast mode. A blind
                # probe then rotates the main camera instead of moving a ring.
                if (
                    strict and not river
                    and last_water_ret is None
                    and ocean_side in ("left", "right")
                    and missing_ret_streak in (2, 4)
                ):
                    # When aiming near a raised cliff corner pillar, the reticle can sit occluded on the
                    # ledge; probe slightly toward open water so castable nearby water lights up cleanly.
                    steer_dir = -1 if ocean_side == "left" else 1
                    p_px = 80.0 if missing_ret_streak == 2 else 75.0
                    py_px = -22.0 if missing_ret_streak == 2 else 35.0
                    probe_dx = steer_dir * int(max(220, min(520, round(p_px * gain_x))))
                    probe_dy = int(max(-200, min(200, round(py_px * gain_y))))
                    chunks = _split_reticle_move(probe_dx, probe_dy, max_dy_chunk=260, max_dx_chunk=480)
                    for c_idx, (cdx, cdy) in enumerate(chunks):
                        relative_camera(runtime.controller, cdx, cdy)
                        if c_idx + 1 < len(chunks):
                            runtime.sleep(0.012)
                    runtime.sleep(0.06)
                    continue
                max_missing = 6 if strict else 3
                if missing_ret_streak >= max_missing:
                    cancel_reason = "no_reticle"
                    if strict:
                        runtime.log("按住抛竿后未识别到抛竿落点指示器，取消本次瞄准。", detail=True)
                    else:
                        runtime.log("未识别到抛竿落点指示器，直接按常规抛竿松手。", detail=True)
                    break
                runtime.sleep(0.07)
                continue
            missing_ret_streak = 0

            river_red_blocked = False
            if ret.state in ("hit", "miss"):
                red_only_streak = 0
                red_start_dist = None
                last_water_ret = (ret.cx, ret.cy)
                drop_xy = (ret.cx, ret.cy)
                if ret.state == "miss":
                    last_miss_frame = frame
                    last_miss_xy = (ret.cx, ret.cy)
                if ret.coverage > best_ring_diag[0] or (
                    abs(ret.coverage - best_ring_diag[0]) < 0.02 and ret.transitions < best_ring_diag[1]
                ):
                    best_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)
            elif ret.state == "red":
                last_red_frame = frame
                last_red_xy = (ret.cx, ret.cy)
                if river and target_x is not None and target_y is not None:
                    # A cast can start on water and only later run into spray.
                    # Compare both ring positions to the same live target.
                    red_only_streak += 1
                    gap = math.hypot(target_x - ret.cx, target_y - ret.cy)
                    if red_only_streak == 1:
                        red_start_dist = gap
                    elif prev_ret is not None and prev_ret.state == "red" and prev_move is not None:
                        previous_gap = math.hypot(target_x - prev_ret.cx, target_y - prev_ret.cy)
                        river_red_blocked = (
                            previous_gap - gap < 10.0
                            or (red_only_streak >= 3 and red_start_dist is not None and red_start_dist - gap < 25.0)
                        )
                elif last_water_ret is None:
                    red_only_streak += 1
                    cur_red_dist = (
                        math.hypot(target_x - ret.cx, target_y - ret.cy)
                        if (target_x is not None and target_y is not None)
                        else None
                    )
                    if red_start_dist is None and cur_red_dist is not None:
                        red_start_dist = cur_red_dist
                    if strict and red_only_streak >= 10 and (
                        red_only_streak >= 14
                        or (red_start_dist is not None and cur_red_dist is not None and (red_start_dist - cur_red_dist) < 25.0)
                    ):
                        cancel_reason = "stuck_on_red"
                        runtime.log("抛竿落点持续处于不可抛竿红圈区域，放弃本次瞄准。", detail=True)
                        break
                else:
                    red_only_streak = 0
                    red_start_dist = None

            # Self-calibrate mouse-delta -> screen-pixel gain BEFORE handling solid `hit` so
            # even single-step hits calibrate and persist true gain for subsequent casts.
            # Only use consecutive open-water observations. Probe/clamp motion is not linear.
            if (
                prev_ret is not None
                and prev_move is not None
                and prev_ret.state in ("hit", "miss")
                and ret.state in ("hit", "miss")
                and clamped_streak == 0
                and not (sea and micro_probe_active)
            ):
                sent_dx, sent_dy = prev_move
                drx = ret.cx - prev_ret.cx
                dry = ret.cy - prev_ret.cy
                updated_gain = False
                if learn_sea_gain:
                    new_x = _coastal_gain_sample(gain_x, sent_dx, drx)
                    new_y = _coastal_gain_sample(gain_y, sent_dy, dry)
                    if new_x is not None:
                        gain_x = new_x
                    if new_y is not None:
                        gain_y = new_y
                    updated_gain = new_x is not None or new_y is not None
                else:
                    if abs(sent_dx) >= 40 and abs(drx) >= 10:
                        obs_gx = float(sent_dx) / float(drx)
                        if 1.2 <= obs_gx <= 7.5:
                            gain_x = 0.70 * gain_x + 0.30 * obs_gx
                            updated_gain = True
                    if abs(sent_dy) >= 40 and abs(dry) >= 10:
                        obs_gy = float(sent_dy) / float(dry)
                        if 1.2 <= obs_gy <= 7.5:
                            gain_y = 0.70 * gain_y + 0.30 * obs_gy
                            updated_gain = True
                if updated_gain:
                    gain_calibrated = True
                    if tracker is not None:
                        tracker.reticle_gain_x = round(max(1.8, min(6.5, gain_x)), 4)
                        tracker.reticle_gain_y = round(max(1.8, min(6.5, gain_y * vertical_scale)), 4)

            # Fast real-time solid-ring lock-on BEFORE running fish shadow detection so a
            # confirmed solid ring releases immediately instead of waiting ~200 ms or drifting
            # off target. In strict gold_only mode (or when actively pursuing a gold fish),
            # ignore incidental hits far from our locked gold target. Never gate ordinary casts
            # by a tight radius around pre-aim coordinates: holding LMB shifts the aiming camera
            # by ~70-190 px and the game's solid ring locks ~100-150 px around real fish.
            hit_allowed = True
            if (
                strict
                and (quality_policy == "gold_only" or target_is_gold)
                and target_x is not None
                and target_y is not None
                and math.hypot(ret.cx - target_x, ret.cy - target_y)
                > (snap_radius if first_live_snap else _CAST_TARGET_HIT_RADIUS)
            ):
                hit_allowed = False

            if ret.state == "hit" and hit_allowed:
                # In snow the first solid ring can appear during the camera pan.
                # Observe it again on the settled view before releasing or steering.
                fast_river_hit = (
                    river and river_cool_day and track_coastal_target and not target_is_gold
                    and not final_check and not micro_probe_active and now_t - aim_started_at < 1.40
                )
                if fast_river_hit and first_live_snap and now_t - aim_started_at < 0.40:
                    remaining = aim_started_at + 0.40 - task_time.monotonic()
                    if remaining > 0:
                        runtime.sleep(remaining)
                    continue
                # During sea zoom, the last fish observation can be tens of
                # pixels farther out than the current lock. Preserve a clear
                # solid ring instead of dragging it back to an older position.
                keep_sea_lock = (
                    sea and live_fish_synced and not target_is_gold
                    and quality_policy == "all" and target_source == "ai_fish"
                    and ret.coverage >= aim_cfg.zoom_lock_coverage and ret.transitions <= aim_cfg.zoom_lock_transitions
                    and target_x is not None and target_y is not None
                    and (
                        (math.hypot(ret.cx - target_x, ret.cy - target_y) <= aim_cfg.zoom_lock_distance_px
                         and now_t - aim_started_at <= 1.35)
                        or (zoom_point is not None and now_t - aim_started_at <= 1.60
                            and math.dist((ret.cx, ret.cy), zoom_point) <= aim_cfg.zoom_hint_distance_px
                            and ret.coverage >= aim_cfg.zoom_hint_coverage and ret.transitions <= aim_cfg.zoom_hint_transitions)
                    )
                )
                # Never run a full fish scan on a solid river ring.
                if (
                    not river and not keep_sea_lock and not final_check and center_nudges_done == 0
                    and ((not live_fish_synced) or (now_t - last_fish_at) > 0.35)
                    and gain_calibrated
                ):
                    if fish_detector is not None:
                        sync_raw = fish_detector(frame)
                    else:
                        if cached_ocean is None:
                            cached_ocean = (
                                segment_open_ocean(frame, tracker=tracker)
                                if tracker is not None
                                else segment_open_ocean(frame)
                            )
                        sync_raw = detect_fish_shadows(
                            frame,
                            ocean_mask=cached_ocean,
                            tracker=tracker,
                            max_y=COASTAL_FISH_MAX_Y if track_coastal_target else 575,
                            exclude_xy=None,
                        )
                    if sea:
                        sync_raw = _sea_candidates(sync_raw)
                    sync_sel = select_fish_shadows(sync_raw, quality_policy)
                    if sync_sel:
                        near_hit = min(
                            sync_sel,
                            key=lambda f: math.hypot(f.cx - ret.cx, f.cy - ret.cy),
                        )
                        if math.hypot(near_hit.cx - ret.cx, near_hit.cy - ret.cy) <= 130.0:
                            target_x, target_y = near_hit.cx, near_hit.cy
                            target_area = int(near_hit.area_px)
                            target_is_gold = target_is_gold or near_hit.is_gold
                            target_source = near_hit.source
                            target_box = near_hit.box
                            target_conf = _ai_conf_of(near_hit)
                            live_fish_synced = True
                            first_live_snap = False
                            last_fish_at = now_t

                # When a live fish center has been observed on THIS locked aiming camera AND
                # mouse gain is calibrated for this PC, if the reticle caught off-center on
                # the solid lock (16-115 px away), apply ONE bounded center-nudge with instant
                # rollback if it ever slips off the solid ring.
                if (
                    (not river or (
                        fast_river_hit and now_t - last_fish_at <= 0.32
                        and aim_deadline - task_time.monotonic() >= 0.45
                    ))
                    and not keep_sea_lock and not final_check and center_nudges_done == 0
                    and live_fish_synced
                    and gain_calibrated
                    and target_source in ("ai_fish", "ai_gold", "river_cv", "river_gold")
                    and target_x is not None
                    and target_y is not None
                    and (now_t - last_fish_at) <= 0.45
                ):
                    edge_dx = target_x - ret.cx
                    edge_dy = target_y - ret.cy
                    edge_dist = math.hypot(edge_dx, edge_dy)
                    nudge_limit = 82.0 if river else 115.0
                    max_nudge_px = 28.0 if river else 68.0
                    min_nudge = max(32.0, min_center_nudge_px) if river else float(min_center_nudge_px)
                    if min_nudge < edge_dist <= nudge_limit:
                        center_nudges_done += 1
                        step_frac = min(max_nudge_px, edge_dist * 0.82) / edge_dist
                        nudge_max_dx = int(max(320, min(680, round(max_nudge_px * gain_x))))
                        nudge_max_dy = int(max(220, min(460, round(max_nudge_px * gain_y))))
                        cdx = int(max(-nudge_max_dx, min(nudge_max_dx, round(edge_dx * step_frac * gain_x))))
                        cdy = int(max(-nudge_max_dy, min(nudge_max_dy, round(edge_dy * step_frac * gain_y))))
                        if abs(cdx) >= 10 or abs(cdy) >= 10:
                            prev_ret = ret
                            prev_move = (cdx, cdy)
                            nudge_chunks = _split_reticle_move(cdx, cdy, max_dy_chunk=260, max_dx_chunk=480)
                            for c_idx, (sdx, sdy) in enumerate(nudge_chunks):
                                relative_camera(runtime.controller, sdx, sdy)
                                if c_idx + 1 < len(nudge_chunks):
                                    runtime.sleep(0.015)
                            runtime.sleep(0.070)
                            post = runtime.capture()
                            last_frame = post
                            post_hint = (
                                int(round(ret.cx + cdx / max(gain_x, 1.0))),
                                int(round(ret.cy + cdy / max(gain_y, 1.0))),
                            )
                            post_ret = _detect_reticle(post, post_hint)
                            if post_ret is not None and post_ret.state == "hit" and (
                                not track_coastal_target
                                or math.hypot(post_ret.cx - target_x, post_ret.cy - target_y) <= edge_dist
                            ):
                                drop_xy = (post_ret.cx, post_ret.cy)
                                hit_ring_diag = (post_ret.coverage, post_ret.transitions, post_ret.inner_bright)
                                last_aim_frame = post
                                hit_cast = True
                                runtime.log(
                                    (f"抛竿落点实线命中鱼影（cov={post_ret.coverage:.2f}, tr={post_ret.transitions}），"
                                     f"立即松手抛竿。河鱼收心前偏移={edge_dist:.0f}px。" if river else
                                     f"抛竿落点已收心至鱼影中心附近并实线锁定（偏移 {edge_dist:.0f}px→居中），立即松手抛竿。"),
                                    detail=True,
                                )
                                break
                            # Slipped off solid lock -> immediately step back to the confirmed solid spot.
                            back_chunks = _split_reticle_move(-cdx, -cdy, max_dy_chunk=260, max_dx_chunk=480)
                            for c_idx, (sdx, sdy) in enumerate(back_chunks):
                                relative_camera(runtime.controller, sdx, sdy)
                                if c_idx + 1 < len(back_chunks):
                                    runtime.sleep(0.015)
                            runtime.sleep(0.070)
                            back = runtime.capture()
                            last_frame = back
                            back_ret = _detect_reticle(back, (ret.cx, ret.cy))
                            if back_ret is not None and back_ret.state == "hit" and (
                                not track_coastal_target
                                or math.hypot(back_ret.cx - ret.cx, back_ret.cy - ret.cy) <= 40.0
                            ):
                                drop_xy = (back_ret.cx, back_ret.cy)
                                hit_ring_diag = (back_ret.coverage, back_ret.transitions, back_ret.inner_bright)
                                last_aim_frame = back
                                hit_cast = True
                                runtime.log(
                                    (f"抛竿落点实线命中鱼影（cov={back_ret.coverage:.2f}, tr={back_ret.transitions}），"
                                     "立即松手抛竿。河鱼收心回退。" if river else
                                     f"抛竿收心回退至原实线锁定点（cov={back_ret.coverage:.2f}, tr={back_ret.transitions}），立即松手抛竿。"),
                                    detail=True,
                                )
                                break
                            if river or sea:
                                # The nudge and rollback cancel each other. Never learn gain
                                # from the forward command against the post-rollback frame.
                                prev_ret, prev_move = back_ret, None
                                last_ret, last_aim_frame = back_ret, back
                            continue

                fish_speed_now = math.hypot(fish_vx, fish_vy)
                should_lead_nudge = False
                # A solid coastal lock is authoritative: release immediately instead of risking
                # losing the solid ring for a predictive nudge.
                if (
                    not strict
                    and lead_nudges_done == 0
                    and vel_samples >= 2
                    and fish_speed_now >= 32.0
                    and target_x is not None
                    and target_y is not None
                ):
                    rel_x = ret.cx - target_x
                    rel_y = ret.cy - target_y
                    along_v = (rel_x * fish_vx + rel_y * fish_vy) / fish_speed_now
                    if along_v < 8.0:
                        should_lead_nudge = True

                if should_lead_nudge and target_x is not None and target_y is not None:
                    lead_nudges_done += 1
                    lead_d = min(32.0, fish_speed_now * 0.45)
                    aim_tx = target_x + (fish_vx / fish_speed_now) * lead_d
                    aim_ty = target_y + (fish_vy / fish_speed_now) * lead_d
                    # Keep the lead nudge strictly inside the solid-ring lock radius (~30 px)
                    # so we never throw a confirmed solid lock out into empty water.
                    ndx = int(max(-110, min(110, round((aim_tx - ret.cx) * gain_x * 0.75))))
                    ndy = int(max(-85, min(85, round((aim_ty - ret.cy) * gain_y * 0.75))))
                    if abs(ndx) >= 16 or abs(ndy) >= 16:
                        prev_ret = ret
                        prev_move = (ndx, ndy)
                        for sx, sy in _split_reticle_move(ndx, ndy):
                            relative_camera(runtime.controller, sx, sy)
                        runtime.sleep(0.065)
                        post = runtime.capture()
                        last_frame = post
                        post_hint = (
                            int(round(ret.cx + ndx / max(gain_x, 1.0))),
                            int(round(ret.cy + ndy / max(gain_y, 1.0))),
                        )
                        post_ret = _detect_reticle(post, post_hint)
                        if post_ret is not None and post_ret.state == "hit":
                            drop_xy = (post_ret.cx, post_ret.cy)
                            hit_ring_diag = (post_ret.coverage, post_ret.transitions, post_ret.inner_bright)
                            last_aim_frame = post
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点已带提前量实线命中游动鱼影（v={fish_speed_now:.0f}px/s），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        # If the small lead nudge stepped off the solid ring, immediately step back
                        # onto the confirmed solid lock instead of drifting into empty water.
                        for sx, sy in _split_reticle_move(-ndx, -ndy):
                            relative_camera(runtime.controller, sx, sy)
                        runtime.sleep(0.065)
                        back = runtime.capture()
                        last_frame = back
                        back_ret = _detect_reticle(back, (ret.cx, ret.cy))
                        if back_ret is not None and back_ret.state == "hit":
                            drop_xy = (back_ret.cx, back_ret.cy)
                            hit_ring_diag = (back_ret.coverage, back_ret.transitions, back_ret.inner_bright)
                            last_aim_frame = back
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点实线命中鱼影（cov={back_ret.coverage:.2f}, tr={back_ret.transitions}），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        continue

                hit_cast = True
                drop_xy = (ret.cx, ret.cy)
                hit_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)
                lock_tag = " zoom_lock=1" if keep_sea_lock else ""
                runtime.log(
                    f"抛竿落点实线命中鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），立即松手抛竿。{lock_tag}",
                    detail=True,
                )
                break

            if final_check or (river and task_time.monotonic() >= aim_deadline):
                if river and ret.state == "red":
                    cancel_reason = "stuck_on_red"
                break

            # Refresh visible open-water fish shadows & estimate 2D swimming velocity on static camera.
            # During coastal LMB camera zoom-out (~0.25-1.05s), keep frequent fish rescans so the
            # reticle follows the fish as it shrinks radially inward instead of overshooting stale
            # pre-zoom coordinates.
            aim_elapsed = now_t - aim_started_at
            if river and track_coastal_target and first_live_snap and aim_elapsed < 0.36:
                # A real hit was already handled above. Capture a fresh view before
                # caching the pool, matching a fish or issuing the first drag.
                remaining_pan = aim_started_at + 0.36 - task_time.monotonic()
                if remaining_pan > 0:
                    runtime.sleep(remaining_pan)
                continue
            sea_zoom_window = sea and aim_elapsed < aim_cfg.zoom_window_s
            rescan_interval_s = (
                aim_cfg.zoom_rescan_s
                if sea_zoom_window
                else (
                    0.40
                    if (target_x is not None and target_y is not None and math.hypot(target_x - ret.cx, target_y - ret.cy) > 150.0)
                    else 0.30
                )
            )
            skip_coarse_fish_scan = (
                live_fish_synced
                and (not first_live_snap)
                and (not micro_probe_active)
                and target_x is not None
                and target_y is not None
                and (now_t - last_fish_at) < rescan_interval_s
            )
            # Preserve the first camera sync. Budget subsequent scans from completion
            # and leave time for a corrective move and one more ring observation.
            if river and river_scan_cost > 0.0:
                scan_now = task_time.monotonic()
                if (
                    scan_now < river_scan_after or aim_deadline - scan_now < river_scan_cost + 0.25
                    or (micro_probe_active and now_t - last_fish_at < 0.35 and not target_is_gold)
                ):
                    skip_coarse_fish_scan = True
            # The third stalled move already meets the clamp test below.
            stalled_move = (
                prev_ret is not None and prev_move is not None
                and math.hypot(*prev_move) >= 90.0
                and math.hypot(ret.cx - prev_ret.cx, ret.cy - prev_ret.cy) < 6.0
            )
            if river:
                # A ring near an edge can still be travelling back into the pool.
                river_edge = abs(ret.cx - 640) >= 195 or ret.cy >= 490 or ret.cy <= 255
                pinned = False
                if (
                    live_fish_synced and not micro_probe_active and ret.state == "miss"
                    and prev_ret is not None and prev_ret.state == "miss" and prev_move is not None
                    and river_edge and target_x is not None and target_y is not None
                ):
                    err_x, err_y = target_x - ret.cx, target_y - ret.cy
                    remaining = math.hypot(err_x, err_y)
                    commanded = prev_move[0] / gain_x * err_x + prev_move[1] / gain_y * err_y
                    progress = math.hypot(target_x - prev_ret.cx, target_y - prev_ret.cy) - remaining
                    pushing_out = (
                        (abs(ret.cx - 640) >= 195 and (ret.cx - 640) * err_x > 0 and abs(err_x) >= 35)
                        or (ret.cy >= 490 and err_y >= 35) or (ret.cy <= 255 and err_y <= -35)
                    )
                    pinned = pushing_out and remaining > 55 and commanded >= 28 * remaining and progress < 6
                river_edge_stalls = river_edge_stalls + 1 if pinned else 0
                edge_target = (target_x, target_y)
            if sea and not micro_probe_active and clamped_streak >= 2 and stalled_move:
                skip_coarse_fish_scan = True
            if river_red_blocked:
                budget = aim_deadline - task_time.monotonic()
                if (
                    blocked_river_xy is not None or not track_coastal_target or fish_detector is None
                    or budget < 0.32 or (now_t - river_seen_at > 0.65 and budget < river_scan_cost + 0.35)
                ):
                    cancel_reason = "stuck_on_red"
                    break
                skip_coarse_fish_scan = False
            if (not sweeping) and (not skip_coarse_fish_scan):
                ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
                if river_red_blocked and now_t - river_seen_at <= 0.65:
                    raw_det = all_fishes = river_seen
                elif fish_detector is not None:
                    if river:
                        scan_start = task_time.monotonic()
                    raw_det = fish_detector(frame)
                    if river:
                        if blocked_river_xy is not None:
                            raw_det = [f for f in raw_det if math.dist((f.cx, f.cy), blocked_river_xy) > 80]
                        river_seen, river_seen_at = raw_det, now_t
                        river_empty_scans = 0 if raw_det else river_empty_scans + 1
                        scan_end = task_time.monotonic()
                        river_scan_cost = scan_end - scan_start
                        river_scan_after = scan_end + max(0.18, min(0.60, 1.3 * river_scan_cost))
                        if river_trace is not None:
                            river_trace[-1].update(
                                scan_ms=round((scan_end - now_t) * 1000),
                                detect_ms=round(river_scan_cost * 1000), raw=len(raw_det),
                            )
                    if ret_exclude is not None and not first_live_snap:
                        all_fishes = [
                            f
                            for f in raw_det
                            if abs(f.cx - ret_exclude[0]) > 72.0 or abs(f.cy - ret_exclude[1]) > 50.0
                        ]
                    else:
                        all_fishes = raw_det
                else:
                    if sea and not ocean_zoom_refreshed and aim_elapsed >= 0.78:
                        # An early miss refresh at 0.45s must not suppress this
                        # post-zoom refresh. The camera may still be moving.
                        cached_ocean = None
                        ocean_zoom_refreshed = True
                    if cached_ocean is None:
                        cached_ocean = (
                            segment_open_ocean(frame, tracker=tracker)
                            if tracker is not None
                            else segment_open_ocean(frame)
                        )
                    all_fishes = detect_fish_shadows(
                        frame,
                        ocean_mask=cached_ocean,
                        tracker=tracker,
                        max_y=COASTAL_FISH_MAX_Y if track_coastal_target else 575,
                        exclude_xy=None if sea or (track_coastal_target and first_live_snap) else ret_exclude,
                    )
                if sea:
                    all_fishes = _sea_candidates(all_fishes)
                fishes = select_fish_shadows(all_fishes, quality_policy)
                reacquired = False
                if track_coastal_target:
                    assert target_x is not None and target_y is not None
                    xy = (target_x, target_y)
                    dt_f = now_t - last_fish_at
                    radius = snap_radius if first_live_snap else _fish_tracking_radius(dt_f)
                    if (
                        river and live_fish_synced and not target_is_gold
                        and math.dist(xy, (ret.cx, ret.cy)) <= 90.0
                    ):
                        # The ring exclusion can remove the tracked fish. Keep its anchor
                        # instead of following a distant neighbour on a slow scan.
                        radius = min(radius, 90.0)
                    if river and first_live_snap and not river_red_blocked:
                        matched = _match_river_zoom_fish(fishes, initial_target, ret, ocean_side)
                        if matched is not None:
                            micro_probe_active = False
                            probe_anchor = prev_move = None
                            on_target_miss_steps = probe_stuck_steps = clamped_streak = river_edge_stalls = 0
                            recenter_after_probe = True
                            if river_trace:
                                river_trace[-1]["zoom_sync"] = [matched.cx, matched.cy]
                        elif not target_is_gold and not micro_probe_active:
                            # The ring can hide the body. Limit the outward move
                            # while retaining the original patrol anchor for retry.
                            outward = 1 if ocean_side == "right" else -1
                            gap = (initial_target.cx - ret.cx) * outward
                            if gap > 60:
                                shift = min(gap, _river_zoom_shift(initial_target, outward))
                                target_x = initial_target.cx - outward * shift
                    else:
                        matched = match_fish_shadow(fishes, xy, max_distance=radius, is_gold=target_is_gold)
                    if river_red_blocked:
                        # One switch per cast. Keep the policy and reset the servo
                        # via the normal first-snap path, without extending the deadline.
                        alternatives = [
                            f for f in fishes
                            if math.dist(xy, (f.cx, f.cy)) > 80
                            and 75 < math.hypot(f.cx - ret.cx, f.cy - ret.cy) <= 360
                            and (f.is_gold or f.source == "ai_fish" or (f.peak_contrast >= 28 and f.area_px >= 100))
                        ]
                        if not alternatives or aim_deadline - task_time.monotonic() < 0.28:
                            cancel_reason = "stuck_on_red"
                            break
                        matched = min(alternatives, key=lambda f: (
                            quality_policy == "gold_priority" and not f.is_gold,
                            f.source == "river_cv", math.hypot(f.cx - ret.cx, f.cy - ret.cy),
                        ))
                        blocked_river_xy = xy
                        first_live_snap = True
                        micro_probe_active = False
                        probe_anchor = prev_move = red_start_dist = None
                        red_only_streak = clamped_streak = on_target_miss_steps = probe_stuck_steps = 0
                        recenter_after_probe = True
                        if river_trace:
                            river_trace[-1]["red_switch"] = [matched.cx, matched.cy]
                    if river and micro_probe_active and matched is None and not first_live_snap:
                        # The reticle exclusion must not hide evidence at the old
                        # anchor and cause a jump to an unrelated neighbour.
                        old_visible = any(
                            math.dist(xy, (f.cx, f.cy)) <= 60 for f in raw_det
                        ) if fish_detector is not None else False
                        moved = [
                            f for f in fishes if f.is_gold == target_is_gold
                            and 60 < math.dist(xy, (f.cx, f.cy)) <= 220
                            and (f.is_gold or f.source == "ai_fish" or (f.peak_contrast >= 26 and f.area_px >= 80))
                        ]
                        if not old_visible and len(moved) == 1:
                            matched = moved[0]
                            reacquired = True
                            if river_trace:
                                river_trace[-1]["reacquired"] = [matched.cx, matched.cy]
                    if sea and first_live_snap:
                        if (
                            matched is None and profile.fish_detect.crop_enabled and not tried_snap_crop and snap_misses >= 1
                            and not target_is_gold and quality_policy == "all"
                            and target_source == "ai_fish" and aim_elapsed <= 1.10
                            and aim_deadline - now_t >= 0.40
                        ):
                            tried_snap_crop = True
                            snap_ocean, snap_pier = segment_coastal_scene(frame, tracker=tracker)
                            cached_ocean = snap_ocean
                            crop_hits = detect_coastal_fish_crop(
                                frame, ocean_side, snap_ocean, snap_pier, params=profile.fish_detect,
                            )
                            near_snap = [
                                f for f in crop_hits if 0.28 * target_area <= f.area_px <= 1.9 * target_area
                                and math.dist(xy, (f.cx, f.cy)) <= 145
                                and math.hypot(f.cx - ret.cx, f.cy - ret.cy) >= 45
                            ]
                            if len(near_snap) == 1:
                                matched = near_snap[0]
                                runtime.log("海岸抛竿局部重获鱼影。 snap_crop=1", detail=True)
                        if matched is None and aim_elapsed >= 0.45:
                            # Extended Euclidean matching below rejects area
                            # ratios <0.6 even when the projected zoom is clear.
                            matched = _match_radial_inward_fish(
                                [f for f in fishes if f.is_gold == target_is_gold
                                 and f.source == target_source and f.peak_contrast >= aim_cfg.radial_conf],
                                xy, target_is_gold=target_is_gold, target_area=target_area,
                                max_perp=aim_cfg.radial_perp_px, area_ratio=aim_cfg.radial_area_ratio,
                            )
                        # A large camera shift needs an unambiguous same-grade candidate.
                        if matched is None:
                            extended = [
                                f for f in fishes if f.is_gold == target_is_gold
                                and f.source == target_source and f.peak_contrast >= aim_cfg.extended_conf
                                and 0.6 * target_area <= f.area_px <= 2.0 * target_area
                                and math.dist(xy, (f.cx, f.cy)) <= 275.0
                            ]
                            if len(extended) == 1:
                                matched = extended[0]
                        if matched is None:
                            snap_misses += 1
                            # Never send repeated coarse moves using patrol-camera coordinates.
                            if snap_misses >= 5 or (snap_misses >= 3 and aim_elapsed >= 0.90):
                                cancel_reason = "target_lost"
                                runtime.log(
                                    f"抛竿视角未重获鱼影，停止粗调（原目标={xy}）。"
                                    f" scans={snap_misses}, elapsed={aim_elapsed:.2f}s", detail=True,
                                )
                                break
                            cached_ocean = None
                            prev_ret = prev_move = None
                            wait_s = max(0.067, min(0.20, 0.90 - aim_elapsed)) if snap_misses >= 3 else 0.067
                            runtime.sleep(wait_s)
                            continue
                        runtime.log(
                            f"海岸重锚 {xy}→({matched.cx:.0f},{matched.cy:.0f})，"
                            f"起始环=({ret.cx},{ret.cy})，面积={matched.area_px}", detail=True,
                        )
                    if matched is None and target_is_gold and not first_live_snap:
                        # The gold outline can flicker. Keep a close match without changing its grade.
                        matched = match_fish_shadow(all_fishes, xy, max_distance=55.0)
                    if sea and matched is None and not first_live_snap:
                        if not early_ocean_refresh and not ocean_zoom_refreshed and aim_elapsed >= 0.45:
                            # Pre-zoom ocean mask can clip shoreline fish that shrank inward.
                            cached_ocean = (
                                segment_open_ocean(frame, tracker=tracker)
                                if tracker is not None
                                else segment_open_ocean(frame)
                            )
                            early_ocean_refresh = True
                            all_fishes = _sea_candidates(
                                detect_fish_shadows(
                                    frame,
                                    ocean_mask=cached_ocean,
                                    tracker=tracker,
                                    max_y=COASTAL_FISH_MAX_Y,
                                    exclude_xy=None,
                                )
                            )
                            fishes = select_fish_shadows(all_fishes, quality_policy)
                            matched = match_fish_shadow(fishes, xy, max_distance=radius, is_gold=target_is_gold)
                            if matched is None and target_is_gold:
                                matched = match_fish_shadow(all_fishes, xy, max_distance=55.0)
                        if matched is None:
                            matched = _match_radial_inward_fish(
                                fishes,
                                xy,
                                target_is_gold=target_is_gold,
                                target_area=target_area,
                                max_perp=aim_cfg.radial_perp_px, area_ratio=aim_cfg.radial_area_ratio,
                            )
                            if matched is None and target_is_gold:
                                matched = _match_radial_inward_fish(
                                    all_fishes,
                                    xy,
                                    target_is_gold=False,
                                    target_area=target_area,
                                    max_perp=aim_cfg.radial_perp_px, area_ratio=aim_cfg.radial_area_ratio,
                                )
                            if matched is not None:
                                reacquired = True
                    if sea and micro_probe_active:
                        probe_scans += 1
                        probe_matches += int(matched is not None)
                    fishes = [matched] if matched is not None else []
                if fishes:
                    if first_live_snap:
                        # The coastal path has already matched the live detection to the
                        # pre-aim target. Stationary fishing can pick a fish near the ring.
                        first_live_snap = False
                        picked = min(
                            fishes,
                            key=lambda f: (0 if f.is_gold else 1, math.hypot(f.cx - ret.cx, f.cy - ret.cy)),
                        )
                        target_x, target_y = picked.cx, picked.cy
                        target_area = int(picked.area_px)
                        target_is_gold = picked.is_gold
                        target_source = picked.source
                        target_box = picked.box
                        target_conf = _ai_conf_of(picked)
                        live_fish_synced = True
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                        ring_overlap = (
                            sea and vertical_scale == 1.0 and not target_is_gold and quality_policy == "all"
                            and picked.source == "ai_fish" and ret.state == "miss"
                            and picked.area_px >= max(7800, 2.6 * initial_target.area_px)
                            and math.hypot(picked.cx - ret.cx, picked.cy - ret.cy) <= 20
                        )
                        if ring_overlap:
                            target_area = int(initial_target.area_px)
                            zoom_point = _coastal_zoom_point(initial_target)
                            runtime.log("海岸起始环遮挡，保留巡逻鱼影面积。 ring_overlap=1", detail=True)
                        if (
                            sea and not ring_overlap and vertical_scale == 1.0 and aim_elapsed <= 0.48
                            and picked.source == "ai_fish" and not picked.is_gold
                            and picked.peak_contrast >= aim_cfg.zoom_hint_conf and quality_policy == "all"
                            and picked.dist_to_player >= 175.0 and math.dist(
                                (picked.cx, picked.cy), (initial_target.cx, initial_target.cy),
                            ) <= 145.0
                        ):
                            zoom_point = _coastal_zoom_point(picked)
                    elif target_x is not None and target_y is not None:
                        if quality_policy == "gold_priority" and not target_is_gold and fishes[0].is_gold:
                            target_x, target_y = fishes[0].cx, fishes[0].cy
                            target_area = int(fishes[0].area_px)
                            target_is_gold = True
                            target_source = fishes[0].source
                            target_box = fishes[0].box
                            target_conf = _ai_conf_of(fishes[0])
                            live_fish_synced = True
                            micro_probe_active = False
                            probe_anchor = None
                            on_target_miss_steps = 0
                            probe_stuck_steps = 0
                            fish_vx, fish_vy = 0.0, 0.0
                            vel_samples = 0
                            last_fish_at = now_t
                        else:
                            nearest = min(
                                fishes,
                                key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                            )
                            dt_f = now_t - last_fish_at
                            max_jump = _fish_tracking_radius(dt_f)
                            if reacquired or math.hypot(nearest.cx - target_x, nearest.cy - target_y) <= max_jump:
                                ring_overlap = False
                                prev_tx, prev_ty = target_x, target_y
                                prev_r = math.hypot(prev_tx - PLAYER_SCREEN_CENTER[0], prev_ty - PLAYER_SCREEN_CENTER[1])
                                new_r = math.hypot(nearest.cx - PLAYER_SCREEN_CENTER[0], nearest.cy - PLAYER_SCREEN_CENTER[1])
                                if reacquired:
                                    fish_vx, fish_vy = 0.0, 0.0
                                    vel_samples = 0
                                    clamped_streak = 0
                                    if micro_probe_active:
                                        micro_probe_active = False
                                        probe_anchor = None
                                        on_target_miss_steps = 0
                                        probe_stuck_steps = 0
                                        probe_scans = probe_matches = 0
                                        recenter_after_probe = True
                                    if river:
                                        river_edge_stalls = 0
                                        prev_move = None
                                    label = "河鱼微扫重获鱼影" if river else "海岸镜头拉远径向重获鱼影"
                                    runtime.log(
                                        f"{label} ({prev_tx:.0f},{prev_ty:.0f})→"
                                        f"({nearest.cx:.0f},{nearest.cy:.0f})，面积={nearest.area_px}",
                                        detail=True,
                                    )
                                elif 0.04 <= dt_f <= 0.60 and not (sea and aim_elapsed < 0.95):
                                    inst_vx = (nearest.cx - target_x) / dt_f
                                    inst_vy = (nearest.cy - target_y) / dt_f
                                    if math.hypot(inst_vx, inst_vy) <= 220.0:
                                        fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                        fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                        vel_samples += 1
                                if sea and prev_r - new_r >= 20.0:
                                    # Target just pulled inward during camera zoom-out; don't let
                                    # stale outer-wall hits trigger a premature out_of_range cancel.
                                    clamped_streak = 0
                                target_x, target_y = nearest.cx, nearest.cy
                                target_area = (
                                    int(nearest.area_px)
                                    if (reacquired or (sea and aim_elapsed < 1.25))
                                    else max(target_area, int(nearest.area_px))
                                )
                                target_is_gold = target_is_gold or nearest.is_gold
                                target_source = nearest.source
                                target_box = nearest.box
                                target_conf = _ai_conf_of(nearest)
                                live_fish_synced = True
                                last_fish_at = now_t
                            elif ret.state == "red" or not strict:
                                target_x, target_y = fishes[0].cx, fishes[0].cy
                                target_area = int(fishes[0].area_px)
                                target_is_gold = fishes[0].is_gold
                                target_source = fishes[0].source
                                target_box = fishes[0].box
                                target_conf = _ai_conf_of(fishes[0])
                                live_fish_synced = True
                                micro_probe_active = False
                                probe_anchor = None
                                on_target_miss_steps = 0
                                probe_stuck_steps = 0
                                fish_vx, fish_vy = 0.0, 0.0
                                vel_samples = 0
                                last_fish_at = now_t
                    else:
                        target_x, target_y = fishes[0].cx, fishes[0].cy
                        target_area = int(fishes[0].area_px)
                        target_is_gold = fishes[0].is_gold
                        target_source = fishes[0].source
                        target_box = fishes[0].box
                        target_conf = _ai_conf_of(fishes[0])
                        live_fish_synced = True
                        micro_probe_active = False
                        probe_anchor = None
                        on_target_miss_steps = 0
                        probe_stuck_steps = 0
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                elif (
                    quality_policy == "gold_only"
                    and target_x is not None
                    and target_y is not None
                    and all_fishes
                ):
                    # Keep tight continuity tracking (<= 75 px) on an already-confirmed gold fish
                    # if its golden rim momentarily flickers out for a single frame, without jumping
                    # to unrelated ordinary fish elsewhere in the ocean.
                    nearest_any = min(
                        all_fishes,
                        key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                    )
                    if math.hypot(nearest_any.cx - target_x, nearest_any.cy - target_y) <= 75.0:
                        dt_f = now_t - last_fish_at
                        if 0.04 <= dt_f <= 0.60:
                            inst_vx = (nearest_any.cx - target_x) / dt_f
                            inst_vy = (nearest_any.cy - target_y) / dt_f
                            if math.hypot(inst_vx, inst_vy) <= 220.0:
                                fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                vel_samples += 1
                        target_x, target_y = nearest_any.cx, nearest_any.cy
                        target_area = max(target_area, int(nearest_any.area_px))
                        last_fish_at = now_t
                elif (not strict) and target_x is None:
                    sweeping = True

                # Decay stale velocity if no fresh fish observation matched recently so the
                # reticle never keeps drifting away into empty water on old momentum.
                if (now_t - last_fish_at) > 0.60:
                    fish_vx *= 0.4
                    fish_vy *= 0.4
                    if math.hypot(fish_vx, fish_vy) < 15.0:
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0

            if river and task_time.monotonic() >= aim_deadline:
                break
            if river and river_edge_stalls:
                if math.dist(edge_target, (target_x, target_y)) >= 20:
                    river_edge_stalls = clamped_streak = 0
                    prev_move = None
                elif river_edge_stalls >= 2:
                    cancel_reason = "out_of_range"
                    runtime.log("河鱼落点在边缘连续两步未接近目标，提前取消超距抛竿。", detail=True)
                    break
            fish_speed = math.hypot(fish_vx, fish_vy)
            lead_x = 0.0
            lead_y = 0.0
            if vel_samples >= 2 and fish_speed >= 26.0 and target_x is not None and target_y is not None:
                # Predict ~0.45s bobber flight time ahead, capped at 42 px so we stay within lock range.
                lead_dist = min(42.0, fish_speed * 0.45)
                lead_x = (fish_vx / fish_speed) * lead_dist
                lead_y = (fish_vy / fish_speed) * lead_dist

            # Only infer the minimum radius from a live inward target and a pinned
            # water ring. Small inward corrections can fall below the 90-count outer test.
            near_inner = False
            if sea and live_fish_synced and ret.state == "miss" and now_t - last_fish_at <= 0.60:
                center_x, center_y = PLAYER_SCREEN_CENTER
                rx, ry = ret.cx - center_x, ret.cy - center_y
                ring_r = math.hypot(rx, ry)
                fish_r = math.hypot(target_x - center_x, target_y - center_y)
                near_inner = 90 <= ring_r <= 155 and fish_r <= min(140, ring_r - 10)
                inward = (
                    near_inner
                    and prev_ret is not None and prev_ret.state == "miss" and prev_move is not None
                    and math.hypot(ret.cx - prev_ret.cx, ret.cy - prev_ret.cy) < 6
                    and rx * prev_move[0] / gain_x + ry * prev_move[1] / gain_y < -6 * ring_r
                )
                inner_stalls = inner_stalls + 1 if inward else 0
                if inner_stalls >= 2:
                    cancel_reason = "too_close"
                    runtime.log(f"落点内圈受限（鱼距={fish_r:.0f}, 环距={ring_r:.0f}），取消后尝试轻退。", detail=True)
                    break
            else:
                inner_stalls = 0

            # Detect max cast-radius clamping when a large move barely budges the reticle.
            if prev_ret is not None and prev_move is not None:
                if micro_probe_active:
                    clamped_streak = 0
                    if stalled_move:
                        probe_stuck_steps += 1
                    else:
                        probe_stuck_steps = 0
                    if strict and probe_stuck_steps >= (2 if river and river_edge else 3):
                        if near_inner:
                            cancel_reason = "too_close"
                            break
                        cancel_reason = "out_of_range"
                        micro_probe_active = False
                        probe_anchor = None
                        probe_stuck_steps = 0
                        runtime.log(
                            "微扫探测期间抛竿落点连续未移动（达最大抛竿半径），放弃该目标继续巡逻。",
                            detail=True,
                        )
                        break
                    if (not strict) and (not sweeping) and probe_stuck_steps >= 3:
                        sweeping = True
                        micro_probe_active = False
                        probe_anchor = None
                        target_x = None
                        target_y = None
                        target_area = 0
                        target_source = None
                        on_target_miss_steps = 0
                        probe_stuck_steps = 0
                elif stalled_move:
                    probe_stuck_steps = 0
                    clamped_streak += 1
                else:
                    probe_stuck_steps = 0
                    clamped_streak = 0

                if strict and clamped_streak >= 3:
                    cancel_reason = "out_of_range"
                    runtime.log("抛竿落点已达最大抛竿半径仍未命中目标鱼影，放弃该目标继续巡逻。", detail=True)
                    break
                if (not strict) and (not sweeping) and clamped_streak >= 3:
                    sweeping = True
                    target_x = None
                    target_y = None
                    target_area = 0
                    target_source = None
                    clamped_streak = 0

            if sweeping:
                if sweep_step >= len(_STATIONARY_SWEEP_DELTAS):
                    break
                if ret.state == "red" and last_water_ret is not None:
                    ex = last_water_ret[0] - ret.cx
                    ey = last_water_ret[1] - ret.cy
                    dx = int(max(-520, min(520, round(ex * gain_x * 0.95))))
                    dy = int(max(-260, min(260, round(ey * gain_y * 0.95))))
                    sweep_step += 1
                else:
                    base_dx, base_dy = _STATIONARY_SWEEP_DELTAS[sweep_step]
                    sweep_step += 1
                    scale = max(0.5, min(1.8, gain_x / 3.5))
                    dx = int(max(-520, min(520, round(base_dx * scale))))
                    dy = int(max(-260, min(260, round(base_dy * scale / vertical_scale))))
            else:
                assert target_x is not None and target_y is not None
                aim_x = target_x + lead_x
                aim_y = target_y + lead_y
                if zoom_point is not None and not micro_probe_active and aim_elapsed < 0.78 and ret.state == "miss":
                    # Anticipate only the inward part of the remaining pan.
                    # Stop applying the hint once a live match is closer in.
                    zx, zy = zoom_point
                    cx, cy = PLAYER_SCREEN_CENTER
                    if math.hypot(target_x - cx, target_y - cy) > math.hypot(zx - cx, zy - cy) + 25.0:
                        weight = min(0.90, max(0.0, (aim_elapsed - 0.20) * 2.55))
                        aim_x += weight * (zx - target_x)
                        aim_y += weight * (zy - target_y)
                ex = aim_x - ret.cx
                ey = aim_y - ret.cy
                dist = math.hypot(target_x - ret.cx, target_y - ret.cy)

                # If a live fish swam > 48 px away from the probe anchor while micro-probing,
                # exit micro-probe immediately and resume normal closed-loop servoing.
                if (
                    micro_probe_active
                    and probe_anchor is not None
                    and math.hypot(target_x - probe_anchor[0], target_y - probe_anchor[1]) > 48.0
                ):
                    recenter_after_probe = sea or river
                    micro_probe_active = False
                    probe_anchor = None
                    on_target_miss_steps = 0
                    probe_stuck_steps = 0

                # After reacquiring a moved target, don't immediately sweep away
                # from its new center on the first close approach.
                start_probe = dist <= 40.0 and ret.state == "miss"
                # Uncover the merged box with a single small move before the
                # hex sweep. Only an observed solid ring can authorize release.
                if ring_overlap and start_probe and not zoom_probe_used and zoom_point is not None:
                    zoom_probe_used = True
                    cached_ocean = None
                    ex, ey = zoom_point[0] - ret.cx, zoom_point[1] - ret.cy
                    dist = math.hypot(ex, ey)
                    start_probe = dist < 12.0
                    recenter_after_probe = False
                try_zoom = (
                    zoom_point is not None and not zoom_probe_used and not target_is_gold
                    and 0.65 <= aim_elapsed <= 1.65 and now_t - last_fish_at >= 0.26
                    and ret.state == "miss" and math.dist(zoom_point, (ret.cx, ret.cy)) > 24.0
                    and 45.0 <= math.dist(zoom_point, (target_x, target_y)) <= 235.0
                    and math.dist(zoom_point, PLAYER_SCREEN_CENTER) < math.dist((target_x, target_y), PLAYER_SCREEN_CENTER)
                )
                if try_zoom and not micro_probe_active:
                    # The ring may hide the fish completely. Try the settled
                    # location once before sweeping around the stale anchor.
                    zoom_probe_used = True
                    start_probe = False
                    ex, ey = zoom_point[0] - ret.cx, zoom_point[1] - ret.cy
                    dist = math.hypot(ex, ey)
                    cached_ocean = None
                    runtime.log(
                        f"海岸拉远补探 ({target_x:.0f},{target_y:.0f})→"
                        f"({zoom_point[0]:.0f},{zoom_point[1]:.0f})", detail=True,
                    )
                if start_probe and recenter_after_probe:
                    recenter_after_probe = False
                    start_probe = dist <= 12.0
                if start_probe or (
                    micro_probe_active and probe_anchor is not None and ret.state in ("miss", "red")
                ):
                    # Count actual empty rescans even after zoom sync. Give small
                    # bodies an extra observation in case the ring hid them.
                    if (
                        river and not target_is_gold and ret.state == "miss"
                        and on_target_miss_steps >= 1 and river_empty_scans >= 2
                        and (
                            river_empty_scans >= 3
                            or (target_source == "river_cv" and first_live_snap)
                            or (target_source == "ai_fish" and target_area >= 2200)
                        )
                    ):
                        cancel_reason = "on_target_miss"
                        runtime.log("河鱼重扫连续无鱼且微扫仍为虚线，提前取消。", detail=True)
                        break
                    # Reticle reached the candidate centroid yet stayed dashed (not solid).
                    # Perform a continuous 6-direction 360-deg absolute-coordinate hex micro-probe
                    # around `probe_anchor` (1.35x radius for large fish >= 450 px) so off-center
                    # fish heads are locked without bouncing back to centroid or tripping clamping.
                    if not micro_probe_active or probe_anchor is None:
                        micro_probe_active = True
                        probe_anchor = (float(target_x), float(target_y))
                        probe_scale = 1.35 if target_area >= 450 else 1.0
                        on_target_miss_steps = 1
                        probe_stuck_steps = 0
                    else:
                        on_target_miss_steps += 1
                    micro_offsets = (
                        _MICRO_SWEEP_OFFSETS_RIVER
                        if cancel_direction == "river"
                        else _MICRO_SWEEP_OFFSETS
                    )
                    if on_target_miss_steps > len(micro_offsets):
                        micro_probe_active = False
                        probe_anchor = None
                        probe_stuck_steps = 0
                        if strict:
                            if sea and probe_scans and not probe_matches:
                                cancel_reason = "target_lost"
                                runtime.log(
                                    f"微扫未重获鱼影，取消且不计入误检。"
                                    f" zoom_probe={int(zoom_probe_used)}, last=({target_x:.0f},{target_y:.0f}), "
                                    f"age={now_t - last_fish_at:.2f}s", detail=True,
                                )
                                break
                            if near_inner and probe_matches >= 2:
                                cancel_reason = "too_close"
                                break
                            cancel_reason = "on_target_miss"
                            runtime.log(
                                f"抛竿落点已环绕目标 {len(micro_offsets)} 方向微扫但虚线未变实线，判定并非真鱼影，取消抛竿继续巡逻"
                                f"（最佳 cov={best_ring_diag[0]:.2f}, tr={best_ring_diag[1]}, ib={best_ring_diag[2]}, 面积={target_area}）。",
                                detail=True,
                            )
                            break
                        if target_source is not None:
                            rejected_sources.append(target_source)
                        sweeping = True
                        target_x = None
                        target_y = None
                        target_area = 0
                        target_source = None
                        on_target_miss_steps = 0
                        continue
                    off_x, off_y = micro_offsets[on_target_miss_steps - 1]
                    probe_x = probe_anchor[0] + off_x * probe_scale
                    probe_y = probe_anchor[1] + off_y * probe_scale
                    if try_zoom and probe_scans >= 2 and not probe_matches:
                        # Spend one existing sweep step on the predicted point.
                        # Keep the original anchor and the six-step limit intact.
                        probe_x, probe_y = zoom_point
                        zoom_probe_used = True
                        cached_ocean = None
                        runtime.log(
                            f"海岸微扫拉远补探 step={on_target_miss_steps}, "
                            f"xy=({probe_x:.0f},{probe_y:.0f})", detail=True,
                        )
                    probe_dx_cap = 320
                    probe_dy_cap = 220
                    dx = int(max(-probe_dx_cap, min(probe_dx_cap, round((probe_x - ret.cx) * gain_x))))
                    dy = int(max(-probe_dy_cap, min(probe_dy_cap, round((probe_y - ret.cy) * gain_y))))
                else:
                    # Coarse-to-fine approach. Split the total below before sending it.
                    if dist > 140.0:
                        scale_boost = 0.96 if ret.state == "red" else 0.94
                        max_dx = 760
                        max_dy = 620 if river and live_fish_synced and gain_calibrated else 420
                        if (
                            sea
                            and aim_elapsed < 0.48
                            and math.hypot(target_x - PLAYER_SCREEN_CENTER[0], target_y - PLAYER_SCREEN_CENTER[1])
                            > math.hypot(ret.cx - PLAYER_SCREEN_CENTER[0], ret.cy - PLAYER_SCREEN_CENTER[1]) + 100.0
                        ):
                            # Avoid overshooting stale pre-zoom far coordinates on the first burst;
                            # the fish will shrink ~0.68x radially inward as the aim camera settles.
                            scale_boost = min(scale_boost, 0.82)
                            max_dx = min(max_dx, 640)
                    elif dist > 60.0:
                        scale_boost = 0.82
                        max_dx = 460
                        max_dy = 370 if river and live_fish_synced and gain_calibrated else 260
                    else:
                        scale_boost = 0.84 if gain_calibrated else 0.72
                        max_dx = 240
                        max_dy = 175
                    if not gain_calibrated:
                        scale_boost = min(scale_boost, 0.86)
                        max_dx = min(max_dx, 560)
                    dx = int(max(-max_dx, min(max_dx, round(ex * gain_x * scale_boost))))
                    # `_split_reticle_move` splits large deltas cleanly into <=480 / <=260 hardware events.
                    dy = int(max(-max_dy, min(max_dy, round(ey * gain_y * scale_boost))))
                    if dx == 0 and abs(ex) >= 5.0:
                        dx = 24 if ex > 0 else -24
                    if dy == 0 and abs(ey) >= 5.0:
                        dy = 24 if ey > 0 else -24

            prev_ret = ret
            prev_move = (dx, dy)
            if river or sea:
                move_pending = True
                if river and river_trace is not None:
                    river_trace[-1].update(move=[dx, dy], aim=[target_x, target_y], clamp=clamped_streak)
            move_chunks = _split_reticle_move(dx, dy, max_dy_chunk=260, max_dx_chunk=480)
            for c_idx, (step_dx, step_dy) in enumerate(move_chunks):
                relative_camera(runtime.controller, step_dx, step_dy)
                if c_idx + 1 < len(move_chunks):
                    runtime.sleep(0.015)
            if sea:
                runtime.sleep(0.052 if len(move_chunks) == 1 and not micro_probe_active else 0.067)
            else:
                runtime.sleep(0.067 if river and len(move_chunks) > 1 else 0.042)

        if runtime.stopped or (sea and last_frame is None):
            return AimResult("stopped", last_frame, drop_xy)

        cancelled_on_red = False
        if not hit_cast:
            if strict or abort_triggered:
                if cancel_reason is None:
                    runtime.log(
                        f"闭环瞄准超时未触发实线命中（最佳 cov={best_ring_diag[0]:.2f}, tr={best_ring_diag[1]}, ib={best_ring_diag[2]}），取消本次抛竿。",
                        detail=True,
                    )

                def _accept_cancel_pull_hit(r_cand: CastReticle | None) -> bool:
                    nonlocal target_source
                    if (
                        abort_triggered
                        or cancel_reason == "target_lost"
                        or r_cand is None
                        or r_cand.state != "hit"
                        or quality_policy == "gold_only"
                    ):
                        return False
                    near_target = (
                        target_x is not None
                        and target_y is not None
                        and math.hypot(r_cand.cx - target_x, r_cand.cy - target_y) <= 110.0
                    )
                    if (
                        track_coastal_target
                        or cancel_reason in ("out_of_range", "on_target_miss")
                        or target_is_gold
                    ) and not near_target:
                        return False
                    if cancel_reason == "on_target_miss":
                        if target_source is not None:
                            rejected_sources.append(target_source)
                        target_source = None
                    return True

                if last_ret is not None and last_ret.state == "red" and (
                    river or abort_triggered or cancel_reason in ("out_of_range", "too_close", "target_lost", "stuck_on_red", None)
                ):
                    cancelled_on_red = True
                    if river and river_trace:
                        river_trace[-1].update(pulls=0, lost_pulls=0, red=True)
                elif river and (
                    last_water_ret is None or last_frame is None or is_idle_hud(fishing_vision, last_frame)
                ):
                    # No confirmed cast to steer. Release in finally and keep
                    # the post-release line check even if the ring was occluded.
                    if river_trace:
                        river_trace[-1].update(pulls=0, lost_pulls=0, red=False)
                    runtime.log("未确认河鱼蓄力态，跳过回拉，松手后检查鱼线。", detail=True)
                # Drag reticle onto dry land (`red`) before release so unreachable casts cancel cleanly.
                # Pull both shoreward and back toward the player's feet so curved beaches & wading
                # positions reach dry land reliably within max cast radius.
                elif cancel_direction == "down":
                    down_dy = int(max(240, min(520, round(95.0 * gain_y))))
                    for _ in range(9):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy)
                        chunks = _split_reticle_move(0, down_dy, max_dy_chunk=260)
                        for c_idx, (cdx, cdy) in enumerate(chunks):
                            relative_camera(runtime.controller, cdx, cdy)
                            if c_idx + 1 < len(chunks):
                                runtime.sleep(0.02)
                        runtime.sleep(0.07)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = last_ret = _detect_reticle(chk)
                        if _accept_cancel_pull_hit(r_chk):
                            assert r_chk is not None
                            drop_xy = (r_chk.cx, r_chk.cy)
                            hit_ring_diag = (r_chk.coverage, r_chk.transitions, r_chk.inner_bright)
                            last_aim_frame = chk
                            hit_cast = True
                            runtime.log(
                                f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        if r_chk is not None and r_chk.state == "red":
                            last_red_frame = chk
                            last_red_xy = (r_chk.cx, r_chk.cy)
                            cancelled_on_red = True
                            break
                else:
                    land_dir = 1 if ocean_side == "left" else -1
                    # Progressive inland dry-sand waypoints clear of bottom-left chat and bottom-right tool HUD.
                    pull_center_x = 640
                    if cancel_direction == "river":
                        bank = river_cancel_bank(last_frame) if river_cancel_bank and last_frame is not None else None
                        # The bank sample is 105 px inland. Estimate the shifted
                        # feet 45 px from the water and cross outside the inner ring.
                        if bank is None or not 120 <= (bank[0] - 640) * land_dir <= 540:
                            bank = (640 + land_dir * 230, 345)
                        bank_x = bank[0]
                        pull_center_x = bank_x - land_dir * 60
                        dry_x = max(100, min(1180, bank_x + land_dir * 100))
                        land_waypoints = [(dry_x, 310), (dry_x, 250)]
                    elif sea:
                        land_waypoints = [
                            (640 + land_dir * 240, 420),
                            (640 + land_dir * 360, 540),
                            (640 + land_dir * 450, 350),
                            (640 + land_dir * 420, 615),
                        ]
                    else:
                        land_waypoints = [
                            (640 + land_dir * 220, 490),
                            (640 + land_dir * 360, 540),
                            (640 + land_dir * 450, 440),
                            (640 + land_dir * 420, 615),
                            (640 + land_dir * 220, 440),
                        ]
                    step_max_dx = int(max(480, min(960, round((175.0 if sea else 155.0) * gain_x))))
                    step_max_dy = int(max(260, min(520, round(115.0 * gain_y))))
                    if river:
                        step_max_dx = int(max(960, min(1920, round(390.0 * gain_x))))
                    r_hint = last_ret
                    pull_start = (r_hint.cx, r_hint.cy) if r_hint is not None else None
                    missing_pulls = 0
                    last_pull_xy = None
                    wp_idx = 0
                    forced_bypass_side: int | None = None
                    prev_cancel_xy: tuple[int, int] | None = None
                    stall_steps = 0
                    if river:
                        cancel_attempts = 5
                        blind_from = last_water_ret
                        if river_trace:
                            river_trace[-1].update(bank=bank, pull_center_x=pull_center_x, pull_path=[])
                    else:
                        cancel_attempts = 2 if (cancel_reason == "no_reticle" and last_water_ret is None) else 14
                    for attempt in range(cancel_attempts):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy)
                        if river:
                            # Cross above the player, never through the bottom HUD.
                            # Two pinned moves: peel away diagonally before crossing.
                            cx, cy = (r_hint.cx, r_hint.cy) if r_hint is not None else blind_from
                            pinned = prev_cancel_xy is not None and math.dist((cx, cy), prev_cancel_xy) < 10
                            stall_steps = stall_steps + 1 if pinned else 0
                            prev_cancel_xy = (cx, cy) if r_hint is not None else None
                            if stall_steps >= 2:
                                wp_idx = 1
                                stall_steps = 0
                                land_tx, land_ty = cx - land_dir * 65, 235
                            else:
                                land_tx, land_ty = land_waypoints[wp_idx]
                                if cy > 325 and (cx - pull_center_x) * land_dir < -95:
                                    # The approach point is still over water. Do
                                    # not keep aiming at it on every vertical step.
                                    if attempt >= 2 and r_hint is not None and r_hint.state == "miss":
                                        land_tx = bank_x
                                    else:
                                        land_tx = 640 + land_dir * max(0, (pull_center_x - 640) * land_dir - 125)
                            drag_dx = int(np.clip((land_tx - cx) * gain_x, -step_max_dx, step_max_dx))
                            drag_dy = int(np.clip((land_ty - cy) * gain_y, -180 if r_hint is not None else 0, 260))
                            if abs(drag_dx) < 35 and abs(drag_dy) < 35:
                                drag_dx = land_dir * 240
                        elif r_hint is not None:
                            if (
                                prev_cancel_xy is not None
                                and math.hypot(r_hint.cx - prev_cancel_xy[0], r_hint.cy - prev_cancel_xy[1]) < 8.0
                            ):
                                stall_steps += 1
                                if stall_steps >= 2:
                                    wp_idx = (wp_idx + 1) % len(land_waypoints)
                                    if forced_bypass_side is None:
                                        forced_bypass_side = -1 if r_hint.cy > 420 else 1
                                    else:
                                        forced_bypass_side = -forced_bypass_side
                                    stall_steps = 0
                            else:
                                stall_steps = 0
                            prev_cancel_xy = (r_hint.cx, r_hint.cy)
                            land_tx, land_ty = land_waypoints[wp_idx]
                            if math.hypot(land_tx - r_hint.cx, land_ty - r_hint.cy) < 38.0:
                                wp_idx = (wp_idx + 1) % len(land_waypoints)
                                land_tx, land_ty = land_waypoints[wp_idx]
                            if sea:
                                land_tx, land_ty = _coastal_pull_target(
                                    r_hint.cx,
                                    r_hint.cy,
                                    land_dir,
                                    (land_tx, land_ty),
                                    forced_vertical_side=forced_bypass_side,
                                    player_x=pull_center_x,
                                )
                            ex_l = land_tx - r_hint.cx
                            ey_l = land_ty - r_hint.cy
                            drag_dx = int(max(-step_max_dx, min(step_max_dx, round(ex_l * gain_x))))
                            drag_dy = int(max(-step_max_dy, min(step_max_dy, round(ey_l * gain_y))))
                            if abs(drag_dx) < 35 and abs(drag_dy) < 35:
                                drag_dx = land_dir * min(step_max_dx, max(240, int(round(65.0 * gain_x))))
                                drag_dy = 120 if wp_idx % 2 == 0 else -120
                        else:
                            prev_cancel_xy = None
                            stall_steps = 0
                            if attempt >= 4 and attempt % 2 == 0:
                                wp_idx = (wp_idx + 1) % len(land_waypoints)
                            _, land_ty = land_waypoints[wp_idx]
                            drag_dx = land_dir * int(max(360, min(720, round(90.0 * gain_x))))
                            drag_dy = int(max(-220, min(220, round((land_ty - 410) * 0.25 * gain_y))))
                        chunks = _split_reticle_move(drag_dx, drag_dy, max_dy_chunk=260, max_dx_chunk=480)
                        for c_idx, (cdx, cdy) in enumerate(chunks):
                            relative_camera(runtime.controller, cdx, cdy)
                            if c_idx + 1 < len(chunks):
                                runtime.sleep(0.02)
                        runtime.sleep(0.070 if sea else 0.065)
                        cancel_hint = (
                            (
                                int(round(r_hint.cx + drag_dx / max(gain_x, 1.0))),
                                int(round(r_hint.cy + drag_dy / max(gain_y, 1.0))),
                            )
                            if r_hint is not None
                            else None
                        )
                        if river:
                            blind_from = cancel_hint or (
                                round(blind_from[0] + drag_dx / gain_x),
                                round(blind_from[1] + drag_dy / gain_y),
                            )
                            cancel_hint = blind_from
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = last_ret = _detect_reticle(chk, cancel_hint, pulling=True)
                        if (sea or river) and r_chk is None:
                            missing_pulls += 1
                            # A white-to-red transition can hide the ring for one sample.
                            # Recheck in place before issuing another blind inland drag.
                            if (r_hint is not None or (river and attempt >= 1)) and missing_pulls <= 2 and not runtime.stopped:
                                runtime.sleep(0.070)
                                if runtime.stopped:
                                    return AimResult("stopped", last_frame, drop_xy)
                                chk = last_frame = runtime.capture()
                                r_chk = last_ret = _detect_reticle(chk, cancel_hint, pulling=True)
                        if r_chk is not None:
                            last_pull_xy = (r_chk.cx, r_chk.cy)
                        if river and river_trace:
                            river_trace[-1]["pull_path"].append(
                                [cancel_hint, [r_chk.state, r_chk.cx, r_chk.cy] if r_chk else None]
                            )
                        if river and (
                            chk is None or is_idle_hud(fishing_vision, chk)
                            or (r_hint is None and r_chk is None)
                        ):
                            break
                        r_hint = r_chk
                        if _accept_cancel_pull_hit(r_chk):
                            assert r_chk is not None
                            drop_xy = (r_chk.cx, r_chk.cy)
                            hit_ring_diag = (r_chk.coverage, r_chk.transitions, r_chk.inner_bright)
                            last_aim_frame = chk
                            hit_cast = True
                            runtime.log(
                                f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        if r_chk is not None and r_chk.state == "red":
                            last_red_frame = chk
                            last_red_xy = (r_chk.cx, r_chk.cy)
                            cancelled_on_red = True
                            break
                    if river and river_trace:
                        river_trace[-1].update(pulls=attempt + 1, lost_pulls=missing_pulls, red=cancelled_on_red)
                    if sea:
                        runtime.log(
                            f"海岸回拉 reason={cancel_reason}, side={ocean_side}, steps={attempt + 1}, "
                            f"lost={missing_pulls}, last={last_pull_xy}, red={cancelled_on_red}, "
                            f"gain=({gain_x:.2f},{gain_y:.2f}), start={pull_start}, "
                            f"probe_match={probe_matches}/{probe_scans}", detail=True,
                        )
                if not hit_cast and not cancelled_on_red and not (river and last_water_ret is None):
                    runtime.log("取消抛竿回拉未能确认干沙红圈，松手后将自动检查并收回误抛鱼线。", detail=True)
            else:
                # Stationary fallback: if sweep ended on dry land (`red`), nudge back onto water before release.
                chk = runtime.capture()
                last_frame = chk
                r_chk = _detect_reticle(chk)
                if r_chk is not None and r_chk.state == "hit":
                    hit_cast = True
                    drop_xy = (r_chk.cx, r_chk.cy)
                    hit_ring_diag = (r_chk.coverage, r_chk.transitions, r_chk.inner_bright)
                    last_aim_frame = chk
                elif r_chk is not None and r_chk.state == "red" and last_water_ret is not None:
                    last_red_frame = chk
                    last_red_xy = (r_chk.cx, r_chk.cy)
                    for _ in range(4):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy)
                        ex = last_water_ret[0] - r_chk.cx
                        ey = last_water_ret[1] - r_chk.cy
                        dx = int(max(-520, min(520, round(ex * gain_x))))
                        dy = int(max(-260, min(260, round(ey * gain_y))))
                        for sx, sy in _split_reticle_move(dx, dy):
                            relative_camera(runtime.controller, sx, sy)
                        runtime.sleep(0.07)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = _detect_reticle(chk)
                        if r_chk is None or r_chk.state in ("hit", "miss"):
                            if r_chk is not None:
                                drop_xy = (r_chk.cx, r_chk.cy)
                                if r_chk.state == "hit":
                                    hit_cast = True
                                    hit_ring_diag = (r_chk.coverage, r_chk.transitions, r_chk.inner_bright)
                                    last_aim_frame = chk
                                elif r_chk.state == "miss":
                                    last_miss_frame = chk
                                    last_miss_xy = (r_chk.cx, r_chk.cy)
                            break
                        if r_chk.state == "red":
                            last_red_frame = chk
                            last_red_xy = (r_chk.cx, r_chk.cy)
    finally:
        set_left_hold(adapter, False, allow_background=False)

    if runtime.stopped:
        return AimResult("stopped", last_frame, drop_xy)

    if not hit_cast and (strict or abort_triggered):
        # Wait for cancel settle (short when released on red land; ~1.05s when released over
        # water so any accidental cast bobber finishes flying and can accept a retract click).
        no_water_no_reticle = cancel_reason == "no_reticle" and last_water_ret is None
        settle_wait = 0.55 if cancelled_on_red else (0.85 if no_water_no_reticle else 1.05)
        river_check = river and not cancelled_on_red and last_water_ret is not None
        released_at = task_time.monotonic()
        settle_deadline = released_at + (1.40 if river_check else settle_wait)
        active_frames = 0
        chk = last_frame
        while task_time.monotonic() < settle_deadline and not runtime.stopped:
            runtime.sleep(0.10 if river_check else 0.15)
            chk = runtime.capture()
            if chk is not None and is_idle_hud(fishing_vision, chk):
                break
            if river_check:
                # A hidden Tab during the release animation is not proof of a
                # cast. Require two fresh active samples and allow for flight.
                has_rod = getattr(fishing_vision, "rod_action_ready", False)
                water_release = last_ret is not None and last_ret.state in ("miss", "hit")
                active = (has_rod or water_release) and is_cast_line_active(fishing_vision, chk)
                active_frames = active_frames + 1 if active else 0
                if active_frames >= 2 and task_time.monotonic() - released_at >= (0.85 if has_rod else 1.05):
                    retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=1.5, retries=1)
                    if not runtime.stopped:
                        chk = runtime.capture()
                    break
        if runtime.stopped or (sea and chk is None):
            return AimResult("stopped", chk, drop_xy)
        if not river_check and not cancelled_on_red and (not no_water_no_reticle or river):
            if getattr(fishing_vision, "rod_action_ready", False):
                chk = retract_if_line_still_active(runtime, adapter, fishing_vision, chk)
            elif (
                last_ret is not None
                and last_ret.state in ("hit", "miss")
                and fishing_vision.tool_tab_ready
                and not is_idle_hud(fishing_vision, chk)
            ):
                # With only the Tab template, require a visible water ring just before release.
                retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=2.6, retries=2)
                chk = runtime.capture()
        final_ring_diag = hit_ring_diag or (best_ring_diag if best_ring_diag[0] > 0.0 else None)
        return AimResult(
            "cancelled",
            chk,
            drop_xy,
            cancel_reason=cancel_reason or "timeout",
            cancel_no_red=river and not cancelled_on_red,
            target_source=target_source,
            rejected_sources=tuple(rejected_sources),
            aim_frame=last_aim_frame,
            ring_diag=final_ring_diag,
            miss_frame=last_miss_frame,
            miss_xy=last_miss_xy,
            red_frame=last_red_frame,
            red_xy=last_red_xy,
            target_box=target_box,
            target_conf=target_conf,
            target_is_gold=target_is_gold,
        )

    final_ring_diag = hit_ring_diag or (best_ring_diag if best_ring_diag[0] > 0.0 else None)
    return AimResult(
        "hit_cast" if hit_cast else "fallback_cast",
        last_frame,
        drop_xy,
        cancel_reason=None,
        target_source=target_source,
        rejected_sources=tuple(rejected_sources),
        aim_frame=last_aim_frame,
        ring_diag=final_ring_diag,
        miss_frame=last_miss_frame,
        miss_xy=last_miss_xy,
        red_frame=last_red_frame,
        red_xy=last_red_xy,
        target_box=target_box,
        target_conf=target_conf,
        target_is_gold=target_is_gold,
    )

