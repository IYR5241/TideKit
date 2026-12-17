"""Top-down inner-ring patrol & single-click auto-fishing for 《星布谷地》 river farms.

Workflow tailored to the 8-pool square river fishing farm:
1. Startup & camera lock (`自动切竿与最俯视视角`):
   - Dismisses blocking popups, equips the fishing rod (`Tab`), verifies hunger (`[Z]`),
     locks third-person camera pitch to top-down view, and detects/acquires `water_side`
     (`"left"` for clockwise inner-ring loop, `"right"` for counter-clockwise loop).
2. Inner-ring 2D contour patrol (`沿内圈草道持续绕圈`):
   - Follows `plan_river_ring_contour` at `bank_offset_px ~ 52 px` inland from the water
     drop-off, gliding smoothly down the 1-tile grass lane between the water edge and the
     side trees, walking straight across the roots of all 8 outer 1-tile divider bridges,
     and arcing cleanly around all 4 beveled corners.
3. Multi-fish spot clearing (`停步清完当前视野可命中河鱼`):
   - When a castable river fish or minnow school is confirmed, stops walking, pivots the
     character's body in-place toward the pool without disturbing camera yaw, and uses
     `aim_and_cast_reticle` to lock a solid hit ring onto each reachable fish in turn.
4. River single-click reel (`河鱼咬钩单次短按左键收竿`):
   - Unlike sea fish, river fish require NO continuous pulling or red-line tension control.
     Upon detecting `bite_icon.png`, performs ONE crisp short Left Mouse click (`0.06s`),
     keeps LMB released throughout the landing animation, buffers the left-HUD catch toast
     for species/rarity OCR (or dismisses new-species/radiant dialogue), and immediately
     proceeds to the next reachable fish or resumes patrolling.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time as wall_time

import cv2
import numpy as np
from maa.custom_action import CustomAction

from tidekit.vision.claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    maybe_claim_hud_footprints,
)
from tidekit.core.client_config import parse_custom_param
from tidekit.coastal.vision import (
    CoastalVision,
    FishShadow,
    aim_and_cast_reticle,
    confirm_rain_fish,
    detect_runtime_reticle,
    normalize_fish_target_quality,
    select_fish_shadows,
)
from tidekit.vision.dialogue import DialogueDetector
from tidekit.core.runtime import Runtime
from tidekit.core.fishing_stats import FishingSessionTracker
from tidekit.core.fishing_stop import (
    FishingStopController,
    format_stop_reason_tag,
    parse_fishing_stop_policy,
)
from tidekit.vision.fishing_vision import (
    BAG_FULL_KEYWORDS,
    BiteHit,
    CENTER_TOAST_ROI,
    COOP_VITALITY_KEYWORDS,
    FishingVision,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    REJECT_CAST_KEYWORDS,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    ensure_fishing_stamina,
    finish_catch_dialogue,
    format_harvest_summary,
    has_fishing_social_popup,
    inspect_catch_toast_rarity,
    is_cast_line_active,
    is_idle_hud,
    is_map_overlay_frame,
    make_idle_hud_ready_fn,
    make_pre_eat_dismiss_fn,
    make_pre_eat_ready_fn,
    recognize_catch_info,
    retract_cast_and_wait,
    retract_if_line_still_active,
    score_catch_toast_frame,
    select_catch_toast_frames,
    set_left_hold,
)
from tidekit.vision.food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat
from tidekit.core.game_keys import Binding
from tidekit.core.game_view import DisplayProfile
from tidekit.navigation.controller import ForegroundInput, relative_camera
from tidekit.core.network_recovery import NetworkReconnectGuard
from tidekit.core.registration import agent_action
from tidekit.river.profiles import EVENING_SNOW_NAMES, SNOW_GROUND_NAMES, RiverEnvironment, RiverProfile
from tidekit.river.vision import (
    RIVER_FISH_MAX_Y,
    RIVER_PLAYER_FEET,
    RiverAdaptiveTracker,
    RiverRingPlan,
    detect_river_fish,
    detect_river_water_side,
    has_near_side_waterfall,
    is_facing_river_wall,
    night_snow_bridge_tip,
    night_snow_land,
    plan_river_ring_contour,
    river_snow_land,
    river_scene_motion,
    segment_river_water,
    segment_river_water_and_island,
    snow_light_changed,
    snow_pool_bodies,
)
from tidekit.core.task_control import active_clock, task_time


_VK_LSHIFT = 160
_LSHIFT_BINDING = Binding("key", _VK_LSHIFT)
_MAX_CASTS_PER_STOP = 8
_RIVER_SINGLE_CLICK_S = 0.085
_RIVER_MIN_CATCH_NO_TOAST_S = 3.4
_LIVE_DEBUG_DIR = Path(__file__).resolve().parents[2] / "debug" / "river_live"


class _RiverLiveTelemetry:
    """Zero-overhead opt-in telemetry & annotated frame ring buffer (active only when `ACTIVE.flag` exists)."""

    def __init__(self) -> None:
        self._flag_path = _LIVE_DEBUG_DIR / "ACTIVE.flag"
        self.enabled = self._flag_path.is_file()
        self._last_flag_chk_at = wall_time.monotonic()
        self._snap_idx = 0
        self._sample_idx: Counter[str] = Counter()
        self._last_patrol_log_at = 0.0
        self._last_patrol_snap_at = 0.0

    def _is_active(self) -> bool:
        now_w = wall_time.monotonic()
        if (now_w - self._last_flag_chk_at) >= 5.0:
            self._last_flag_chk_at = now_w
            self.enabled = self._flag_path.is_file()
        return self.enabled

    def emit(self, event: str, **data) -> None:
        if not self._is_active():
            return
        try:
            _LIVE_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            rec = {"ts": round(wall_time.time(), 3), "event": event, **data}
            with (_LIVE_DEBUG_DIR / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    def sample(self, tag: str, img: np.ndarray | None, slots: int = 8) -> None:
        """Keep unannotated image evidence separate from the short patrol ring."""
        if not self._is_active() or img is None or not img.size:
            return
        try:
            slot = self._sample_idx[tag] % slots
            self._sample_idx[tag] += 1
            path = _LIVE_DEBUG_DIR / f"{tag}_{slot:02d}.png"
            if cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                self.emit("sample", tag=tag, file=path.name)
        except (OSError, cv2.error):
            pass

    def save_frame(
        self,
        tag: str,
        frame: np.ndarray | None,
        *,
        water_mask: np.ndarray | None = None,
        plan: RiverRingPlan | None = None,
        fishes: list[FishShadow] | None = None,
        extra_text: str = "",
    ) -> None:
        if not self._is_active() or frame is None or getattr(frame, "ndim", 0) != 3:
            return
        try:
            _LIVE_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            vis = frame.copy()
            if water_mask is not None and water_mask.shape[:2] == vis.shape[:2]:
                wm = water_mask > 0
                vis[wm] = (
                    vis[wm].astype(np.float32) * 0.72
                    + np.array([230, 180, 0], dtype=np.float32) * 0.28
                ).astype(np.uint8)
            if fishes:
                for idx_f, f in enumerate(fishes[:6]):
                    bx, by, bw, bh = f.box
                    col = (0, 215, 255) if f.is_gold else ((0, 255, 0) if idx_f == 0 else (255, 200, 0))
                    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), col, 2)
                    cv2.circle(vis, (int(round(f.cx)), int(round(f.cy))), 4, col, -1)
            if plan is not None:
                p0 = (int(round(RIVER_PLAYER_FEET[0])), int(round(RIVER_PLAYER_FEET[1])))
                p1 = (int(round(plan.target_xy[0])), int(round(plan.target_xy[1])))
                cv2.circle(vis, p0, 7, (255, 255, 255), -1)
                cv2.arrowedLine(vis, p0, p1, (0, 80, 255), 3, tipLength=0.25)
            small = cv2.resize(vis, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(small, (0, 0), (640, 32), (0, 0, 0), -1)
            hdr = f"[{self._snap_idx:03d}] {tag} {extra_text}"[:82]
            cv2.putText(small, hdr, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 1)
            slot = self._snap_idx % 30
            self._snap_idx += 1
            cv2.imwrite(str(_LIVE_DEBUG_DIR / f"snap_{slot:02d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            cv2.imwrite(str(_LIVE_DEBUG_DIR / "latest.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        except Exception:
            pass

    def maybe_patrol_tick(
        self,
        now: float,
        frame: np.ndarray | None,
        water_mask: np.ndarray | None,
        plan: RiverRingPlan | None,
        fishes: list[FishShadow] | None,
        *,
        walking: bool,
        stall_ticks: int,
    ) -> None:
        if not self._is_active():
            return
        if (now - self._last_patrol_log_at) >= 1.0:
            self._last_patrol_log_at = now
            self.emit(
                "patrol_tick",
                walking=walking,
                stall_ticks=stall_ticks,
                side=plan.water_side if plan else None,
                brg=round(plan.bearing_deg, 1) if plan else None,
                prv=round(plan.preview_bearing_deg, 1) if plan else None,
                d_water=round(plan.player_water_dist_px, 1) if plan else None,
                w_ratio=round(plan.water_ratio, 3) if plan else 0.0,
                fish_cnt=len(fishes) if fishes else 0,
            )
        if (now - self._last_patrol_snap_at) >= 2.0:
            self._last_patrol_snap_at = now
            info = (
                f"side={plan.water_side} brg={plan.bearing_deg:+.1f} d={plan.player_water_dist_px:.0f} w={plan.water_ratio:.2f} f={len(fishes or ())}"
                if plan is not None
                else f"NO_PLAN f={len(fishes or ())}"
            )
            self.save_frame("patrol", frame, water_mask=water_mask, plan=plan, fishes=fishes, extra_text=info)


@dataclass(frozen=True)
class RiverReelResult:
    """Outcome of a single-click river fish landing sequence."""

    outcome: str  # "caught" | "new_catch" | "miss" | "timeout" | "network_recovered" | "network_failed" | "stopped"
    dialogue_frame: np.ndarray | None = None
    catch_toast_frames: tuple[np.ndarray, ...] = ()
    toast_detected: bool = False
    toast_confirmed: bool = False


def _safe_release_binding(adapter: ForegroundInput, bind: Binding) -> None:
    release_key = getattr(adapter, "release_key", None)
    code = getattr(bind, "code", None)
    if getattr(bind, "kind", "") == "key" and code is not None and callable(release_key):
        release_key(code)
        return
    adapter._up(bind)


def _safe_is_sprinting(frame: np.ndarray | None) -> bool:
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    from tidekit.navigation.beacon_nav import SPRINT_GLOW_ROI, _is_sprinting

    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame))


def _scene_thumb(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)


def _side_thumb_motion_diff(cur_thumb: np.ndarray | None, ref_thumb: np.ndarray | None) -> float | None:
    """Measure motion on outer mid-height strips (`18x32`), ignoring NPC & top waterfalls."""
    if cur_thumb is None or ref_thumb is None:
        return None
    if cur_thumb.shape != ref_thumb.shape or cur_thumb.shape[0] < 16 or cur_thumb.shape[1] < 32:
        return float(np.mean(np.abs(cur_thumb - ref_thumb)))
    left_band = float(np.mean(np.abs(cur_thumb[4:16, :9] - ref_thumb[4:16, :9])))
    right_band = float(np.mean(np.abs(cur_thumb[4:16, 23:] - ref_thumb[4:16, 23:])))
    return min(left_band, right_band)


def _side_water_strip_ratio(
    water_mask: np.ndarray | None,
    water_side: str,
) -> tuple[float, float]:
    """Return `(water_side_frac, inland_side_frac)` in the front-adjacent 220px strips beside the player.

    At a 1-tile river T-junction or corner cliff, the vertical cliff wall makes `player_water_dist_px`
    read ~90-105 px even while the river fills 35-55% of the adjacent `water_side` strip (`x=640..860`
    or `420..640`, `y=220..500`). By contrast, when wedged deep inland behind a fruit tree trunk,
    `water_side_frac` stays low (< 0.16) and `player_water_dist_px > 105 px`.
    """
    if water_mask is None or water_mask.size == 0 or water_side not in ("left", "right"):
        return (0.0, 0.0)
    h, w = water_mask.shape[:2]
    y0, y1 = int(h * 0.305), int(h * 0.805)  # ~220..580 at 720p (catches diagonal 1-tile bridges too!)
    cx = w // 2
    span = max(32, int(w * 0.195))  # ~250 px at 1280w
    left_strip = water_mask[y0:y1, max(0, cx - span) : cx]
    right_strip = water_mask[y0:y1, cx : min(w, cx + span)]
    l_frac = float(np.mean(left_strip > 0)) if left_strip.size else 0.0
    r_frac = float(np.mean(right_strip > 0)) if right_strip.size else 0.0
    return (l_frac, r_frac) if water_side == "left" else (r_frac, l_frac)


def _inland_lower_water_ratio(water_mask: np.ndarray | None, water_side: str) -> float:
    """Detect water in the lower-inland quadrant (`y 64%..94%`, `25%` width past center).

    On a normal inner-island bank this region is 100% solid central grass (`~0.00`), whereas
    stepping onto a 45-deg diagonal 1-tile divider bridge exposes the rear pool right beside
    player heels (`~0.40..0.65`), enabling instant proactive back-off before reaching the outer rim.
    """
    if water_mask is None or water_mask.size == 0 or water_side not in ("left", "right"):
        return 0.0
    h, w = water_mask.shape[:2]
    y0, y1 = int(h * 0.64), int(h * 0.94)
    cx = w // 2
    span = max(32, int(w * 0.25))
    roi = (
        water_mask[y0:y1, cx : min(w, cx + span)]
        if water_side == "left"
        else water_mask[y0:y1, max(0, cx - span) : cx]
    )
    return float(np.mean(roi > 0)) if roi.size else 0.0


def _is_river_bank_corner(
    water_mask: np.ndarray, plan: RiverRingPlan | None, inland_low: float,
) -> bool:
    # A convex bank can fill both *front* strips. Require an uninterrupted
    # water barrier across W, dry inland heels and two agreeing inland bearings.
    if plan is None or inland_low >= 0.08 or plan.dist_to_lane_px > 65.0:
        return False
    sign = 1 if plan.water_side == "left" else -1
    if (
        plan.bearing_deg * sign < 42.0 or plan.preview_bearing_deg * sign < 32.0
        or plan.ahead_corridor_water_ratio < 0.45 or plan.player_water_dist_px > 85.0
    ):
        return False
    h, w = water_mask.shape[:2]
    band = water_mask[h // 3 : h * 41 // 100, w * 45 // 100 : w * 55 // 100]
    return bool(band.size and np.min(np.mean(band > 0, axis=0)) >= 0.70)


def _ready_river_targets(fishes: list[FishShadow]) -> list[FishShadow]:
    # Preserve quality order within reachable targets. A deferred diagonal
    # must not hide a second fish that is already broadside.
    ready = []
    for fish in fishes:
        reach = _river_cast_reach_ratio(fish.cx, fish.cy)
        if not 155.0 <= fish.cy <= 525.0 or (fish.cy < 295.0 and reach >= 0.85):
            continue
        # Keep the bank-lip approach for broadside fish, defer stretched diagonals.
        if reach <= (0.94 if 320.0 <= fish.cy <= 430.0 else 0.90):
            ready.append(fish)
    return ready


def _classify_stall_escape_side(
    water_mask: np.ndarray | None,
    water_side: str,
    d_water_px: float,
) -> tuple[str, float]:
    """Decide whether a stall should sidestep `'inland'` (open grass) or `'water'` (back to 1-tile lane).

    Returns `(escape_side, water_side_strip_frac)`:
    - If ZERO water is beside the player on either strip (`w_frac < 0.08` and `inl_frac < 0.08`), we are
      already inland near the central forest -> ALWAYS escape toward `'water'`, never deeper inland!
    - If water is genuinely beside the player (`w_frac >= 0.14` or `w_frac + inl_frac >= 0.24` or
      `d_water_px < 72` with `w_frac >= 0.06`), bypass `'inland'` clear of the bank/cliff/NPC.
    """
    w_frac, inl_frac = _side_water_strip_ratio(water_mask, water_side)
    if w_frac < 0.08 and inl_frac < 0.08:
        return ("water", w_frac)
    if w_frac >= 0.14 or (w_frac + inl_frac) >= 0.24 or (d_water_px < 72.0 and w_frac >= 0.06):
        return ("inland", w_frac)
    if d_water_px > 95.0:
        return ("water", w_frac)
    return ("inland" if w_frac >= 0.10 else "water", w_frac)


def _open_inland_corner(
    frame: np.ndarray, water: np.ndarray, side: str, *, snow_ground: bool = False,
    warm_snow: bool = False, dim_snow: bool = False,
) -> bool:
    """Look beyond the dry strip at a raised bank, with water on the left."""
    wet = cv2.resize(water, (160, 90), interpolation=cv2.INTER_NEAREST)
    scene = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    if side == "right":
        wet, scene = wet[:, ::-1], scene[:, ::-1]
    # Require a real pool beyond the wall and a dry, grassy exit by the feet.
    if np.mean(wet[40:70, 6:46] > 0) < 0.25 or np.mean(wet[39:62, 92:119] > 0) > 0.04:
        return False
    exit_hsv = cv2.cvtColor(scene[39:62, 92:119], cv2.COLOR_BGR2HSV)
    grass = (river_snow_land(exit_hsv, warm=warm_snow, dim=dim_snow) if snow_ground
             else cv2.inRange(exit_hsv, (31, 68, 72), (61, 255, 255)))
    if np.mean(grass > 0) < 0.62:
        return False
    b, g, r = cv2.split(scene[31:58, 28:75].astype(np.int16))
    wall = (r > g + 5) & (r > b + 14) & (r > 55)
    return bool(np.count_nonzero(wall.sum(axis=0) >= 2) >= 13)


def _has_river_divider(water_mask: np.ndarray) -> bool:
    """Require a dry lane flanked by broad water on the same rows, including above the sprite."""
    h, w = water_mask.shape[:2]
    # The segmenter masks the player at y=322..468. Never infer a bridge from that hole alone.
    rows = np.arange(232, 425, 8)
    offsets = np.arange(-180, 181, 8)
    for slope in (0.0, -0.4, 0.4, -0.8, 0.8):
        axis = 640 + (rows - 425) * slope
        xs = ((axis[:, None] + offsets) * w / 1280).astype(int)
        wet = water_mask[(rows * h // 720)[:, None], xs] > 0
        dry = wet[:, 20:26].mean(axis=1) <= 0.16
        paired = dry & (wet[:, :13].mean(axis=1) >= 0.55) & (wet[:, -13:].mean(axis=1) >= 0.55)
        if dry[:12].mean() >= 0.75 and paired[:12].sum() >= 6 and paired[12:].sum() >= 6:
            return True
    return False


def _river_fork_ahead(water_mask: np.ndarray, plan: RiverRingPlan | None) -> bool:
    """A dry gap between the near pool and water beyond a divider or pillar."""
    if plan is None or abs(plan.bearing_deg) > 42 or plan.ahead_corridor_water_ratio >= 0.30:
        return False
    h, w = water_mask.shape[:2]
    view = water_mask if plan.water_side == "left" else water_mask[:, ::-1]
    # Look past the player silhouette, with the far strip closer to centre.
    far = view[h // 8 : h // 5, w * 40 // 100 : w // 2]
    gap = view[h // 4 : h * 32 // 100, w // 3 : w * 47 // 100]
    pool = view[h // 2 : h * 62 // 100, w // 5 : w * 32 // 100]
    return bool(np.mean(far > 0) >= 0.15 and np.mean(gap > 0) < 0.08 and np.mean(pool > 0) > 0.50)


def _bridge_exit_bearing(plan: RiverRingPlan) -> float:
    # Pure pursuit after backing up includes a large lateral correction. First
    # follow the local tangent so the next W step doesn't retrace the fork.
    bearing = plan.bearing_deg
    outward = 1 if plan.water_side == "right" else -1
    if plan.arc_ahead_px < 110.0 or not 0 < bearing * outward < 100.0:
        return bearing
    tx = plan.target_xy[0] - plan.nearest_xy[0]
    ty = plan.nearest_xy[1] - plan.target_xy[1]
    tangent = math.degrees(math.atan2(tx, ty))
    if abs(tangent) >= 65.0 or math.hypot(tx, ty) < 90.0:
        return bearing
    return tangent + max(-10.0, min(10.0, bearing - tangent))


def _river_ring_steer_step(
    plan: RiverRingPlan,
    last_bearing_deg: float,
    *,
    bank_offset_px: float = 46.0,
    currently_walking: bool = True,
    water_side_strip_frac: float = 0.0,
    bridge_guard: bool = False,
    fork_ahead: bool = False,
) -> tuple[bool, int, float]:
    """Compute `(need_pivot, camera_dx, effective_bearing_deg)` from `RiverRingPlan`.

    Uses entry/exit pivot hysteresis (`enter > 44 deg`, `exit <= 26 deg`) so 90-deg corners
    and post-bridge realignments finish turning in place before re-pressing `W`, and pulls
    true inland drift (> bank_offset + 28 px while water isn't immediately adjacent) back
    into the 1-tile lane clear of side trees without steering into protruding T-junction cliffs.
    """
    inland_sign = 1.0 if plan.water_side == "left" else -1.0
    d_water = float(plan.player_water_dist_px)
    guard_exit = (
        (bridge_guard or fork_ahead) and water_side_strip_frac >= 0.14
        and d_water <= bank_offset_px + 18.0 and plan.ahead_corridor_water_ratio < 0.25
    )
    b = _bridge_exit_bearing(plan) if guard_exit else float(plan.bearing_deg)

    # Proactive lake-corner turn-in: when the far lookahead (`preview_bearing_deg`, ~312px ahead)
    # curves INLAND around an upcoming 90-deg beveled corner while we're still cruising along the
    # straight bank (`abs(b) < 38`), blend preview bearing early so we glide around the corner
    # instead of slamming into the drop-off edge and pausing to pivot in place!
    preview_b = float(plan.preview_bearing_deg)
    if (preview_b * inland_sign) >= 18.0 and abs(b) < 38.0 and (b * inland_sign) >= -8.0:
        b = 0.52 * b + 0.48 * preview_b

    if d_water < 28.0:
        # Gently bias away from water drop-off
        b += inland_sign * min(10.0, (28.0 - d_water) * 0.45)
    elif not guard_exit and d_water > (bank_offset_px + 18.0) and abs(b) < 50.0 and water_side_strip_frac < 0.24:
        # Pull inland drift back into the 1-tile lane promptly BEFORE reaching the central fruit trees,
        # without steering into protruding cliff banks when water is already adjacent.
        # When currently stopped and already aligned (`abs(b) <= 22`), cap the pull so we NEVER
        # cross the 26-deg stationary pivot gate and oscillate in place instead of walking forward!
        pull = min(18.0, (d_water - (bank_offset_px + 18.0)) * 0.40)
        b_next = b - inland_sign * pull
        if (not currently_walking) and abs(b) <= 22.0 and abs(b_next) > 24.0:
            b = math.copysign(24.0, b_next)
        else:
            b = b_next

    # Convex inner-ring protection: ONLY clamp outward turns toward a 1-tile divider bridge
    # when we are ACTUALLY walking right beside the moat bank (`water_side_strip_frac >= 0.14`,
    # `d_water <= bank_offset_px + 20`, and `0 < outward_deg <= 75`).
    # Once drifted inland (`d_water > bank_offset_px + 20`), NEVER throttle returning to the shore!
    outward_deg = -b * inland_sign
    if (
        water_side_strip_frac >= 0.14
        and d_water <= (bank_offset_px + 20.0)
        and 0.0 < outward_deg <= 75.0
    ):
        b = -inland_sign * min(outward_deg, 6.0)

    if (
        abs(b) > 44.0
        or ((not currently_walking) and abs(b) > 26.0)
        or (plan.ahead_corridor_water_ratio >= 0.45 and abs(b) > 32.0)
    ):
        dx = int(max(-195, min(195, round(b * 3.2))))
        if abs(dx) < 14:
            dx = 16 if b > 0 else -16
        return (True, dx, b)
    if abs(b) <= 4.5:
        return (False, 0, b)

    prev = float(last_bearing_deg)
    if prev * b < 0.0 and abs(prev) < 32.0:
        gain = 2.1
        cap = 145
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain = 3.6
        cap = 190
    else:
        gain = 2.8
        cap = 160
    dx = int(max(-cap, min(cap, round(b * gain))))
    return (False, dx if abs(dx) >= 10 else 0, b)


def _river_cast_reach_ratio(cx: float, cy: float) -> float:
    """Perspective-corrected normalized 6m rod cast distance around player feet (<= 1.04 reachable).

    Measured from 672 real hit casts at 1280x720 top-down view: horizontal across-river 6-tile
    reach spans ~478 px (`y >= 340`) and tapers to ~352 px toward the top of the screen (`y ~ 150`).
    """
    rx = 478.0 if cy >= 340.0 else max(352.0, 478.0 - (340.0 - cy) * 0.65)
    ry = 285.0 if cy < RIVER_PLAYER_FEET[1] else 185.0
    return math.hypot((cx - RIVER_PLAYER_FEET[0]) / rx, (cy - RIVER_PLAYER_FEET[1]) / ry)


class _SnowBankVision(CoastalVision):
    """Snow-only pre-release check and cancellation pull. Reset on every hold."""

    def begin_cast(self, target, facing, side, quality, *, warm_snow=False, dim_snow=False, night_snow=False):
        self.night_snow = night_snow
        self.night_first = night_snow and not target.is_gold and quality != "gold_only"
        self.warm_snow = warm_snow
        self.dim_snow = dim_snow
        self.initial = None
        self.edge_body = None
        self.rechecked = False
        self.hold_at = task_time.monotonic()
        self.outward = 1 if side == "right" else -1
        if target.is_gold or quality == "gold_only":
            return target
        # A lateral hold pulls rear fish upward. Shift only the association
        # prior, never the patrol position, rejection point or measured drop.
        if (target.source == "ai_fish" and facing in ("left", "right")
                and target.cy >= 440 and abs(target.cx-640) >= 190):
            dy = min(86, round((target.cy-390) * .78))
            bx, by, bw, bh = target.box
            target = replace(target, cy=target.cy-dy, box=(bx, by-dy, bw, bh))
        # A strong snow-pool CV silhouette can seed the same bounded first
        # zoom scan as AI. Weak CV and gold-priority casts keep the full scan.
        snow_cv_sync = (
            target.source == "river_cv" and target.peak_contrast >= 36 and target.area_px >= 140
        )
        if quality == "all" and (target.source == "ai_fish" or snow_cv_sync
                                 or (night_snow and target.source == "river_cv")):
            # The local zoom detector measures an absolute green drop, unlike
            # the patrol score which may reflect a percentage on dark water.
            self.initial = target
        return target

    def _first_lock(self, bgr, ret):
        # An unsynchronised spawn ring is sometimes already solid while
        # the fish is still at the edge. Do not steer from patrol pixels.
        bodies = snow_pool_bodies(bgr, (ret.cx, ret.cy), warm=self.warm_snow, dim=self.dim_snow)
        if not bodies:
            if not self.rechecked:
                self.rechecked = True
                return None  # Request just one fresh observation during the pan.
            return ret
        f = bodies[0]
        gap = math.hypot(f.cx-ret.cx, f.cy-ret.cy)
        if len(bodies) > 1:
            # Bodies are sorted by distance to this ring. Keep a solid hit
            # unless one clear neighbour also fits the camera's zoom shift.
            if not self.night_snow or not 40 <= gap <= 82:
                return ret
            second = bodies[1]
            shift = min(155., max(0., (self.initial.cx-640)*self.outward*.40))
            if (math.hypot(second.cx-ret.cx, second.cy-ret.cy) < gap + 18
                    or math.hypot(self.initial.cx-self.outward*shift-f.cx, self.initial.cy-f.cy) > 82):
                return ret
        elif not (49 if self.night_snow else 62) < gap <= 105:
            return ret
        if (f.area_px >= 150
                and f.peak_contrast >= (8 if self.night_snow else 26)
                and 190 <= f.cy <= 510 and 255 <= f.cx <= 1025
                and (f.cx-640)*self.outward <= 385
                and -90 <= (self.initial.cx-f.cx)*self.outward <= 270
                and abs(f.cy-self.initial.cy) <= 135):
            x, y = round(f.cx), round(f.cy)
            hsv = cv2.cvtColor(bgr[y-48:y+49, x-48:x+49], cv2.COLOR_BGR2HSV)
            if self.dim_snow:
                water = cv2.inRange(hsv, (16, 32, 19), (119, 240, 146))
                water[river_snow_land(hsv, warm=True, dim=True) > 0] = 0
            elif self.warm_snow:
                water = cv2.inRange(hsv, (26, 46, 35), (95, 240, 184))
                water[river_snow_land(hsv, warm=True) > 0] = 0
            else:
                water = cv2.inRange(hsv, (45, 55, 35), (95, 240, 193))
            if np.mean(water > 0) < .68:
                return ret
            # Pass this frame's body to the ordinary zoom servo. The next
            # release must still be a real solid ring after the correction.
            self.edge_body = f
            return replace(ret, state="miss")
        return ret

    def detect_cast_reticle(self, bgr, *, hint_xy=None, vertical_scale=1., local_only=False, river_cancel=False):
        original = super().detect_cast_reticle(
            bgr, hint_xy=hint_xy, vertical_scale=vertical_scale,
            local_only=local_only, river_cancel=river_cancel,
        )
        self.edge_body = None
        if (self.night_first and not river_cancel and not local_only and original is not None
                and original.state == "hit" and task_time.monotonic() - self.hold_at <= .78):
            # A solid spawn ring can be transient during zoom. Request one
            # new frame, never promote a dashed ring or move on stale pixels.
            self.night_first = False
            self.rechecked = True
            return None
        if (not river_cancel and not local_only and self.initial is not None
                and .40 <= task_time.monotonic() - self.hold_at <= 1.35
                and original is not None and original.state == "hit"):
            return self._first_lock(bgr, original)
        if (not river_cancel or local_only or hint_xy is None
                or (original is not None and original.state != "miss")):
            return original
        hx, hy = map(int, hint_xy)
        h, w = bgr.shape[:2]
        if not (60 <= hx < w-60 and 125 <= hy < h-155):
            return original
        x0, y0 = max(0, hx-144), max(0, hy-120)
        patch = bgr[y0:hy+120, x0:hx+144]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        pale = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 155)
        if self.warm_snow:
            pale |= (river_snow_land(hsv, warm=True) > 0) & (hsv[:, :, 2] >= 155)
        if self.night_snow:
            pale |= night_snow_land(hsv) > 0
        if np.mean(pale) < .45:
            return original
        # A faint pink stroke must stand out above both blue and green.
        b, g, r = cv2.split(patch)
        red = cv2.subtract(r, cv2.max(b, g))
        thin = cv2.morphologyEx(red, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        ink = (thin >= 12) & (red >= 18) & (r >= 163)
        if self.night_snow:
            # The red stroke replaces the blue pixels it covers. Test the
            # adjacent dry bank while retaining both shape and AI checks.
            pale = cv2.dilate(pale.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if np.count_nonzero(ink) < 96 * vertical_scale or not np.any(ink & pale):
            return original
        from tidekit.coastal.ai import get_reticle_classifier
        from tidekit.coastal.vision import CastReticle

        classifier = get_reticle_classifier()
        if classifier is None:
            return original
        joined = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
        for x, y, bw, bh, _ in stats[1:]:
            if not (42 <= bw <= 130 and 32 <= bh / vertical_scale <= 115
                    and .85 <= bw * vertical_scale / bh <= 1.68):
                continue
            cx, cy = x0 + int(x + bw // 2), y0 + int(y + bh // 2)
            if math.hypot(cx - hx, cy - hy) > 82 or not (140 <= cy <= h-165 and 72 <= cx <= w-72):
                continue
            box = np.s_[y:y+bh, x:x+bw]
            yy, xx = np.nonzero(ink[box])
            if not (96 * vertical_scale <= len(xx) <= .31 * bw * bh and np.mean(pale[box]) >= .52):
                continue
            u, v = xx / bw - .5, yy / bh - .5
            radius = np.hypot(u, v)
            ring = (radius >= .32) & (radius <= .49)
            if np.mean(ring) < .58 or np.count_nonzero(radius < .16) < 6:
                continue
            sectors = np.histogram(np.arctan2(v[ring], u[ring]), bins=16, range=(-math.pi, math.pi))[0]
            hits = int(np.count_nonzero(sectors >= 2))
            if hits < 12:
                continue
            # Confirm on the original, unmodified frame. Never infer a cancel
            # from colour alone or override a normal hit.
            cls = classifier.classify(bgr, cx, cy, vertical_scale=vertical_scale)
            if cls is not None and cls.label == "red" and cls.confidence >= .80:
                return CastReticle("red", cx, cy, cls.confidence, hits / 16., 0, len(xx))
        return original


def _night_snow_local_match(frame, wet, target):
    """Confirm a previously selected CV body without repeating a full stationary scan."""
    hits = snow_pool_bodies(frame, (target.cx, target.cy), 58, warm=True, dim=True)
    if len(hits) != 1:
        return None
    f = hits[0]
    if (math.hypot(f.cx-target.cx, f.cy-target.cy) > 18 or f.peak_contrast < 8
            or not .45 * target.area_px <= f.area_px <= 2.0 * target.area_px):
        return None
    x, y = round(f.cx), round(f.cy)
    if not (65 <= x < wet.shape[1]-65 and 155 <= y <= min(525, wet.shape[0]-66)):
        return None
    if not wet[y, x] or np.mean(wet[y-60:y+61:2, x-60:x+61:2] > 0) < .90:
        return None
    return replace(target, cx=f.cx, cy=f.cy, box=f.box, area_px=f.area_px, dist_to_player=f.dist_to_player)


def _snow_probe_needed(fish: FishShadow) -> bool:
    """Recheck exposed sides and rear diagonals once after braking."""
    if fish.is_gold:
        return False
    if math.dist((fish.cx, fish.cy), RIVER_PLAYER_FEET) < 104:
        return True
    if fish.source == "ai_fish":
        return fish.cy >= 470 or (fish.cy >= 360 and abs(fish.cx-640) >= 350)
    return fish.source == "river_cv" and (
        fish.cy < 305 or _river_cast_reach_ratio(fish.cx, fish.cy) >= .73
        or fish.peak_contrast < 32
    )


def _river_cancel_bank(
    water: np.ndarray, side: str, *, snow_frame: np.ndarray | None = None,
    warm_snow: bool = False, dim_snow: bool = False, night_snow: bool = False,
) -> tuple[int, int] | None:
    """Pick dry ground just inland of the broad pool in the aiming camera."""
    def dry_pixels(hsv):
        return night_snow_land(hsv) if night_snow else river_snow_land(hsv, warm=warm_snow, dim=dim_snow)

    if side not in ("left", "right"):
        return None
    land_dir = -1 if side == "right" else 1
    banks = []
    for y in (345, 390, 305, 510):
        strip = water[y-22:y+23]
        wet = np.mean(strip > 0, axis=0) >= 0.60
        edges = np.flatnonzero(np.diff(np.r_[False, wet, False])).reshape(-1, 2)
        for lo, hi in sorted(edges, key=lambda pair: pair[1] - pair[0], reverse=True):
            if hi - lo < 160:
                break
            # Require the pool to reach into the water half and its dry
            # anchor to lie well inside the opposite half, even at corners.
            far = hi if side == "right" else lo
            x = int(lo - 105 if side == "right" else hi + 105)
            if (640 - far) * land_dir < 75 or not 120 <= (x - 640) * land_dir <= 540:
                continue
            if snow_frame is not None:
                patch = snow_frame[y-22:y+23, x-36:x+37]
                if patch.size == 0:
                    continue
                dry = dry_pixels(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
                if cv2.countNonZero(dry) < dry.size * .68:
                    continue
            if not wet[x-36:x+37].any():
                banks.append((x, y))
                break
    if len(banks) < 2:
        return None
    centre = float(np.median([x for x, _ in banks]))
    if snow_frame is not None:
        # The pull actually ends 100 px past the anchor, at y=310 then 250.
        # Prefer clear dry snow at those points, avoiding blown highlights.
        def pull_score(bank):
            x = max(100, min(1180, bank[0] + land_dir * 100))
            score = 0.
            for y, weight in ((310, 1.), (250, .5)):
                roi = np.s_[y-48:y+49, x-52:x+53]
                patch = snow_frame[roi]
                if not patch.size:
                    continue
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                dry = (dry_pixels(hsv) > 0) & (water[roi] == 0)
                score += weight * (np.mean(dry) - .25 * np.mean(hsv[:, :, 2] >= 240))
            return score

        return max((b for b in banks if abs(b[0] - centre) <= 45), key=pull_score, default=None)
    return next((bank for bank in banks if abs(bank[0] - centre) <= 45), None)


def _river_drop_after_zoom(
    aim: np.ndarray, current: np.ndarray, drop: tuple[int, int],
) -> tuple[int, int] | None:
    """Map the release point using stationary scenery, excluding HUD and ring."""
    if current is None or aim.shape != current.shape:
        return None
    orb = cv2.ORB_create(nfeatures=500, fastThreshold=10)
    def features(img, hide_ring):
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
        mask = np.zeros_like(gray)
        mask[55:310, 36:604] = 255
        mask[:115, :165] = 0
        mask[255:, 510:] = 0
        if hide_ring:
            cv2.circle(mask, (drop[0] // 2, drop[1] // 2), 50, 0, -1)
        return orb.detectAndCompute(gray, mask)

    a, da = features(aim, True)
    b, db = features(current, False)
    if da is None or db is None or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < 8:
        return None
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    affine, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.0)
    if affine is None or inliers.sum() < max(8, len(good) * 0.55):
        return None
    if not (0.70 <= affine[0, 0] <= 1.45 and abs(affine[1, 0]) < 0.14):
        return None
    x, y = affine @ (drop[0], drop[1], 2.0)
    if 48 <= x < 1232 and 90 <= y < 672:
        return int(round(x)), int(round(y))
    return None


def _river_ripple_center(
    frame: np.ndarray, water: np.ndarray, patrol_xy: tuple[int, int],
) -> tuple[int, int] | None:
    """Find an isolated bright ripple near the pre-zoom fish, in settled-camera coordinates."""
    x, y = patrol_xy
    x0, y0 = max(48, x - 180), max(100, y - 150)
    roi = np.s_[y0:min(670, y+151), x0:min(1230, x+181)]
    wet = water[roi]
    if wet.size == 0:
        return None
    hue, sat, val = cv2.split(cv2.cvtColor(frame[roi], cv2.COLOR_BGR2HSV))
    # Local contrast also works in warm light. Exclude the shore and waterfall foam.
    interior = cv2.erode(wet, np.ones((19, 19), np.uint8))
    contrast = cv2.subtract(val, cv2.blur(val, (17, 17)))
    night = (interior > 0) & (hue >= 78) & (hue <= 116) & (val < 90) & (sat >= 135)
    dim_stroke = False
    if np.count_nonzero(night) > 0.45 * max(1, cv2.countNonZero(interior)):
        dim_stroke = (val >= 78) & (sat < 115) & (contrast >= 19)
    stroke = (
        (interior > 0) & (((sat < 108) & (val >= 112) & (contrast >= 26)) | dim_stroke)
    ).astype(np.uint8)
    joined = cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    candidates = []
    for i in range(1, n):
        u, v, w, h, _ = stats[i]
        if not (30 <= w <= 116 and 16 <= h <= 80 and 1.05 <= w / h <= 2.8):
            continue
        patch = np.s_[v:v+h, u:u+w]
        yy, xx = np.nonzero((labels[patch] == i) & (stroke[patch] > 0))
        if len(xx) < 20:
            continue
        quadrants = (xx >= w / 2).astype(int) + 2 * (yy >= h / 2)
        if np.count_nonzero(np.bincount(quadrants, minlength=4) >= 3) >= 3:
            candidates.append((int(x0 + u + w // 2), int(y0 + v + h // 2)))
    return candidates[0] if len(candidates) == 1 else None


def _dark_body_near_float(
    frame: np.ndarray, x: int, y: int, water_g: float, *, snow: bool = False,
) -> bool:
    """Veto early retraction on raw pixels, even inside a hole in the water mask."""
    patch = frame[max(0, y-96):y+97, max(0, x-96):x+97]
    green = patch[:, :, 1]
    dark = (green <= water_g * 0.72) | (
        (patch[:, :, 0] >= green) & (green <= water_g * 0.84)
    )
    if snow:
        # The square's corners can be bank shadow 135 px from the float.
        # Keep the entire approach disc, including holes in the water mask.
        yy, xx = np.ogrid[:green.shape[0], :green.shape[1]]
        dark &= (xx-min(x, 96))**2 + (yy-min(y, 96))**2 <= 90**2
    core = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(core)
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] >= 36))


def _desired_body_facing(fish: FishShadow) -> str:
    """Classify desired character body orientation relative to screen-up `(640, 432)`."""
    dx = float(fish.cx) - RIVER_PLAYER_FEET[0]
    dy = RIVER_PLAYER_FEET[1] - float(fish.cy)  # >0 means ahead (upper screen)
    ang = math.degrees(math.atan2(dx, max(1.0, dy))) if dy > -20.0 else (90.0 if dx >= 0 else -90.0)
    if abs(ang) <= 30.0:
        return "up"
    if -76.0 <= ang < -30.0:
        return "up_left"
    if ang < -76.0:
        return "left"
    if 30.0 < ang <= 76.0:
        return "up_right"
    return "right"


@agent_action("maapetit.river_fishing")
class RiverFishingAction(CustomAction):
    """Inner-ring patrol & single-click auto-fishing for 《星布谷地》 river fishing farms."""

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame: np.ndarray | None) -> bool:
        if frame is None or not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return bool(st.hud_visible and st.hunger_zero)

    def _record_catch_info(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame: np.ndarray | None = None,
        toast_frames: tuple[np.ndarray, ...] = (),
        live_fallback: bool = True,
    ):
        info = recognize_catch_info(
            runtime,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        )
        if info.name:
            counts[info.name] += 1
        return info

    def _pitch_to_top_down(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        steps: int = 7,
        dy_step: int = 200,
    ) -> None:
        """Push third-person camera pitch down to full top-down angle."""
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            relative_camera(runtime.controller, 0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.06)

    def _sync_sprint_state(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: np.ndarray | None,
        desired: bool,
        now: float,
        last_toggle_at: float,
    ) -> tuple[float, bool]:
        """Toggle LShift sprint ON only on verified straight open banks, and brake OFF immediately."""
        if runtime.stopped or frame is None:
            return (last_toggle_at, False)
        is_sprinting = _safe_is_sprinting(frame)
        if desired == is_sprinting:
            return (last_toggle_at, is_sprinting)
        cooldown = 0.22 if (not desired) else 0.75
        if (now - last_toggle_at) < cooldown or not adapter.foreground():
            return (last_toggle_at, is_sprinting)
        bindings_obj = getattr(adapter, "bindings", None)
        sprint_b = bindings_obj.get("sprint") if bindings_obj is not None else None
        use_b = sprint_b is not None and getattr(sprint_b, "kind", "") == "key"
        bind = sprint_b if use_b else _LSHIFT_BINDING
        adapter._down(bind)
        try:
            wall_time.sleep(0.04)
        finally:
            _safe_release_binding(adapter, bind)
        return (now, desired)

    def _ensure_not_sprinting(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: np.ndarray | None,
        now: float,
        last_toggle_at: float,
    ) -> float:
        """Keep LShift sprint OFF when stopped, aiming, turning, or near obstacles."""
        t_out, _ = self._sync_sprint_state(runtime, adapter, frame, False, now, last_toggle_at)
        return t_out

    def _ensure_stamina(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        food_vision: FoodVision,
        frame: np.ndarray | None,
        *,
        auto_eat: bool,
        fishing_vision: FishingVision | None = None,
        dialogue_detector=None,
    ) -> tuple[bool, int, np.ndarray | None]:
        self._last_stamina_released = False

        def _mark_released() -> None:
            self._last_stamina_released = True

        can_cont, eaten_now, latest = ensure_fishing_stamina(
            runtime,
            adapter,
            food_vision,
            frame,
            auto_eat=auto_eat,
            mode_label="河鱼巡逻钓鱼",
            fishing_vision=fishing_vision,
            dialogue_detector=dialogue_detector,
            on_release=_mark_released,
        )
        return (can_cont, eaten_now, latest if latest is not None else frame)

    def _try_fallback_eat(
        self,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame: np.ndarray | None,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
        fishing_vision: FishingVision | None = None,
        adapter: ForegroundInput | None = None,
        dialogue_detector=None,
    ) -> tuple[bool, bool, int]:
        if adapter is not None:
            adapter.release()
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}，河鱼巡逻钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        st_now = (
            food_vision.inspect(ref_frame)
            if (food_vision.ready and ref_frame is not None)
            else None
        )
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            if not runtime.stopped:
                runtime.sleep(0.25)
                rechk = runtime.capture() if not runtime.stopped else None
                if rechk is not None:
                    ref_frame = rechk
                    st_now = food_vision.inspect(ref_frame)
            if st_now is not None and st_now.hud_visible and not st_now.food_configured:
                runtime.log("检测到角色没有力气且快捷栏未配置食物，河鱼巡逻钓鱼安全停止。")
                return (False, False, exhausted_recoveries)
        ref_frame = retract_if_line_still_active(
            runtime, adapter, fishing_vision, ref_frame, retract_fn=retract_cast_and_wait
        )
        if runtime.stopped:
            return (False, False, exhausted_recoveries)
        next_rec = exhausted_recoveries + 1
        toast_chk = (
            (
                lambda f: runtime.find_text(
                    NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f, ignore_case=True
                )
                is not None
            )
            if callable(getattr(runtime, "find_text", None))
            else None
        )
        ate_ok, eaten_cnt, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(
                fishing_vision, dialogue_detector=dialogue_detector
            ),
            pre_eat_settle_s=0.12 if adapter is not None else 0.0,
            dismiss_popup_fn=make_pre_eat_dismiss_fn(
                runtime, dialogue_detector=dialogue_detector
            ),
        )
        if not ate_ok and not runtime.stopped:
            runtime.log("进食后未能确认体力恢复，河鱼巡逻钓鱼安全停止。")
        return (ate_ok, eaten_cnt > 0, next_rec)

    def _dismiss_stuck_map_overlay(
        self,
        runtime: Runtime,
        frame: np.ndarray | None,
    ) -> bool:
        if frame is None or not is_map_overlay_frame(frame):
            return False
        runtime.press_key("map", post_delay=0.45)
        chk = runtime.capture()
        if chk is not None and is_map_overlay_frame(chk):
            runtime.press_key("phone", post_delay=0.45)
        return True

    def _face_fish_in_place(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        fish: FishShadow,
        current_facing: str,
    ) -> str:
        """Briefly tap movement keys (`0.05s`) to pivot character body toward `fish` without moving camera yaw."""
        want = _desired_body_facing(fish)
        if want == current_facing:
            return current_facing

        key_names: tuple[str, ...]
        if want == "up":
            key_names = ("forward",)
        elif want == "left":
            key_names = ("left",)
        elif want == "right":
            key_names = ("right",)
        elif want == "up_left":
            key_names = ("forward", "left")
        else:
            key_names = ("forward", "right")

        bindings = [adapter.bindings.get(k) for k in key_names if adapter.bindings.get(k) is not None]
        if not bindings:
            return want

        adapter.check()
        for b in bindings:
            adapter._down(b)
        try:
            adapter.wait(0.055, restore=False)
        finally:
            for b in reversed(bindings):
                _safe_release_binding(adapter, b)
        runtime.sleep(0.03)
        return want

    def _hold_keys_timed(
        self,
        adapter: ForegroundInput,
        binding_names: tuple[str, ...],
        seconds: float,
    ) -> None:
        if seconds <= 0.0:
            return
        bindings = [adapter.bindings.get(k) for k in binding_names if adapter.bindings.get(k) is not None]
        if not bindings:
            return
        adapter.check()
        for b in bindings:
            adapter._down(b)
        try:
            adapter.wait(seconds, restore=False)
        finally:
            for b in reversed(bindings):
                _safe_release_binding(adapter, b)

    def _back_off_divider(
        self, runtime: Runtime, adapter: ForegroundInput, water_side: str,
        *, probe_env: RiverEnvironment | None = None,
    ) -> None:
        for _ in range(4):
            if runtime.stopped:
                return
            self._hold_keys_timed(adapter, ("backward",), 0.35)
            frame = runtime.capture()
            if frame is None:
                return
            water = segment_river_water(frame, water_side=water_side, probe_env=probe_env)
            if np.mean(water > 0) < 0.10:
                return
            if not _has_river_divider(water):
                break
        relative_camera(runtime.controller, 340 if water_side == "left" else -340, 0)
        runtime.sleep(0.05)

    @staticmethod
    def _pool_direction(water: np.ndarray) -> tuple[str, ...]:
        # Move toward the largest visible pool, not the assumed patrol side after a yaw.
        mask = cv2.resize(water, (160, 90), interpolation=cv2.INTER_NEAREST)
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            return ()
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[idx, cv2.CC_STAT_AREA] < 180:
            return ()
        x, y = centres[idx]
        dx, dy = x - 80, y - 53
        keys = []
        if abs(dx) > max(4, abs(dy) * 0.5):
            keys.append("left" if dx < 0 else "right")
        if abs(dy) > max(4, abs(dx) * 0.5):
            keys.append("forward" if dy < 0 else "backward")
        return tuple(keys)

    def _step_toward_pool(self, adapter: ForegroundInput, water: np.ndarray) -> bool:
        keys = self._pool_direction(water)
        if not keys:
            return False
        self._hold_keys_timed(adapter, keys, 0.32)
        return True

    def _inland_bank_leg(
        self, runtime: Runtime, adapter: ForegroundInput, direction: str | None,
        *, return_side: str | None = None, profile: RiverProfile,
        probe_env: RiverEnvironment | None = None,
    ) -> str | None:
        """Walk one bounded leg. Return the next search axis, or None near a bank."""
        axes = ("forward", "right", "backward", "left")
        previous = None
        bypass = False
        tried_bypass = False
        pool_hint = ()
        for step in range(6):
            if runtime.stopped:
                return direction or "forward"
            frame = runtime.capture()
            if frame is None:
                return direction or "forward"
            # No side preference while inland: the pool may appear behind us.
            water = segment_river_water(frame, profile=profile, probe_env=probe_env)
            ratio = cv2.countNonZero(water) / water.size
            if (
                ratio >= 0.14 or max(_side_water_strip_ratio(water, "left")) >= 0.20
                or _has_river_divider(water) or is_facing_river_wall(water)
            ):
                return None
            # After losing a known bank, follow a newly visible pool only if
            # two frames agree. Do not chase a little patch behind a trunk.
            if return_side and not tried_bypass:
                hint = self._pool_direction(water) if ratio >= 0.055 else ()
                if hint and hint == pool_hint and direction not in hint:
                    direction = return_side if return_side in hint else hint[0]
                    lateral = axes[(axes.index(direction) + 1) % 4]
                pool_hint = hint
            thumb = _scene_thumb(frame)
            if step == 0:
                # Only pick a pool on entry. Otherwise a blocked sliver of
                # water would undo a turn around a trunk on every new leg.
                if direction is None:
                    visible = pool_hint if return_side else self._pool_direction(water)
                    direction = visible[0] if visible else (return_side or "forward")
                lateral = axes[(axes.index(direction) + 1) % 4]
                runtime.log(f"内岛分段寻岸（方向={direction}，水面={ratio:.0%}）。", detail=True)
            elif not bypass:
                diff = _side_thumb_motion_diff(thumb, previous)
                if diff is not None and diff < 1.8 and float(np.mean(np.abs(thumb - previous))) < 3.5:
                    if tried_bypass:
                        return lateral
                    bypass = tried_bypass = True
            else:
                bypass = False
            if step == 5:
                break
            previous = thumb
            self._hold_keys_timed(adapter, (lateral if bypass else direction,), 0.34)
        # Keep an unobstructed ray on empty grass instead of walking a square.
        return direction

    def _escape_dead_end_compass(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        water_side: str,
        *, probe_env: RiverEnvironment | None = None,
    ) -> bool:
        """Probe in short steps; commit only while still on a confirmed divider."""
        inland_key = "right" if water_side == "left" else "left"
        candidates = (
            ("backward",), ("backward", water_side), (water_side,), ("forward", water_side),
            ("forward",), ("backward", inland_key), ("forward", inland_key), (inland_key,),
        )
        for keys in candidates:
            if runtime.stopped:
                return False
            ref_f = runtime.capture()
            ref_t = _scene_thumb(ref_f)
            if ref_f is None or ref_t is None:
                continue
            before = segment_river_water(ref_f, water_side=water_side, probe_env=probe_env)
            if np.mean(before > 0) < 0.10:
                return False
            if inland_key in keys and _side_water_strip_ratio(before, water_side)[0] < 0.18:
                continue
            self._hold_keys_timed(adapter, keys, 0.35)
            runtime.sleep(0.04)
            after_f = runtime.capture()
            after_t = _scene_thumb(after_f)
            if after_f is None or after_t is None:
                return False
            after = segment_river_water(after_f, water_side=water_side, probe_env=probe_env)
            if np.mean(after > 0) < 0.10:
                return False
            td = float(np.mean(np.abs(after_t - ref_t)))
            sd = _side_thumb_motion_diff(after_t, ref_t)
            if sd is None:
                sd = td
            mdx, mdy, mconf = river_scene_motion(ref_f, after_f)
            shift = math.hypot(mdx, mdy)
            if (sd >= 2.6 and td >= 4.0) or (mconf >= 0.14 and shift >= 14.0 and td >= 2.8):
                runtime.log(
                    f"死路脱困短步（{'+'.join(keys)}，位移 {shift:.1f}px），复核岸线。", detail=True,
                )
                # Never chain inland probes. Only retrace a verified bridge in short steps.
                if keys == ("backward",) and _has_river_divider(after):
                    self._back_off_divider(runtime, adapter, water_side, probe_env=probe_env)
                return True
        if not runtime.stopped:
            relative_camera(runtime.controller, 260, 0)
            runtime.sleep(0.05)
        return False

    def _acquire_river_ring(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        tracker: RiverAdaptiveTracker,
        *,
        preferred_side: str | None = None,
        bank_offset_px: float = 52.0,
        after_bridge: bool = False,
        camera_only: bool = False,
    ) -> tuple[str | None, RiverRingPlan | None, np.ndarray | None]:
        """Detect river moat side and align camera yaw tangent to the inner island contour."""
        def near_waterfall(image, mask, bank_side):
            env = tracker.environment
            snowy = env is not None and env.env_mode == "active" and env.observed in SNOW_GROUND_NAMES
            return has_near_side_waterfall(image, mask, bank_side, snow_ground=snowy)

        frame = runtime.capture()
        w_mask = segment_river_water(frame, water_side=None, tracker=tracker)
        side = preferred_side if preferred_side in ("left", "right") else detect_river_water_side(frame, water_mask=w_mask, tracker=tracker)

        # Mid-patrol the ring loop already steers and checks for fish. Bound both
        # blind sweeps and alignment there; initial acquisition still gets 360 deg.
        env = tracker.environment
        night_steps = (env.active.twilight_sweep_steps if preferred_side and env is not None
                       and env.env_mode == "active" and env.active.name == "night_snow_ground" else None)
        if side is None or float(np.mean(w_mask > 0)) < 0.09:
            best_ratio = float(np.mean(w_mask > 0))
            best_step = -1
            steps_done = 0
            # During a low-water retry, scan one sector at a time. Never rewind
            # to the same unusable sliver before the next patrol observation.
            sector_steps = night_steps
            if not sector_steps and after_bridge and camera_only and env is not None:
                recovery = env.recovery
                sector_steps = recovery.sweep_steps if recovery else env.active.twilight_sweep_steps
            for step_i in range(sector_steps or 16):
                if runtime.stopped:
                    return (None, None, frame)
                adapter.check()
                relative_camera(runtime.controller, 180, 0)
                steps_done += 1
                runtime.sleep(0.07)
                frame = runtime.capture()
                w_try = segment_river_water(frame, water_side=None, tracker=tracker)
                r_try = float(np.mean(w_try > 0))
                if r_try > best_ratio:
                    best_ratio = r_try
                    best_step = step_i
                if r_try >= 0.16:
                    w_mask = w_try
                    side = preferred_side or detect_river_water_side(frame, water_mask=w_try, tracker=tracker) or "left"
                    break
            else:
                if sector_steps and best_ratio < 0.08:
                    return (side, None, frame)
                if best_ratio >= 0.013:
                    rewind = (steps_done - 1) - best_step
                    for _ in range(rewind):
                        if runtime.stopped:
                            return (None, None, frame)
                        relative_camera(runtime.controller, -180, 0)
                        runtime.sleep(0.05)
                    frame = runtime.capture()
                    w_mask = segment_river_water(frame, water_side=None, tracker=tracker)
                    side = preferred_side or detect_river_water_side(frame, water_mask=w_mask, tracker=tracker) or "left"

        if after_bridge and float(np.mean(w_mask > 0)) < 0.08:
            if not camera_only and not runtime.stopped and self._step_toward_pool(adapter, w_mask):
                frame = runtime.capture()
            else:
                return (side, None, frame)
        if side not in ("left", "right"):
            return (None, None, frame)

        # Pivot camera smoothly in-place (up to 14 micro-steps) so the inner ring contour points forward
        # and the player is NEVER left facing head-on into a horizontal lake wall.
        plan: RiverRingPlan | None = None
        for _ in range(night_steps or 14):
            if runtime.stopped:
                return (side, None, frame)
            w_full, isl_full = segment_river_water_and_island(frame, water_side=side, tracker=tracker)
            if night_steps and cv2.countNonZero(w_full) < .08 * w_full.size:
                return (side, None, frame)
            eff_off = bank_offset_px + (50.0 if near_waterfall(frame, w_full, side) else 0.0)
            plan = plan_river_ring_contour(isl_full, w_full, water_side=side, bank_offset_px=eff_off)
            facing_wall = is_facing_river_wall(w_full)
            bearing = plan.bearing_deg if plan else 0.0
            if after_bridge and plan and not facing_wall and plan.ahead_corridor_water_ratio < 0.25:
                bearing = _bridge_exit_bearing(plan)
            if (
                not facing_wall
                and plan is not None
                and abs(bearing) <= 20.0
                and plan.ahead_corridor_water_ratio < 0.35
            ):
                return (side, plan, frame)
            if facing_wall or plan is None or abs(plan.bearing_deg) >= 145.0:
                # Lake stretches across ahead OR contour target lies directly behind (+/-180 deg cut):
                # turn strictly inland (+dx when water_side=="left", -dx when "right") without sign flips.
                dx = 175 if side == "left" else -175
            else:
                dx = int(max(-190, min(190, round(bearing * 3.2))))
            if abs(dx) < 14:
                break
            adapter.check()
            relative_camera(runtime.controller, dx, 0)
            runtime.sleep(0.06)
            frame = runtime.capture()

        w_full, isl_full = segment_river_water_and_island(frame, water_side=side, tracker=tracker)
        eff_off = bank_offset_px + (50.0 if near_waterfall(frame, w_full, side) else 0.0)
        plan = plan_river_ring_contour(isl_full, w_full, water_side=side, bank_offset_px=eff_off)
        return (side, plan, frame)

    def _reel_river_single_click(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        *,
        reel_timeout: float = 15.0,
        network_guard: NetworkReconnectGuard | None = None,
    ) -> RiverReelResult:
        """Short-click Left Mouse ONCE on bite and passively monitor landing toast / idle HUD.

        River fish in 《星布谷地》 never struggle or trigger red-line tension: a single short
        LMB click initiates the automatic pull-out animation (~2.0-3.8s). Keeping LMB released
        after that single click guarantees zero accidental recasts once `Tab` reappears.
        """
        hud_checkable = bool(getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False))
        start_t = task_time.monotonic()
        deadline = start_t + max(6.0, min(25.0, float(reel_timeout)))

        toast_scored: deque[tuple[float, float, np.ndarray]] = deque()
        recent_frames: deque[tuple[float, np.ndarray]] = deque()
        last_toast_scan_at = -1e9
        last_recent_save_at = -1e9
        last_net_check_at = start_t
        last_popup_check_at = start_t
        tab_visible_streak = 0
        retried_bite_click = False
        outcome = "timeout"
        dialogue_frame: np.ndarray | None = None

        def _observe_toast(img: np.ndarray | None, ts: float) -> None:
            nonlocal last_toast_scan_at, last_recent_save_at
            if img is None:
                return
            if (ts - start_t) >= 0.22 and (ts - last_toast_scan_at) >= 0.07:
                last_toast_scan_at = ts
                cutoff = ts - 4.8
                while toast_scored and toast_scored[0][0] < cutoff:
                    toast_scored.popleft()
                sc = score_catch_toast_frame(img)
                if sc > 0.0:
                    toast_scored.append((ts, sc, img))
            if (ts - last_recent_save_at) >= 0.20:
                last_recent_save_at = ts
                cutoff_r = ts - 5.2
                while recent_frames and recent_frames[0][0] < cutoff_r:
                    recent_frames.popleft()
                recent_frames.append((ts, img))

        def _select_toast_frames(end_ts: float) -> tuple[np.ndarray, ...]:
            return select_catch_toast_frames(
                toast_scored,
                recent_frames,
                end_ts,
                min_sep_s=0.24,
                fallback_dts=(1.75, 2.05, 1.45, 2.35),
                max_frames=2,
            )

        def _dismiss_overlay_for_net(img) -> bool:
            pop_res = dismiss_fishing_blocking_popup(runtime, img)
            return bool(pop_res[0] if isinstance(pop_res, tuple) else pop_res)

        try:
            adapter.check()
            set_left_hold(adapter, False, allow_background=False)
            # Single crisp short press to hook & land the river fish
            adapter.click_mouse(0, seconds=_RIVER_SINGLE_CLICK_S)
            set_left_hold(adapter, False, allow_background=False)

            while task_time.monotonic() < deadline:
                if runtime.stopped:
                    outcome = "stopped"
                    break

                frame = runtime.capture()
                if frame is None:
                    runtime.sleep(0.06)
                    continue

                now = task_time.monotonic()
                elapsed = now - start_t
                _observe_toast(frame, now)

                # 1. New-species / radiant catch dialogue bubble
                if detector.detect(frame) is not None:
                    outcome = "new_catch"
                    dialogue_frame = frame
                    break

                # 2. Network disconnect modal guard (deferred past normal 6.5s pull-out window so
                #    synchronous modal OCR never blinds `_observe_toast` during the 0.9s toast window!)
                center_modal_hint = False
                if network_guard is not None and elapsed >= 6.5 and (now - last_net_check_at) >= 1.2:
                    last_net_check_at = now
                    from tidekit.core.network_recovery import detect_center_prompt_modal

                    center_modal_hint = bool(
                        isinstance(frame, np.ndarray) and detect_center_prompt_modal(frame)
                    )
                    if center_modal_hint:
                        net_res = network_guard.check_and_recover(
                            runtime,
                            frame,
                            fishing_vision=vision,
                            adapter=adapter,
                            require_visual_hint=True,
                            dismiss_overlay_fn=_dismiss_overlay_for_net,
                        )
                        if net_res.fatal:
                            self._last_network_error = net_res.message
                            outcome = "network_failed"
                            break
                        if net_res.recovered:
                            outcome = "network_recovered"
                            break
                        if net_res.status == "stopped":
                            outcome = "stopped"
                            break

                # 3. Idle HUD (`Tab` / idle rod icon) returned -> catch animation (or empty retract) finished
                if hud_checkable and elapsed >= 0.65 and not center_modal_hint:
                    if is_idle_hud(vision, frame):
                        if network_guard is not None and elapsed >= 6.5 and isinstance(frame, np.ndarray):
                            from tidekit.core.network_recovery import detect_center_prompt_modal

                            if detect_center_prompt_modal(frame):
                                net_res = network_guard.check_and_recover(
                                    runtime,
                                    frame,
                                    fishing_vision=vision,
                                    adapter=adapter,
                                    require_visual_hint=True,
                                    dismiss_overlay_fn=_dismiss_overlay_for_net,
                                )
                                if net_res.fatal:
                                    self._last_network_error = net_res.message
                                    outcome = "network_failed"
                                    break
                                if net_res.recovered:
                                    outcome = "network_recovered"
                                    break
                                if net_res.status == "stopped":
                                    outcome = "stopped"
                                    break
                                tab_visible_streak = 0
                                continue
                        tab_visible_streak += 1
                        fast_toast_done = (
                            len(toast_scored) >= 1
                            and elapsed >= 3.60
                            and max(sc for _, sc, _ in toast_scored) >= 150.0
                        )
                        if tab_visible_streak >= 2 or fast_toast_done:
                            # Real river fish landing takes ~4.2-4.8s until Tab returns and emits
                            # a left-HUD catch toast; returning to idle in <3.4s with zero toast is
                            # an empty-line retract (missed bite window), not an unidentified catch.
                            if not toast_scored and elapsed < _RIVER_MIN_CATCH_NO_TOAST_S:
                                outcome = "escaped"
                            else:
                                outcome = "caught"
                            break
                    else:
                        tab_visible_streak = 0

                # 4. Social / daily-reset blocking modal check (deferred past normal pull-out window)
                if elapsed >= 6.5 and (now - last_popup_check_at) >= 1.2:
                    last_popup_check_at = now
                    if has_fishing_social_popup(frame):
                        pop_res = dismiss_fishing_blocking_popup(runtime, frame)
                        cleared = pop_res[0] if isinstance(pop_res, tuple) else bool(pop_res)
                        if cleared:
                            tab_visible_streak = 0
                            continue

                # 5. Safety fallback: if the first click was dropped while bite icon is still up,
                #    allow one retry short click; if >5.5s elapsed with zero toast and line still
                #    floating idle in water, retract cleanly so we never hang.
                if not retried_bite_click and 0.90 <= elapsed <= 2.20 and not toast_scored:
                    if vision.detect_bite(frame) is not None:
                        retried_bite_click = True
                        adapter.click_mouse(0, seconds=_RIVER_SINGLE_CLICK_S)
                        set_left_hold(adapter, False, allow_background=False)
                        continue

                if elapsed >= 5.5 and not toast_scored and is_cast_line_active(vision, frame):
                    if vision.detect_bite(frame) is None:
                        retract_cast_and_wait(runtime, adapter, vision)
                        outcome = "miss"
                        break

                runtime.sleep(0.035)
        finally:
            set_left_hold(adapter, False, allow_background=False)

        end_now = task_time.monotonic()
        confirmed = len(toast_scored) >= 2 and (toast_scored[-1][0] - toast_scored[0][0]) >= 0.20
        return RiverReelResult(
            outcome=outcome,
            dialogue_frame=dialogue_frame,
            catch_toast_frames=_select_toast_frames(end_now) if outcome in ("caught", "new_catch") else (),
            toast_detected=bool(toast_scored),
            toast_confirmed=confirmed,
        )

    def _finish_river_cast_and_reel(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        *,
        bite_timeout: float,
        reel_timeout: float,
        record_harvest: bool,
        harvest_counts: Counter[str],
        cast_idx: int,
        drop_xy: tuple[int, int] | None,
        water_side: str,
        tracker: RiverAdaptiveTracker,
        profile: RiverProfile,
        aim_frame: np.ndarray | None = None,
        patrol_xy: tuple[int, int] | None = None,
        ring_diag: tuple[float, int, int] | None = None,
        snow_gold: bool = False,
        duration_expired_fn=None,
        network_guard: NetworkReconnectGuard | None = None,
    ) -> tuple[str, np.ndarray | None]:
        """Confirm cast entered water, wait for golden bite icon, and short-click once to land."""
        self._last_catch_info: tuple[str | None, str | None, tuple[int, int, int] | None] = (None, None, None)
        self._last_catch_radiant = False
        self._last_catch_new = False
        self._last_network_error = ""

        # 1. Confirm cast (`Tab` hides within 2.2s)
        cast_confirm_deadline = task_time.monotonic() + 2.2
        cast_confirmed = not vision.tool_tab_ready
        exhausted_toast = False
        check_frame = None
        while not cast_confirmed and task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
            runtime.sleep(0.06)
            check_frame = runtime.capture()
            if check_frame is not None and not vision.is_tool_visible(check_frame):
                if (
                    runtime.find_text(
                        NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
                    )
                    is not None
                ):
                    exhausted_toast = True
                else:
                    cast_confirmed = True
                break

        if runtime.stopped:
            return ("stopped", None)
        if not exhausted_toast and not cast_confirmed:
            check_frame = runtime.capture()
            if (
                runtime.find_text(
                    NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
                )
                is not None
            ):
                exhausted_toast = True
        if exhausted_toast:
            return ("stamina", check_frame)

        if not cast_confirmed:
            if (
                runtime.find_text(
                    REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
                )
                is not None
            ):
                runtime.log("本次抛竿提示距离河面过远，继续沿环路推进。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 次抛竿未确认入水，跳过该点位重寻。", detail=True)
            runtime.sleep(0.25)
            return ("cast_rejected", None)

        # 2. Only extend the normal wait for an observed fish close to the float.
        bite_start = task_time.monotonic()
        normal_wait = min(profile.bite_limit_s, bite_timeout)
        bite_deadline = bite_start + normal_wait
        bite_max_deadline = bite_deadline + 1.5
        bite_hit: BiteHit | None = None
        early_dialogue = False
        cast_cancelled = False
        cancelled_by_stamina = False
        escaped_retract = False
        duration_expired_waiting = False
        tab_return_streak = 0
        no_nearby_fish_streak = 0
        occluded_hud_streak = 0
        popup_miss_cooldown_until = 0.0
        last_escape_check_at = bite_start
        last_popup_check_at = bite_start
        last_net_check_at = bite_start
        prev_bobber_patch: np.ndarray | None = None
        prev_near_dist: float | None = None
        strong_lock = bool(ring_diag and ring_diag[0] >= profile.strong_coverage)
        snow_wait = profile.snow_ground
        night_wait = profile.name == "night_snow_ground" and not snow_gold
        night_empty_scans = 0
        snow_verified = False
        snow_checks = 0
        snow_check_at = 4.6
        snow_activity = False
        snow_close_streak = 0
        snow_approach_streak = 0
        snow_reason = "unmapped"
        release_gap = None
        if snow_wait and aim_frame is not None and drop_xy is not None:
            bodies = snow_pool_bodies(aim_frame, drop_xy, 145, warm=profile.warm_snow, dim=profile.dim_snow)
            if bodies:
                release_gap = round(math.hypot(bodies[0].cx-drop_xy[0], bodies[0].cy-drop_xy[1]))
            runtime.log(
                f"积雪落点复核 第 {cast_idx} 竿 落点={drop_xy} "
                f"同帧鱼距={release_gap if release_gap is not None else '-'}px 鱼体数={len(bodies)}", detail=True,
            )
        nearest_seen = None
        # Keep the strong-lock window unless a twice-mapped snow float
        # stays in unobscured, quiet, fish-free water through the late wait.
        watch_start = profile.watch_start_s
        if profile.settled_float_grace and strong_lock:
            watch_start = max(watch_start, normal_wait - 1.65)
        anchor = None
        anchor_source = "unknown"
        next_anchor_at = 1.15
        ripple = None
        anchor_attempts = 0
        frame = check_frame

        def _dismiss_overlay_for_net(img) -> bool:
            pop_res = dismiss_fishing_blocking_popup(runtime, img)
            return bool(pop_res[0] if isinstance(pop_res, tuple) else pop_res)

        while task_time.monotonic() < bite_deadline and not runtime.stopped:
            if duration_expired_fn is not None and duration_expired_fn():
                duration_expired_waiting = True
                break
            frame = runtime.capture()
            now_b = task_time.monotonic()

            if network_guard is not None and (now_b - last_net_check_at) >= 1.0:
                last_net_check_at = now_b
                net_res = network_guard.check_and_recover(
                    runtime,
                    frame,
                    fishing_vision=vision,
                    adapter=adapter,
                    require_visual_hint=True,
                    dismiss_overlay_fn=_dismiss_overlay_for_net,
                )
                if net_res.fatal:
                    self._last_network_error = net_res.message
                    return ("network_failed", None)
                if net_res.status == "stopped":
                    return ("stopped", None)
                if net_res.recovered:
                    return ("network_recovered", net_res.frame)

            if frame is None:
                runtime.sleep(0.04)
                continue
            hit = vision.detect_bite(frame)
            if hit is not None:
                bite_hit = hit
                break

            if detector.detect(frame) is not None:
                early_dialogue = True
                break

            if (now_b - last_popup_check_at) >= 1.2:
                last_popup_check_at = now_b
                friend_hit = (now_b >= popup_miss_cooldown_until) and has_fishing_social_popup(frame)
                rod_occluded = False
                if (
                    not friend_hit
                    and now_b >= popup_miss_cooldown_until
                    and getattr(vision, "rod_action_ready", False)
                    and not is_idle_hud(vision, frame)
                    and not is_cast_line_active(vision, frame)
                ):
                    occluded_hud_streak += 1
                    rod_occluded = occluded_hud_streak >= 3
                else:
                    occluded_hud_streak = 0
                if friend_hit or rod_occluded:
                    pop_res = dismiss_fishing_blocking_popup(runtime, frame)
                    cleared, after_pop = pop_res if isinstance(pop_res, tuple) else (bool(pop_res), None)
                    if cleared:
                        tab_return_streak = 0
                        no_nearby_fish_streak = 0
                        stall_far_streak = 0
                        occluded_hud_streak = 0
                        popup_miss_cooldown_until = 0.0
                        if after_pop is not None:
                            frame = after_pop
                        continue
                    occluded_hud_streak = 0
                    popup_miss_cooldown_until = now_b + 8.0

            if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                if vision.is_tool_visible(frame):
                    tab_return_streak += 1
                    if tab_return_streak >= 3:
                        if network_guard is not None:
                            tab_net = network_guard.check_and_recover(
                                runtime,
                                frame,
                                fishing_vision=vision,
                                adapter=adapter,
                                require_visual_hint=True,
                                dismiss_overlay_fn=_dismiss_overlay_for_net,
                            )
                            if tab_net.fatal:
                                self._last_network_error = tab_net.message
                                return ("network_failed", None)
                            if tab_net.status == "stopped":
                                return ("stopped", None)
                            if tab_net.recovered:
                                return ("network_recovered", tab_net.frame)
                        cast_cancelled = True
                        if (
                            self._is_zero_hunger(food_vision, frame)
                            or runtime.find_text(
                                NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True
                            )
                            is not None
                        ):
                            cancelled_by_stamina = True
                        break
                else:
                    tab_return_streak = 0

            # Locate the float early, but leave the normal bite window undisturbed.
            elapsed_b = now_b - bite_start
            if anchor is None and elapsed_b >= next_anchor_at and anchor_attempts < (7 if snow_wait else 4):
                anchor_attempts += 1
                next_anchor_at = elapsed_b + 0.42
                if (aim_frame is not None and drop_xy is not None
                        and (anchor_attempts <= 2 or (snow_wait and anchor_attempts in (3, 6)))):
                    anchor = _river_drop_after_zoom(aim_frame, frame, drop_xy)
                    if anchor is not None:
                        anchor_source = "orb"
                if anchor is None and patrol_xy is not None:
                    wet = segment_river_water(frame, water_side=water_side, probe_env=tracker.environment)
                    probe = patrol_xy
                    if snow_wait and drop_xy is not None and anchor_attempts >= 5:
                        probe = drop_xy
                    found = _river_ripple_center(frame, wet, probe)
                    if found is not None and ripple is not None and math.dist(found, ripple) <= 20:
                        anchor = found
                        anchor_source = "ripple"
                    ripple = found
            if (snow_wait and not snow_gold and anchor is not None and not snow_verified
                    and elapsed_b >= snow_check_at and snow_checks < 3):
                snow_check_at = elapsed_b + .52
                snow_checks += 1
                mapped = None
                if anchor_source == "orb" and aim_frame is not None and drop_xy is not None:
                    mapped = _river_drop_after_zoom(aim_frame, frame, drop_xy)
                if mapped is None:
                    wet = segment_river_water(frame, water_side=water_side, probe_env=tracker.environment)
                    mapped = _river_ripple_center(frame, wet, anchor)
                if mapped is not None and math.dist(mapped, anchor) <= 16:
                    snow_verified = True
                    watch_start = min(watch_start, 5.15 if night_wait else 5.85)
                    snow_reason = "verified"
                else:
                    snow_reason = "unstable"
                continue
            if anchor is not None and elapsed_b >= watch_start and (now_b - last_escape_check_at) >= 0.36:
                last_escape_check_at = now_b
                dx0, dy0 = anchor
                bobber_nibbling = False
                diff_mean = 0.0
                if isinstance(frame, np.ndarray) and frame.ndim == 3:
                    fh, fw = frame.shape[:2]
                    by0, by1 = max(0, int(dy0) - 34), min(fh, int(dy0) + 34)
                    bx0, bx1 = max(0, int(dx0) - 34), min(fw, int(dx0) + 34)
                    if by1 - by0 >= 24 and bx1 - bx0 >= 24:
                        curr_patch = cv2.cvtColor(frame[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY)
                        if prev_bobber_patch is not None and prev_bobber_patch.shape == curr_patch.shape:
                            diff_mean = float(np.mean(cv2.absdiff(curr_patch, prev_bobber_patch)))
                            if diff_mean >= 11.0:
                                bobber_nibbling = True
                        prev_bobber_patch = curr_patch
                w_now = segment_river_water(frame, water_side=water_side, tracker=tracker)
                # Start with a local, cheap read. Keep polling the bite icon;
                # require the full detector as well before any early withdrawal.
                night_clear_probe = (night_wait and snow_verified and not snow_activity
                                     and (release_gap is None or release_gap > 48))
                full_check = elapsed_b >= (6.55 if night_clear_probe else 7.15)
                if snow_wait and not full_check:
                    det_now = snow_pool_bodies(frame, anchor, 120, warm=profile.warm_snow, dim=profile.dim_snow)
                else:
                    det_now = detect_river_fish(
                        frame, water_mask=w_now, water_side=water_side, tracker=tracker, watching_bite=True,
                    )
                    if snow_wait:
                        det_now = det_now + snow_pool_bodies(frame, anchor, 120, warm=profile.warm_snow, dim=profile.dim_snow)
                nearby = [f for f in det_now if math.hypot(f.cx - dx0, f.cy - dy0) <= 108.0]
                if snow_wait:
                    nearest = min((math.hypot(f.cx-dx0, f.cy-dy0) for f in nearby), default=None)
                    if nearest is not None:
                        nearest_seen = min(nearest, nearest_seen) if nearest_seen is not None else nearest
                    approaching_close = (
                        nearest is not None and prev_near_dist is not None
                        and nearest <= 76 and nearest <= prev_near_dist - 4
                    )
                    snow_close_streak = (
                        snow_close_streak + 1 if nearest is not None and nearest <= 58 else 0
                    )
                    snow_approach_streak = snow_approach_streak + 1 if approaching_close else 0
                    # One outer fish, a one-frame distance jump, or water shimmer
                    # alone is not persistent bite activity. Keep protection for
                    # an immediate close fish or repeated close/approaching evidence.
                    if (nearest is not None and nearest <= 42
                            or snow_close_streak >= 2
                            or (snow_approach_streak >= 2 and nearest is not None and nearest <= 76)):
                        snow_activity = True
                    if snow_activity:
                        snow_reason = "activity"
                    elif nearest is not None:
                        snow_reason = "peripheral"
                if nearby:
                    night_empty_scans = 0
                    no_nearby_fish_streak = 0
                    min_near_d = min(math.hypot(f.cx - dx0, f.cy - dy0) for f in nearby)
                    very_close = min_near_d <= 76.0
                    approaching = (prev_near_dist is not None) and (min_near_d <= prev_near_dist - 4.0)
                    active_approach = (
                        very_close
                        and (now_b - bite_start) >= 7.8
                        and (diff_mean >= 7.2 or approaching)
                    )
                    # A slow approach can end with a stationary fish. Only
                    # grant grace for two close observations on a mapped float.
                    settled_close = (
                        profile.settled_float_grace and anchor_source == "orb" and elapsed_b >= 8.0
                        and prev_near_dist is not None and prev_near_dist <= 52 and min_near_d <= 45
                        and any(
                            math.hypot(f.cx - dx0, f.cy - dy0) <= 45
                            and (f.is_gold or (f.source == "ai_fish" and f.peak_contrast >= 45))
                            for f in nearby
                        )
                    )
                    prev_near_dist = min_near_d
                    if (bobber_nibbling and very_close or active_approach) and bite_deadline < bite_max_deadline:
                        bite_deadline = min(bite_max_deadline, max(bite_deadline, now_b + 1.5))
                    elif settled_close:
                        bite_deadline = max(bite_deadline, bite_max_deadline - 0.45)
                else:
                    prev_near_dist = None
                    # An obscured float is not evidence of empty water.
                    roi = np.s_[dy0-48:dy0+49, dx0-48:dx0+49]
                    visible = w_now[roi] > 0
                    empty = False
                    if (
                        (snow_verified and not snow_activity if snow_wait else not strong_lock)
                        and not bobber_nibbling and visible.shape == (97, 97)
                        and np.mean(visible) >= 0.60 and np.mean(visible[28:69, 28:69]) >= 0.70
                    ):
                        green = frame[roi][:, :, 1][visible]
                        empty = (
                            np.mean(green >= 205) < 0.10 and np.std(green) < 36
                            and not _dark_body_near_float(frame, dx0, dy0, float(np.median(green)), snow=snow_wait)
                        )
                    if snow_wait and snow_verified and not snow_activity:
                        empty = bool(
                            empty and diff_mean < 7.2 and np.mean(visible) >= .82
                            and np.mean(visible[28:69, 28:69]) >= .86
                            and np.mean(green >= 205) < .06 and np.std(green) < 26
                        )
                        snow_reason = "clear" if empty else "occluded"
                    no_nearby_fish_streak = no_nearby_fish_streak + 1 if empty else 0
                    if night_wait:
                        night_empty_scans = night_empty_scans + 1 if empty and full_check else 0
                    # Only a mapped, quiet off-centre drop with two negative
                    # full scans may end early. Keep slow approaches and gold.
                    early_clear = night_clear_probe and night_empty_scans >= 2 and elapsed_b >= 7.25
                    if (no_nearby_fish_streak >= (5 if snow_wait else 3)
                            and (early_clear or elapsed_b >= (7.85 if snow_wait else 8.25))):
                        escaped_retract = True
                        break
                if profile.settled_float_grace:
                    # Scan work already consumed a polling interval. Read the
                    # next live icon immediately rather than sleeping again.
                    continue

            runtime.sleep(0.04)

        if runtime.stopped:
            return ("stopped", None)

        if cast_cancelled:
            if duration_expired_waiting or (duration_expired_fn is not None and duration_expired_fn()):
                return ("duration_reached", None)
            if cancelled_by_stamina:
                return ("stamina", frame)
            runtime.log(f"第 {cast_idx} 竿落点未有效入水（主界面已恢复），跳过该点位。", detail=True)
            return ("cast_rejected", None)

        if duration_expired_waiting or (
            bite_hit is None and not early_dialogue and duration_expired_fn is not None and duration_expired_fn()
        ):
            retract_cast_and_wait(runtime, adapter, vision)
            return ("duration_reached", None)

        # A full fish scan can take longer than a bite frame. Check the live
        # icon once more before retracting for a stale swim-away / timeout.
        if bite_hit is None and not early_dialogue:
            last_check = runtime.capture()
            if last_check is not None:
                bite_hit = vision.detect_bite(last_check)
            if runtime.stopped:
                return ("stopped", None)
        if bite_hit is None and not early_dialogue:
            if snow_wait:
                runtime.log(
                    f"积雪等口复核 第 {cast_idx} 竿：落点={drop_xy} 浮漂={anchor} "
                    f"定位={anchor_source} 最近鱼距={round(nearest_seen) if nearest_seen is not None else '-'} "
                    f"连续空水={no_nearby_fish_streak} 提前收竿={escaped_retract} "
                    f"复定位={snow_verified} 末帧={snow_reason}", detail=True,
                )
            if escaped_retract:
                runtime.log(f"第 {cast_idx} 竿落点附近河鱼已游开，提前收竿重寻。定位={anchor_source}", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 竿等待 {task_time.monotonic() - bite_start:.1f}s 未咬钩，收竿重寻。定位={anchor_source}", detail=True)
            outcome = "miss"
            if retract_cast_and_wait(runtime, adapter, vision) and not runtime.stopped:
                idle_frame = runtime.capture()
                if is_idle_hud(vision, idle_frame):
                    return (outcome, idle_frame)
            return (outcome, None)

        # 3. Single short LMB click to land the river fish!
        if early_dialogue:
            reel_res = RiverReelResult(outcome="new_catch", dialogue_frame=frame)
        else:
            assert bite_hit is not None
            runtime.log(
                f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），短按一次左键收竿。",
                detail=True,
            )
            reel_res = self._reel_river_single_click(
                runtime,
                adapter,
                vision,
                detector,
                reel_timeout=reel_timeout,
                network_guard=network_guard,
            )

        if runtime.stopped or reel_res.outcome == "stopped":
            return ("stopped", None)
        if reel_res.outcome == "network_failed":
            return ("network_failed", None)
        if reel_res.outcome == "network_recovered":
            return ("network_recovered", None)
        if reel_res.outcome == "escaped":
            runtime.log(f"第 {cast_idx} 竿短按收竿过早回到主界面且无渔获提示（疑似咬钩窗口错过/脱钩），记为跑鱼。", detail=True)
            return ("escaped", runtime.capture())
        if reel_res.outcome in ("miss", "timeout"):
            if reel_res.outcome == "timeout":
                runtime.log(f"第 {cast_idx} 竿短按收竿后等待回到主界面超时，尝试复位鱼竿。", detail=True)
                retract_cast_and_wait(runtime, adapter, vision)
            return ("miss", runtime.capture())

        # 4. Dismiss new-catch dialogue & OCR fish species / rarity
        if reel_res.outcome == "new_catch":
            catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(reel_res.catch_toast_frames)
            catch_info = finish_catch_dialogue(
                runtime,
                vision,
                detector.detect,
                dialogue_frame=reel_res.dialogue_frame,
                toast_frames=reel_res.catch_toast_frames,
                harvest_counts=harvest_counts if record_harvest else None,
            )
            if runtime.stopped:
                return ("stopped", None)
            caught_name, caught_radiant = catch_info.name, catch_info.is_radiant
            name_tag = f"「{caught_name}」" if caught_name else ""
            radiant_tag = "【焕彩】" if caught_radiant else ""
            runtime.log(f"第 {cast_idx} 竿触发新图鉴/渔获气泡{name_tag}{radiant_tag}。", detail=True)
            self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
            self._last_catch_radiant = caught_radiant
            self._last_catch_new = True
            return ("caught", None)

        catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(reel_res.catch_toast_frames)
        caught_name = None
        caught_radiant = False
        if record_harvest:
            if not reel_res.catch_toast_frames:
                runtime.sleep(0.22)
            catch_info = self._record_catch_info(
                runtime,
                harvest_counts,
                toast_frames=reel_res.catch_toast_frames,
                live_fallback=True,
            )
            caught_name = catch_info.name
            caught_radiant = catch_info.is_radiant
        self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
        self._last_catch_radiant = caught_radiant
        self._last_catch_new = False
        name_tag = f"（{caught_name}）" if caught_name else ""
        radiant_tag = "【焕彩】" if caught_radiant else ""
        runtime.log(f"第 {cast_idx} 竿单次短按成功收竿{name_tag}{radiant_tag}。", detail=True)
        return ("caught", None)

    @staticmethod
    def _is_castable_river_fish(
        fish: FishShadow,
        water_mask: np.ndarray | None = None,
        water_side: str | None = None,
    ) -> bool:
        reach = _river_cast_reach_ratio(float(fish.cx), float(fish.cy))
        if not (
            150.0 <= fish.cy <= 575.0
            and 88.0 <= fish.dist_to_player <= 505.0
            and reach <= 1.04
            and abs(fish.cx - 640.0) <= 485.0
        ):
            return False
        # Far upper/lower diagonal corners (`cy < 245` ahead or `cy > 530` behind) frequently hit max
        # cast radius because horizontal + vertical distance combines diagonally beyond 6 tiles; keep full
        # 1.04 reach along the level bank rows (`245 <= cy <= 530`, where stepping to the lip lands cleanly).
        if (fish.cy < 245.0 or fish.cy > 530.0) and reach > 0.92:
            return False
        if water_side == "right":
            if (fish.cy > 430.0 and fish.cx < 665.0) or (fish.cy > 380.0 and fish.cx < 595.0):
                return False
        elif water_side == "left":
            if (fish.cy > 430.0 and fish.cx > 615.0) or (fish.cy > 380.0 and fish.cx > 685.0):
                return False
        # Behind-the-feet CV silhouettes (`cy > 498`) near center axis fail often due to drop-off
        # shadows/no backward cast, whereas side minnow schools (`|cx-640| >= 210`) cast cleanly up to 552.
        if fish.source == "river_cv":
            side_minnow_ok = abs(float(fish.cx) - 640.0) >= 210.0 and fish.cy <= 552.0
            if fish.cy > 498.0 and not side_minnow_ok:
                return False

        if water_mask is not None and getattr(water_mask, "ndim", 0) == 2 and water_mask.size > 0:
            h, w = water_mask.shape[:2]
            ox = 640.0 * (w / 1280.0)
            oy = 412.0 * (h / 720.0)
            tx = float(fish.cx) * (w / 1280.0)
            ty = float(fish.cy) * (h / 720.0)
            ray_len = math.hypot(tx - ox, ty - oy)
            # A short pillar shadow can sit inside the normal ray cutoff.
            near_cv = fish.source == "river_cv" and not fish.is_gold and 125.0 <= ray_len < 165.0
            if ray_len >= 165.0 or near_cv:
                t0 = max(0.36, min(0.54, 76.0 / ray_len))
                t1 = 0.96
                n_pts = 20
                step_px = ((t1 - t0) * ray_len) / max(1, n_pts - 1)
                water_hits = 0
                cur_land_run = 0
                max_land_run = 0
                for i in range(n_pts):
                    t = t0 + (t1 - t0) * (i / float(n_pts - 1))
                    sx = min(w - 1, max(0, int(round(ox + (tx - ox) * t))))
                    sy = min(h - 1, max(0, int(round(oy + (ty - oy) * t))))
                    if water_mask[sy, sx] > 0:
                        water_hits += 1
                        cur_land_run = 0
                    else:
                        cur_land_run += 1
                        if cur_land_run > max_land_run:
                            max_land_run = cur_land_run
                if near_cv:
                    # Allow a normal dry lip, but not a mostly dry path behind a post.
                    if water_hits < n_pts // 3 and max_land_run * step_px > 35.0:
                        return False
                elif (water_hits / float(n_pts)) < 0.62 or (max_land_run * step_px) > 52.0:
                    return False
        return True

    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        coastal_vision = CoastalVision()
        snow_vision = None
        params = parse_custom_param(argv.custom_action_param)
        mode = params.get("env_mode")
        mode = mode if mode in ("active", "shadow") else None
        environment = RiverEnvironment.from_config(mode_override=mode)
        river_tracker = RiverAdaptiveTracker(environment=environment)
        detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        food_vision = FoodVision()
        adapter = runtime._foreground_input()

        patrol_only = bool(params.get("patrol_only", False))
        stop_policy = parse_fishing_stop_policy(params, mode="river", patrol_only=patrol_only)
        if not patrol_only and stop_policy.is_invalid_custom:
            runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，河鱼巡逻自动钓鱼安全停止。")
            return False

        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 10.2))))
        reel_timeout = max(6.0, min(30.0, float(params.get("reel_timeout", 15.0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True)) and not patrol_only
        auto_claim_footprints = bool(params.get("auto_claim_footprints", False)) and not patrol_only
        target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        bank_offset_px = max(32.0, min(85.0, float(params.get("bank_offset_px", 50.0))))
        max_spot_casts = max(1, min(16, int(params.get("max_spot_casts", _MAX_CASTS_PER_STOP))))

        footprints_vision = CollectionAssistVision() if auto_claim_footprints else None
        footprints_state = HudFootprintsClaimState()
        network_guard = NetworkReconnectGuard.from_context(getattr(runtime, "context", context), params=params)
        live_dbg = _RiverLiveTelemetry()
        live_dbg.emit("session_start", patrol_only=patrol_only, target_quality=target_quality, bank_offset_px=bank_offset_px)

        if not patrol_only:
            if not fishing_vision.bite_ready:
                runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动河鱼巡逻自动钓鱼。")
                return False
            if not coastal_vision.reticle_ready:
                runtime.log("缺少抛竿落点指示器模板 resource/image/fishing/cast_bobber_*.png，无法启动河鱼巡逻自动钓鱼。")
                return False

        stop_ctrl = FishingStopController(stop_policy)
        stop_ctrl.start()

        casts = 0
        catches = 0
        gold_catches = 0
        eats = 0
        escaped = 0
        misses = 0
        stalls = 0
        stop_reason = ""
        network_error_reason = ""
        harvest_counts: Counter[str] = Counter()
        stats_tracker = (
            FishingSessionTracker(
                "river",
                record_harvest=record_harvest,
                meta={
                    "target_quality": target_quality,
                    "bank_offset_px": bank_offset_px,
                    **stop_ctrl.stats_meta(),
                },
                clock=active_clock(),
            )
            if not patrol_only
            else None
        )

        fwd_b = adapter.bindings.get("forward")
        walking = False
        sprint_engaged = False
        last_sprint_chk_at = 0.0

        def _stop_walking() -> None:
            nonlocal walking, sprint_engaged, last_sprint_chk_at
            if walking and fwd_b is not None:
                _safe_release_binding(adapter, fwd_b)
            walking = False
            if sprint_engaged and not runtime.stopped:
                chk_img = runtime.capture()
                last_sprint_chk_at, sprint_engaged = self._sync_sprint_state(
                    runtime, adapter, chk_img, False, task_time.monotonic(), last_sprint_chk_at
                )

        def _check_stop_reached() -> str | None:
            if patrol_only:
                return None
            return stop_ctrl.check(catches)

        def _summary(ending: str) -> str:
            if patrol_only:
                return f"河鱼渔场环路跑图测试{ending}：处理轻微卡阻 {stalls} 次。"
            reason_tag = "" if ending == "已停止" else format_stop_reason_tag(stop_reason)
            eat_note_s = f"，自动进食 {eats} 次" if eats > 0 else ""
            fp_note_s = f"，顺手领足迹 {footprints_state.total_claimed} 项" if footprints_state.total_claimed > 0 else ""
            harvest_str = format_harvest_summary(
                harvest_counts,
                catches,
                fish_rarity=stats_tracker.fish_rarity if stats_tracker is not None else None,
            )
            harvest_note = f"；渔获统计：{harvest_str}" if harvest_str else ""
            return (
                f"河鱼渔场巡逻自动钓鱼{ending}{reason_tag}：共抛竿 {casts} 次，单次短按收获 {catches} 条"
                f"{eat_note_s}{fp_note_s}{harvest_note}。"
            )

        quality_note = {
            "all": "",
            "gold_priority": " + 优先金边鱼影",
            "gold_only": " + 仅钓金边鱼影",
        }.get(target_quality, "")
        eat_note = " + 零饥饿自动吃食物" if (not patrol_only and auto_eat and food_vision.ready) else ""
        fp_note = (
            " + 自动领足迹"
            if (auto_claim_footprints and footprints_vision is not None and footprints_vision.ready)
            else ""
        )
        if patrol_only:
            runtime.log("开始河鱼渔场内圈环路跑图测试（仅绕圈循迹，不切鱼竿、不钓鱼）……")
        else:
            runtime.log(
                f"开始河鱼渔场巡逻自动钓鱼（{stop_policy.startup_target_note()}，内圈闭合环路 + 停步清鱼 + 咬钩单次短按收竿{quality_note}{eat_note}{fp_note}）……"
            )

        try:
            # ── Startup preparation: clear modals, equip rod, check stamina, lock top-down camera ──
            init_frame = runtime.capture()
            init_net = network_guard.check_and_recover(
                runtime,
                init_frame,
                fishing_vision=fishing_vision,
                adapter=adapter,
                require_visual_hint=True,
                dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
            )
            if init_net.fatal:
                network_error_reason = init_net.message
                stop_reason = init_net.message
                return False
            if init_net.status == "stopped" or runtime.stopped:
                return False
            if init_net.frame is not None:
                init_frame = init_net.frame

            self._dismiss_stuck_map_overlay(runtime, init_frame)
            d_hit = detector.detect(init_frame)
            if d_hit is not None:
                if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, init_frame):
                    init_frame = runtime.capture()
                else:
                    runtime.press_key("skip", post_delay=0.45)
                    init_frame = runtime.capture()

            if (
                not is_idle_hud(fishing_vision, init_frame)
                and not is_cast_line_active(fishing_vision, init_frame)
            ) or has_fishing_social_popup(init_frame):
                cleared, refreshed = dismiss_fishing_blocking_popup(runtime, init_frame)
                if cleared and refreshed is not None:
                    init_frame = refreshed

            if not patrol_only:
                if is_cast_line_active(fishing_vision, init_frame):
                    retract_cast_and_wait(runtime, adapter, fishing_vision)
                    init_frame = runtime.capture()
                if fishing_vision.tool_tab_ready:
                    if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision, frame=init_frame):
                        return False
                    init_frame = runtime.capture()
                if auto_claim_footprints and footprints_vision is not None and not runtime.stopped:
                    fp_res = maybe_claim_hud_footprints(
                        runtime,
                        init_frame,
                        footprints_vision,
                        footprints_state,
                        adapter=adapter,
                        now_fn=task_time.monotonic,
                    )
                    if fp_res.triggered and not runtime.stopped:
                        init_frame = runtime.capture()

                can_cont, eat_inc, init_frame = self._ensure_stamina(
                    runtime,
                    adapter,
                    food_vision,
                    init_frame,
                    auto_eat=auto_eat,
                    fishing_vision=fishing_vision,
                    dialogue_detector=detector,
                )
                eats += eat_inc
                if not can_cont:
                    stop_reason = "体力不足或餐食耗尽"
                    return False

            self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            water_side, init_plan, init_ring_frame = self._acquire_river_ring(
                runtime,
                adapter,
                river_tracker,
                bank_offset_px=bank_offset_px,
            )
            if runtime.stopped:
                return False
            if water_side is None:
                runtime.log("当前位置暂未直接看到河面，正在主动向外直行寻找河鱼渔场水岸……", detail=True)
                search_axis = None
                for _ in range(10):
                    if runtime.stopped:
                        return False
                    next_axis = self._inland_bank_leg(
                        runtime, adapter, search_axis, profile=environment.active, probe_env=environment,
                    )
                    if next_axis is not None:
                        search_axis = next_axis
                        continue
                    water_side, init_plan, init_ring_frame = self._acquire_river_ring(
                        runtime,
                        adapter,
                        river_tracker,
                        bank_offset_px=bank_offset_px,
                    )
                    if water_side is not None:
                        break
                    search_axis = None
            if runtime.stopped:
                return False
            if water_side is None:
                live_dbg.emit("water_not_found")
                live_dbg.save_frame("water_not_found", init_ring_frame, extra_text="360 scan found no river water")
                runtime.log("环视一周未识别到河鱼渔场水面，请站在渔场内圈水岸旁再启动任务。")
                stop_reason = "未识别到河鱼渔场水面"
                return False

            dir_cn = "顺时针（河水在左侧）" if water_side == "left" else "逆时针（河水在右侧）"
            live_dbg.emit("ring_acquired", water_side=water_side, brg=round(init_plan.bearing_deg, 1) if init_plan else None)
            live_dbg.save_frame("ring_acquired", init_ring_frame, plan=init_plan, extra_text=f"side={water_side}")
            runtime.log(f"已锁定河鱼渔场内圈巡逻方向：{dir_cn}。", detail=True)
            profile = environment.select()
            runtime.log(f"河鱼环境初始化 env_profile={profile.name} ({environment.evidence})", detail=True)

            last_bearing_deg = init_plan.bearing_deg if init_plan is not None else 0.0
            last_pitch_keep_at = task_time.monotonic()
            last_net_check_at = task_time.monotonic()
            last_bag_check_at = 0.0
            social_popup_cooldown_until = 0.0
            skip_fish_until = 0.0
            stall_grace_until = task_time.monotonic() + 1.5
            prev_motion_frame: np.ndarray | None = None
            motion_ref_at = 0.0
            motion_ref_thumb: np.ndarray | None = None
            macro_anchor_thumb: np.ndarray | None = None
            macro_walk_s = 0.0
            fish_confirm_streak = 0
            lost_water_ticks = 0
            consec_lost_water = 0
            inland_axis = None
            pool_step_thumb = None
            last_cool_bank_at = -math.inf
            last_cool_bank_side = None
            last_snow_loss_log = last_snow_light_log = -math.inf
            dim_counts = dict(scans=0, detected=0, castable=0)
            snow_handover_frames = 0
            inland_legs = 0
            pool_backed_off = False
            good_plan_streak = 0
            bridge_pinch_ticks = 0
            bridge_guard_until = 0.0
            verify_bank = False
            bank_checks = 0
            cum_outward_dx = 0.0
            non_idle_hud_streak = 0
            stall_ticks = 0
            facing_lake_wall_ticks = 0
            facing_wall_cooldown_until = 0.0
            consecutive_stalls = 0
            unbroken_stall_streak = 0
            last_stall_at = 0.0
            unimpeded_walk_s = 0.0
            last_motion_tick_at = 0.0
            turned_since_motion_ref = False
            consec_no_reticle_stops = 0
            last_no_reticle_stop_at = 0.0
            cv_retry_after = 0.0
            night_cv_failed_at = -math.inf
            night_cv_retry_after = 0.0
            night_idle_since = 0.0
            night_idle_frames = 0
            last_escape_side = ""
            patrol_rejected_spots: list[tuple[float, float, float]] = []
            rejected_view = None
            just_fished = None
            just_fished_view = None
            retry_after = 0.0
            pivot_streak = 0
            pivot_flip_count = 0
            last_pivot_sign = 0
            next_bend_scan = 0.0
            search_start = task_time.monotonic()
            next_crop_at = search_start + (profile.crop_after_s or math.inf)
            search_frames = search_walk = search_scans = search_sprints = 0
            snow_turns = snow_guards = snow_sprint_requests = 0
            plan_seconds = scan_seconds = escape_seconds = 0.
            lost_seconds = turn_seconds = 0.
            lost_start = turn_start = None
            last_osc_break_at = 0.0
            osc_breaks_recent = 0
            retract_attempts = 0
            hud_checkable = bool(fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready)
            last_tick = 0.0

            def _restore_patrol_pitch() -> None:
                nonlocal last_pitch_keep_at
                self._pitch_to_top_down(runtime, adapter)
                last_pitch_keep_at = task_time.monotonic()

            def _reset_motion(
                *,
                reset_pivots: bool = False,
                reset_macro: bool = False,
                reset_outward: bool = False,
                grace_s: float | None = None,
            ) -> None:
                nonlocal prev_motion_frame, motion_ref_at, motion_ref_thumb
                nonlocal macro_anchor_thumb, macro_walk_s, last_motion_tick_at
                nonlocal turned_since_motion_ref
                nonlocal stall_ticks, facing_lake_wall_ticks, pivot_streak, pivot_flip_count, last_pivot_sign
                nonlocal cum_outward_dx, stall_grace_until
                prev_motion_frame = None
                motion_ref_at = 0.0
                motion_ref_thumb = None
                turned_since_motion_ref = False
                stall_ticks = 0
                facing_lake_wall_ticks = 0
                if reset_macro:
                    macro_anchor_thumb = None
                    macro_walk_s = 0.0
                    last_motion_tick_at = task_time.monotonic()
                if reset_pivots:
                    pivot_streak = 0
                    pivot_flip_count = 0
                    last_pivot_sign = 0
                if reset_outward:
                    cum_outward_dx = 0.0
                if grace_s is not None:
                    stall_grace_until = task_time.monotonic() + grace_s

            def _reacquire_and_sync(
                pref_side: str | None, *, after_bridge: bool = False, camera_only: bool = False,
            ) -> tuple[str | None, RiverRingPlan | None, np.ndarray | None]:
                nonlocal water_side, last_bearing_deg
                new_s, new_p, new_f = self._acquire_river_ring(
                    runtime,
                    adapter,
                    river_tracker,
                    preferred_side=pref_side,
                    bank_offset_px=bank_offset_px,
                    after_bridge=after_bridge,
                    camera_only=camera_only,
                )
                if pref_side is None and new_s in ("left", "right"):
                    water_side = new_s
                if new_p is not None:
                    last_bearing_deg = new_p.bearing_deg
                return (new_s, new_p, new_f)

            def _find_castable_fish(
                img: np.ndarray,
                wm: np.ndarray,
                rejected_xy: list[tuple[float, float]],
                min_sep_px: float,
                *,
                patrol_crop: bool = False,
            ) -> list[FishShadow]:
                raw_det = detect_river_fish(
                    img,
                    water_mask=wm,
                    water_side=water_side,
                    tracker=river_tracker,
                    patrol_crop=patrol_crop,
                )
                if profile.dim_snow:
                    dim_counts["scans"] += 1
                    dim_counts["detected"] += len(raw_det)
                if cv_retry and task_time.monotonic() < cv_retry_after:
                    raw_det = [f for f in raw_det if f.source != "river_cv" or (night_recovery and f.is_gold)]
                if regular_night:
                    # Keep broadside schools. A stretched rear diagonal is better
                    # approached from the next bend than probed at maximum radius.
                    cooling = task_time.monotonic() < night_cv_retry_after
                    raw_det = [
                        f for f in raw_det
                        if f.source != "river_cv" or f.is_gold or (
                            not cooling and (f.cy < regular_night.rear_y or
                                _river_cast_reach_ratio(f.cx, f.cy) < regular_night.rear_reach)
                        )
                    ]
                # A fading silhouette can outlast the catch toast and the
                # transition back to patrol. Do not blacklist the whole school.
                if just_fished is not None and not walking and task_time.monotonic() < retry_after:
                    thumb = _scene_thumb(img)
                    if thumb is not None and just_fished_view is not None and np.mean(
                        np.abs(thumb - just_fished_view)
                    ) < 5.0:
                        raw_det = [
                            f for f in raw_det if f.is_gold or math.dist((f.cx, f.cy), just_fished) > 30.0
                        ]
                candidates = [
                    f
                    for f in select_fish_shadows(raw_det, target_quality=target_quality)
                    if self._is_castable_river_fish(f, water_mask=wm, water_side=water_side)
                    and all(math.hypot(f.cx - rx, f.cy - ry) > min_sep_px for rx, ry in rejected_xy)
                ]
                if profile.dim_snow:
                    dim_counts["castable"] += len(candidates)
                # Defer small, weak CV-only marks on bright water without dropping
                # solitary fish, changing gold priority or filtering bite observations.
                if len(candidates) > 1:
                    def weak_glint(f: FishShadow) -> bool:
                        if f.source != "river_cv" or f.is_gold or f.area_px >= 130 or f.peak_contrast >= 36:
                            return False
                        x, y = int(f.cx), int(f.cy)
                        return float(np.mean(img[y-18:y+19, x-18:x+19, 1])) >= 115.0

                    candidates.sort(key=weak_glint)
                    if profile.snow_ground:
                        # Strong CV silhouettes already passed the snow body
                        # check. Do not displace them for a distant AI box.
                        candidates.sort(key=lambda f: (
                            _snow_probe_needed(f),
                            not (f.is_gold or (f.source == "ai_fish" and f.peak_contrast >= 45)
                                 or (f.source == "river_cv" and f.peak_contrast >= 36 and f.area_px >= 140)),
                        ))
                    if night_snow:
                        # Keep a solitary far target. Prefer a reachable fish
                        # with detector support or a shorter cast if present.
                        candidates.sort(key=lambda f: (
                            not f.is_gold,
                            f.source == "river_cv" and abs(f.cx - 640) >= 260,
                        ))
                return candidates

            last_shadow = environment.proposed
            rain_positions = []
            rain_waits = 0
            # ── Main Closed-Loop Inner-Ring Patrol & Multi-Fish Clearing Loop ──
            while not runtime.stopped:
                reached = _check_stop_reached()
                if reached is not None:
                    _stop_walking()
                    stop_reason = reached
                    runtime.log(f"已满足停止条件（{reached}），河鱼巡逻自动钓鱼安全收尾。")
                    break

                prior_rain, rain_positions = rain_positions, []
                prior_waits, rain_waits = rain_waits, 0
                tick_start = wall_time.monotonic()
                # These recovery branches all end the tick, including early exits
                # after a short step. Count the action, not the next capture.
                if lost_start is not None:
                    lost_seconds += tick_start - lost_start
                    lost_start = None
                if turn_start is not None:
                    turn_seconds += tick_start - turn_start
                    turn_start = None
                tick_gap = tick_start - last_tick if last_tick else 0.0
                last_tick = tick_start
                frame = runtime.capture()
                captured_at = wall_time.monotonic()
                if frame is None:
                    runtime.sleep(0.06)
                    continue
                now = task_time.monotonic()

                # 1. Periodic network disconnect & bag-full checks
                if (now - last_net_check_at) >= 1.2:
                    last_net_check_at = now
                    net_res = network_guard.check_and_recover(
                        runtime,
                        frame,
                        fishing_vision=fishing_vision,
                        adapter=adapter,
                        require_visual_hint=True,
                        dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                    )
                    if net_res.fatal:
                        _stop_walking()
                        network_error_reason = net_res.message
                        stop_reason = net_res.message
                        break
                    if net_res.status == "stopped" or runtime.stopped:
                        _stop_walking()
                        return False
                    if net_res.recovered:
                        _stop_walking()
                        if not patrol_only and fishing_vision.tool_tab_ready:
                            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                return False
                        self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                        prev_motion_frame = None
                        stall_ticks = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue

                if not patrol_only and (now - last_bag_check_at) >= 8.0:
                    last_bag_check_at = now
                    if (
                        runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True)
                        is not None
                    ):
                        _stop_walking()
                        stop_reason = "背包已满或钓具异常"
                        runtime.log("检测到背包已满或钓具状态提示，河鱼巡逻自动钓鱼安全停止。")
                        break

                # 2. Lingering dialogue / overeat choice / blocking modal cleanup
                d_hit = detector.detect(frame)
                if d_hit is not None:
                    _stop_walking()
                    if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                        pass
                    else:
                        runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    stall_grace_until = task_time.monotonic() + 1.5
                    continue

                friend_popup_hint = (now >= social_popup_cooldown_until) and has_fishing_social_popup(frame)
                if (not patrol_only and hud_checkable and not is_idle_hud(fishing_vision, frame)) or friend_popup_hint:
                    _stop_walking()
                    runtime.sleep(0.20)
                    rechk = runtime.capture()
                    if not runtime.stopped and self._dismiss_stuck_map_overlay(runtime, rechk):
                        prev_motion_frame = None
                        stall_ticks = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue
                    if rechk is not None and (not is_idle_hud(fishing_vision, rechk) or friend_popup_hint):
                        pop_res = dismiss_fishing_blocking_popup(runtime, rechk)
                        cleared = pop_res[0] if isinstance(pop_res, tuple) else bool(pop_res)
                        if cleared:
                            self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                            prev_motion_frame = None
                            stall_ticks = 0
                            stall_grace_until = task_time.monotonic() + 2.0
                            continue
                        if is_idle_hud(fishing_vision, rechk):
                            social_popup_cooldown_until = task_time.monotonic() + 4.0
                            non_idle_hud_streak = 0
                            frame = rechk
                        elif is_cast_line_active(fishing_vision, rechk):
                            non_idle_hud_streak = 0
                            retract_attempts += 1
                            retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=2.4, retries=1)
                            if retract_attempts >= 2:
                                runtime.sleep(1.0)
                                retract_attempts = 0
                            prev_motion_frame = None
                            continue
                        else:
                            # Never hang forever if an unrecognized overlay hid HUD or the rod got unequipped!
                            non_idle_hud_streak += 1
                            if non_idle_hud_streak == 6:
                                runtime.log("主界面图标连续异常不可见，尝试按 Esc 关闭未知浮层。", detail=True)
                                runtime.press_key("esc", post_delay=0.45)
                            elif non_idle_hud_streak >= 10:
                                runtime.log("主界面仍未恢复，尝试按 Esc 并重新切出鱼竿恢复挂机。", detail=True)
                                runtime.press_key("esc", post_delay=0.35)
                                if fishing_vision.tool_tab_ready:
                                    ensure_fishing_rod_equipped(runtime, adapter, fishing_vision)
                                self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
                                non_idle_hud_streak = 0
                                prev_motion_frame = None
                                motion_ref_at = 0.0
                                motion_ref_thumb = None
                                stall_grace_until = task_time.monotonic() + 2.0
                                continue
                            runtime.sleep(0.35)
                            continue
                else:
                    retract_attempts = 0
                    non_idle_hud_streak = 0

                # 3. Keep sprint OFF when stopped (straight-line sprint is gated in step 9) and check hunger
                if not walking:
                    last_sprint_chk_at, sprint_engaged = self._sync_sprint_state(
                        runtime, adapter, frame, False, now, last_sprint_chk_at
                    )

                if not patrol_only:
                    can_cont, eat_inc, frame = self._ensure_stamina(
                        runtime,
                        adapter,
                        food_vision,
                        frame,
                        auto_eat=auto_eat,
                        fishing_vision=fishing_vision,
                        dialogue_detector=detector,
                    )
                    if getattr(self, "_last_stamina_released", False):
                        walking = False
                    eats += eat_inc
                    if not can_cont:
                        stop_reason = "体力不足或餐食耗尽"
                        break
                    if eat_inc > 0:
                        prev_motion_frame = None
                        stall_ticks = 0
                        stall_grace_until = task_time.monotonic() + 2.5
                        continue

                # 4. Periodic gentle top-down pitch keep-down
                if (now - last_pitch_keep_at) >= 6.0:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                # 5. Segment river pools & inner grass island ring
                segment_start = wall_time.monotonic()
                water_mask, island_mask = segment_river_water_and_island(
                    frame, water_side=water_side, tracker=river_tracker
                )
                # Commit only here. A zoomed cast or bite frame cannot change a stop's tuning.
                previous_profile = profile
                profile = environment.select()
                night_snow = environment.env_mode == "active" and profile.name == "night_snow_ground"
                # Adjacent snow phases share the live mask and cast safeguards.
                # Only stop for a change of surface, never for a colour vote alone.
                pending_evening = environment.pending in EVENING_SNOW_NAMES
                if (environment.env_mode == "active" and environment.pending is not None
                        and pending_evening != profile.warm_snow):
                    _stop_walking()
                    fish_confirm_streak = 0
                    _reset_motion()
                    snow_handover_frames += 1
                    if snow_handover_frames <= 3:
                        runtime.sleep(.06)
                        continue
                    # Alternating votes can't hold the patrol in a permanent
                    # brake loop. Reobserve from a new angle without walking.
                    snow_handover_frames = 0
                    relative_camera(runtime.controller, -110 if water_side == "left" else 110, 0)
                    verify_bank = True
                    runtime.sleep(.06)
                    continue
                snow_handover_frames = 0
                if profile.warm_snow and now - last_snow_light_log >= 20.0:
                    last_snow_light_log = now
                    if profile is previous_profile:
                        runtime.log(
                            f"积雪光照跟踪 env_profile={profile.name} (water={cv2.countNonZero(water_mask)/water_mask.size:.3f}, "
                            f"pending={environment.pending}, votes={environment.streak}, "
                            + ("scans={scans}, detected={detected}, castable={castable}, ".format(**dim_counts) if profile.dim_snow else "")
                            + f"{environment.evidence})",
                            detail=True,
                        )
                    dim_counts = dict(scans=0, detected=0, castable=0)
                night_recovery = environment.recovery
                night_patrol = profile.night_patrol
                regular_night = night_patrol if not night_recovery else None
                cv_retry = night_recovery.cv_retry_s if night_recovery else profile.cv_retry_s
                if profile is not previous_profile:
                    cv_retry_after = retry_after = 0.0
                    night_cv_failed_at = -math.inf
                    night_cv_retry_after = 0.0
                    night_idle_frames = 0
                    just_fished = just_fished_view = None
                    last_cool_bank_at, last_cool_bank_side = -math.inf, None
                    if profile.dim_snow or previous_profile.dim_snow:
                        dim_counts = dict(scans=0, detected=0, castable=0)
                        fish_confirm_streak = 0
                        pool_step_thumb = None
                    if profile.warm_snow or previous_profile.warm_snow:
                        snow_vision = None
                        patrol_rejected_spots.clear()
                        lost_water_ticks = good_plan_streak = 0
                    next_crop_at = search_start + (profile.crop_after_s or math.inf)
                    runtime.log(
                        f"河鱼环境切换 env_profile={profile.name} (from={previous_profile.name}, "
                        f"{environment.evidence})", detail=True,
                    )
                if environment.env_mode == "shadow" and last_shadow != environment.proposed:
                    last_shadow = environment.proposed
                    runtime.log(f"河鱼环境 shadow env_profile={profile.name} ({environment.evidence})", detail=True)
                segment_end = wall_time.monotonic()
                near_wf_now = has_near_side_waterfall(
                    frame, water_mask, water_side, snow_ground=profile.snow_ground,
                )
                waterfall_end = wall_time.monotonic()
                eff_bank_offset = bank_offset_px + (50.0 if near_wf_now else 0.0)
                plan = plan_river_ring_contour(
                    island_mask,
                    water_mask,
                    water_side=water_side,
                    bank_offset_px=eff_bank_offset,
                )

                # Resolve high-risk geometry before the expensive fish scan, while
                # the frame still describes the position where W is being held.
                cur_w_strip, cur_inl_strip = _side_water_strip_ratio(water_mask, water_side)
                cur_inl_low = _inland_lower_water_ratio(water_mask, water_side)
                corner = _is_river_bank_corner(water_mask, plan, cur_inl_low)
                fork_ahead = _river_fork_ahead(water_mask, plan)
                # A capped post blocks forward travel. Only a flanked dry lane
                # also warrants the divider retreat; a distant pool is neither.
                bridge_tip = night_snow and night_snow_bridge_tip(frame, water_mask)
                divider = _has_river_divider(water_mask)
                bridge_warning = divider and (
                    bridge_tip or (not corner and cur_w_strip >= .18
                                   and (cur_inl_strip >= .10 or cur_inl_low >= .18))
                )
                bridge_guard = now < bridge_guard_until or fork_ahead or verify_bank or bridge_tip
                facing_lake_wall_now = bridge_tip or is_facing_river_wall(water_mask)
                scan_start = wall_time.monotonic()
                if night_snow:
                    plan_seconds += scan_start - segment_start
                cur_thumb = _scene_thumb(frame)
                if patrol_rejected_spots:
                    # A screen-space veto is valid only while the scene stays put.
                    if rejected_view is not None and cur_thumb is not None and float(np.mean(np.abs(cur_thumb - rejected_view))) >= 5.0:
                        patrol_rejected_spots.clear()
                    else:
                        patrol_rejected_spots = [spot for spot in patrol_rejected_spots if spot[2] > now]
                fishes = []
                # 6. Spot & clear all reachable river fish in current pool view
                # A stopped turn can put a near fish broadside for just one frame.
                normal_scan = (
                    plan is not None and not facing_lake_wall_now and not bridge_warning and not corner
                    and abs(plan.bearing_deg) <= 55.0 and plan.player_water_dist_px <= 190.0
                    and (not walking or plan.ahead_corridor_water_ratio < 0.45)
                )
                # A recovered, stationary snow bank may already have a fish
                # broadside. Scan before W advances past it. Keep movement and
                # sprint under their existing bridge and lane checks.
                snow_bank_scan = (
                    profile.snow_ground and verify_bank and not walking and normal_scan
                    and not (fork_ahead or near_wf_now or stall_ticks or consecutive_stalls)
                    and not divider
                    and ((night_snow and cur_w_strip >= .14 and plan.ahead_corridor_water_ratio < .26) or (
                        plan.water_ratio >= .16 and cur_w_strip >= .25
                        and cur_inl_strip < .06 and cur_inl_low < .08
                        and abs(plan.bearing_deg) <= 24 and abs(plan.preview_bearing_deg) <= 30
                        and 25 <= plan.player_water_dist_px <= 110 and plan.ahead_corridor_water_ratio < .25
                    ))
                )
                snow_turn_scan = (
                    profile.snow_ground and not walking and plan is not None
                    and (corner or abs(plan.bearing_deg) > 55) and now >= next_bend_scan
                    and not (fork_ahead or bridge_warning or near_wf_now or facing_lake_wall_now
                             or stall_ticks or consecutive_stalls)
                    and plan.water_ratio >= .18 and cur_w_strip >= .32 and cur_inl_low < .06
                    and 26 <= plan.player_water_dist_px <= 85 and not divider
                )
                bend_scan = snow_turn_scan or (
                    not normal_scan and not walking and plan is not None and now >= next_bend_scan
                    and (corner or abs(plan.bearing_deg) > 55.0) and plan.player_water_dist_px <= 85.0
                    and not (bridge_guard or bridge_warning or near_wf_now or stall_ticks or consecutive_stalls)
                    and not (facing_lake_wall_now and not corner)
                    and cur_inl_low < 0.10 and not divider
                )
                scan_due = (
                    (not verify_bank or snow_bank_scan or snow_turn_scan) and not (walking and fork_ahead)
                    and not patrol_only and (normal_scan or bend_scan) and now >= skip_fish_until
                    and plan is not None and plan.water_ratio >= 0.08 and stall_ticks < 3
                )
                search_frames += 1
                search_walk += int(walking)
                search_sprints += int(walking and sprint_engaged)
                if profile.snow_ground:
                    snow_guards += int(bridge_guard or bridge_warning)
                # Bank verification suppresses scans, while the motion detector
                # only runs during W. Count actual idle patrol frames, not cast time.
                if not night_patrol or walking or scan_due or patrol_only:
                    night_idle_frames = 0
                else:
                    if not night_idle_frames:
                        night_idle_since = now
                    night_idle_frames += 1
                if scan_due:
                    search_scans += 1
                    crop_scan = (
                        now >= next_crop_at and normal_scan and target_quality != "gold_only"
                        and (walking or (profile.dim_snow and snow_bank_scan))
                        and (not bridge_guard or (night_snow and snow_bank_scan and now >= bridge_guard_until))
                        and not (near_wf_now or stall_ticks or consecutive_stalls)
                        and abs(plan.bearing_deg) <= 23 and abs(plan.preview_bearing_deg) <= 28
                        and plan.ahead_corridor_water_ratio < 0.24 and cur_w_strip >= 0.14
                        and cur_inl_strip < 0.08 and cur_inl_low < 0.12
                    )
                    if crop_scan:
                        next_crop_at = now + profile.crop_interval_s
                    if bend_scan:
                        next_bend_scan = now + 0.55
                    def near_bend_fish(f: FishShadow) -> bool:
                        return (
                            f.dist_to_player <= 310 and _river_cast_reach_ratio(f.cx, f.cy) <= 0.76
                            and (f.is_gold or f.source == "ai_fish" or (f.area_px >= 140 and f.peak_contrast >= 32))
                        )

                    fishes = _find_castable_fish(
                        frame,
                        water_mask,
                        [(rx, ry) for (rx, ry, _) in patrol_rejected_spots],
                        70.0,
                        patrol_crop=crop_scan,
                    )
                    if bend_scan:
                        fishes = [f for f in fishes if near_bend_fish(f)]
                    if night_snow:
                        scan_seconds += wall_time.monotonic() - scan_start
                    if runtime.stopped:
                        return False
                    if profile.name == "day_rain" and profile.rain_confirm_frames > 1 and fishes:
                        stable = (not walking and profile is previous_profile and now != last_pitch_keep_at
                                  and not stall_ticks and tick_gap < .75)
                        checked, positions = confirm_rain_fish(
                            fishes, prior_rain, frames=profile.rain_confirm_frames,
                            radius=profile.rain_radius_px, stable=stable,
                        )
                        if not stable:
                            checked = [f for f in checked if f.source.startswith("ai_")]
                        if not checked and _ready_river_targets(fishes):
                            fish_confirm_streak = 0
                            if walking or (stable and prior_waits < profile.rain_confirm_frames - 1):
                                _stop_walking()
                                if stable:
                                    rain_positions, rain_waits = positions, prior_waits + 1
                                if bend_scan:
                                    next_bend_scan = now
                                runtime.sleep(.06)
                                continue
                        elif stable and checked and not checked[0].source.startswith("ai_"):
                            fish_confirm_streak = 1
                        fishes = checked
                    if fishes:
                        ready = _ready_river_targets(fishes)
                        if live_dbg._is_active():
                            live_dbg.emit(
                                "spot", scan_ms=round((wall_time.monotonic() - scan_start) * 1000),
                                ready=len(ready), candidates=len(fishes), walking=walking,
                                glow=_safe_is_sprinting(frame), rejected=len(patrol_rejected_spots),
                            )
                        if not ready:
                            fish_confirm_streak = 0
                        else:
                            lead_fish = ready[0]
                            lead_reach = _river_cast_reach_ratio(lead_fish.cx, lead_fish.cy)
                            fish_confirm_streak += 1
                            instant_lock = (
                                (lead_fish.source in ("ai_fish", "ai_gold") and lead_reach <= 0.94)
                                or (
                                    lead_fish.source in ("river_cv", "river_gold")
                                    and lead_reach <= 0.92
                                    and lead_fish.peak_contrast >= 26.0
                                    and lead_fish.area_px >= 80
                                )
                            )
                            if fish_confirm_streak == 1 and not instant_lock:
                                _stop_walking()
                                runtime.sleep(0.045)
                                continue
                            if fish_confirm_streak >= 2 or instant_lock:
                                was_walking_before_stop = walking
                                fish_confirm_streak = 0
                                _stop_walking()
                                if was_walking_before_stop:
                                    runtime.sleep(0.045)

                                # Stationary multi-fish clearing loop at this stop
                                body_facing = "up"
                                stop_casts_here = 0
                                stop_catches_here = 0
                                stepped_to_lip_here = False
                                stop_no_reticle_cnt = 0
                                cancelled_here = 0
                                snow_cv_pause_until = 0.
                                empty_stop_view = False
                                stop_rejected_xy: list[tuple[float, float]] = [
                                    (rx, ry) for (rx, ry, exp) in patrol_rejected_spots if exp > now
                                ]
                                exhausted_recoveries = 0
                                stop_aborted = False
                                reuse_entry_scan = not was_walking_before_stop

                                # Cancellations do not count as casts. Bound them independently
                                # so shifting false positives cannot starve patrol recovery.
                                while stop_casts_here < max_spot_casts and not runtime.stopped:
                                    if cancelled_here >= 4:
                                        break
                                    reached_now = _check_stop_reached()
                                    if reached_now is not None:
                                        stop_reason = reached_now
                                        stop_aborted = True
                                        break

                                    if reuse_entry_scan:
                                        spot_frame = frame
                                        w_spot = water_mask
                                        cand_valid = ready
                                        reuse_entry_scan = False
                                    else:
                                        spot_frame = runtime.capture()
                                        if spot_frame is None:
                                            break

                                        now_spot = task_time.monotonic()
                                        if stop_catches_here > 0 or (now_spot - last_bag_check_at) >= 8.0:
                                            last_bag_check_at = now_spot
                                            if (
                                                runtime.find_text(
                                                    BAG_FULL_KEYWORDS,
                                                    roi=CENTER_TOAST_ROI,
                                                    frame=spot_frame,
                                                    ignore_case=True,
                                                )
                                                is not None
                                            ):
                                                stop_reason = "背包已满或钓具异常"
                                                runtime.log("检测到背包已满或钓具状态提示，河鱼巡逻自动钓鱼安全停止。")
                                                stop_aborted = True
                                                break

                                        can_c, eat_now, spot_frame = self._ensure_stamina(
                                            runtime,
                                            adapter,
                                            food_vision,
                                            spot_frame,
                                            auto_eat=auto_eat,
                                            fishing_vision=fishing_vision,
                                            dialogue_detector=detector,
                                        )
                                        eats += eat_now
                                        if not can_c:
                                            stop_reason = "体力不足或餐食耗尽"
                                            stop_aborted = True
                                            break
                                        if eat_now > 0:
                                            spot_frame = runtime.capture()
                                            if spot_frame is None:
                                                break

                                        if (stop_casts_here > 0 and environment.env_mode == "active"
                                                and snow_light_changed(spot_frame, profile)):
                                            # End only this stop. Fresh, unzoomed patrol frames
                                            # must confirm the change before the next cast.
                                            break
                                        w_spot = segment_river_water(
                                            spot_frame, water_side=water_side, tracker=river_tracker
                                        )
                                        cand_valid = _find_castable_fish(
                                            spot_frame, w_spot, stop_rejected_xy, 62.0,
                                            patrol_crop=crop_scan and not (stop_casts_here or cancelled_here),
                                        )
                                        # Braking changes the view. Reapply the readiness test
                                        # and prefer reachable fish throughout a multi-catch stop.
                                        cand_valid = _ready_river_targets(cand_valid)
                                        if bend_scan:
                                            cand_valid = [f for f in cand_valid if near_bend_fish(f)]
                                    if profile.snow_ground and task_time.monotonic() < snow_cv_pause_until:
                                        cand_valid = [f for f in cand_valid if f.is_gold or f.source != "river_cv"]
                                    if (night_snow and stop_catches_here and just_fished is not None
                                            and task_time.monotonic() < retry_after):
                                        # Toast animation changes the scene thumbnail even
                                        # at one stationary stop. Exclude only the old body.
                                        cand_valid = [f for f in cand_valid if f.is_gold
                                                      or math.dist((f.cx, f.cy), just_fished) > 32.]
                                    if not cand_valid:
                                        empty_stop_view = True
                                        break

                                    target_fish = cand_valid[0]
                                    # If targeting a far-bank fish (5th-6th tile across the 6-tile river),
                                    # step cleanly up to the grass bank lip once so the 6m rod reaches the
                                    # far bank without losing ~0.5 tiles to our patrol bank offset.
                                    reach_now = _river_cast_reach_ratio(float(target_fish.cx), float(target_fish.cy))
                                    level_far_bank = (
                                        reach_now >= 0.78
                                        and (295.0 <= float(target_fish.cy) <= 495.0)
                                        and (not is_facing_river_wall(w_spot))
                                    )
                                    if (
                                        not bend_scan and not snow_bank_scan and not stepped_to_lip_here
                                        and water_side in ("left", "right")
                                        and (reach_now >= 0.90 or level_far_bank)
                                        and w_spot is not None
                                        and w_spot.size > 0
                                    ):
                                        fh_s, fw_s = w_spot.shape[:2]
                                        sy0, sy1 = int(fh_s * 0.54), int(fh_s * 0.66)
                                        cx_s = fw_s // 2
                                        lip_w = max(18, int(fw_s * 0.032))  # ~40px right beside feet
                                        lip_roi = (
                                            w_spot[sy0:sy1, max(0, cx_s - lip_w) : cx_s]
                                            if water_side == "left"
                                            else w_spot[sy0:sy1, cx_s : min(fw_s, cx_s + lip_w)]
                                        )
                                        # Do not step sideways along a dry divider. Require a
                                        # real pool directly beyond the short lip approach.
                                        lip_outer = (
                                            w_spot[sy0:sy1, cx_s - 4 * lip_w : cx_s - lip_w]
                                            if water_side == "left"
                                            else w_spot[sy0:sy1, cx_s + lip_w : cx_s + 4 * lip_w]
                                        )
                                        if (
                                            lip_roi.size and float(np.mean(lip_roi > 0)) < 0.15
                                            and lip_outer.size and float(np.mean(lip_outer > 0)) >= 0.35
                                        ):
                                            stepped_to_lip_here = True
                                            lip_key = "left" if water_side == "left" else "right"
                                            self._hold_keys_timed(adapter, (lip_key,), 0.20)
                                            body_facing = lip_key
                                            runtime.sleep(0.06)
                                            spot_frame = runtime.capture()
                                            if spot_frame is None:
                                                break
                                            w_spot = segment_river_water(
                                                spot_frame, water_side=water_side, tracker=river_tracker
                                            )
                                            cand_re = _find_castable_fish(
                                                spot_frame, w_spot, stop_rejected_xy, 62.0
                                            )
                                            cand_re = _ready_river_targets(cand_re)
                                            if profile.snow_ground and task_time.monotonic() < snow_cv_pause_until:
                                                cand_re = [f for f in cand_re if f.is_gold or f.source != "river_cv"]
                                            if not cand_re:
                                                break
                                            target_fish = cand_re[0]

                                    night_far_cv = (night_snow and target_fish.source == "river_cv"
                                                    and not target_fish.is_gold and abs(target_fish.cx-640) >= 260)
                                    if profile.snow_ground and (_snow_probe_needed(target_fish) or night_far_cv):
                                        # The last step or brake changes projection. Only compare
                                        # two stationary frames, before rotating toward the target.
                                        fresh = runtime.capture()
                                        if fresh is None or runtime.stopped:
                                            break
                                        # The first sprint-off request may have hit the toggle cooldown.
                                        # Reuse the stationary frame; never blind-toggle or wait on a timer.
                                        if night_far_cv and was_walking_before_stop and not (stop_casts_here or cancelled_here):
                                            last_sprint_chk_at, sprint_engaged = self._sync_sprint_state(
                                                runtime, adapter, fresh, False, task_time.monotonic(), last_sprint_chk_at,
                                            )
                                            if sprint_engaged:
                                                break
                                        fresh_w = segment_river_water(
                                            fresh, water_side=water_side, tracker=river_tracker,
                                        )
                                        local_body = None
                                        if (night_snow and target_quality == "all" and not bend_scan
                                                and target_fish.source == "river_cv" and not target_fish.is_gold
                                                and not stop_rejected_xy and not cancelled_here and not stop_catches_here):
                                            local_body = _night_snow_local_match(fresh, fresh_w, target_fish)
                                        if (local_body is not None and _ready_river_targets([local_body])
                                                and self._is_castable_river_fish(local_body, fresh_w, water_side)):
                                            checks = [local_body]
                                        else:
                                            checks = _ready_river_targets(_find_castable_fish(
                                                fresh, fresh_w, stop_rejected_xy, 62.0,
                                            ))
                                        matches = [
                                            f for f in checks
                                            if (not bend_scan or near_bend_fish(f))
                                            and (f.is_gold or f.source != "river_cv"
                                                 or task_time.monotonic() >= snow_cv_pause_until)
                                            and (not _snow_probe_needed(f)
                                                 or math.hypot(f.cx - target_fish.cx, f.cy - target_fish.cy) <= 36.)
                                        ]
                                        if (night_snow and target_fish.source == "river_cv" and not target_fish.is_gold
                                                and target_fish.peak_contrast < 24.):
                                            # Require the same compact weak shadow after braking.
                                            # Do not accept a different dark patch across a shade line.
                                            matches = [f for f in matches if f.is_gold or f.source != "river_cv"
                                                       or (math.hypot(f.cx-target_fish.cx, f.cy-target_fish.cy) <= 18.
                                                           and .45*target_fish.area_px <= f.area_px <= 2.2*target_fish.area_px)]
                                        if night_far_cv:
                                            matches = [f for f in matches if f.is_gold or f.source != "river_cv"
                                                       or abs(f.cx-640) < 260
                                                       or math.hypot(f.cx-target_fish.cx, f.cy-target_fish.cy) <= 23.]
                                        if not matches:
                                            runtime.log(
                                                f"积雪停步复核未见稳定鱼影 {target_fish.source} "
                                                f"({target_fish.cx:.0f},{target_fish.cy:.0f})，继续巡逻。", detail=True,
                                            )
                                            break
                                        spot_frame, w_spot, target_fish = fresh, fresh_w, matches[0]

                                    body_facing = self._face_fish_in_place(
                                        runtime, adapter, target_fish, body_facing
                                    )
                                    if runtime.stopped:
                                        return False

                                    gold_tag = "金边高品质" if target_fish.is_gold else ""
                                    if not (stop_casts_here or cancelled_here) and search_frames:
                                        search_s = task_time.monotonic() - search_start
                                        if search_s >= 10.0 or night_snow:
                                            snow_detail = ""
                                            if profile.snow_ground:
                                                snow_detail = (
                                                    f" 积雪转向帧={snow_turns}，桥岸保护帧={snow_guards}，"
                                                    f"请求冲刺帧={snow_sprint_requests}。"
                                                )
                                            if night_snow:
                                                snow_detail += (
                                                    f" 分割规划={plan_seconds:.3f}s，巡逻扫鱼={scan_seconds:.3f}s，"
                                                    f"退桥脱困={escape_seconds:.3f}s，低水寻岸={lost_seconds:.3f}s，"
                                                    f"转向解卡={turn_seconds:.3f}s。"
                                                )
                                            runtime.log(
                                                f"河鱼寻鱼间隔 {search_s:.1f}s：巡逻={search_frames}帧，"
                                                f"前进={search_walk}，冲刺={search_sprints}，扫描={search_scans}。{snow_detail}",
                                                detail=True,
                                            )
                                        search_frames = search_walk = search_scans = search_sprints = 0
                                        snow_turns = snow_guards = snow_sprint_requests = 0
                                        plan_seconds = scan_seconds = escape_seconds = 0.
                                        lost_seconds = turn_seconds = 0.
                                    runtime.log(
                                        f"锁定{gold_tag}河鱼鱼影（位置 {int(target_fish.cx)},{int(target_fish.cy)}，来源 {target_fish.source}），闭环瞄准抛竿。",
                                        detail=True,
                                    )

                                    snow_cast = profile.snow_ground
                                    aim_target = target_fish
                                    if snow_cast:
                                        if snow_vision is None:
                                            snow_vision = _SnowBankVision()
                                        aim_target = snow_vision.begin_cast(
                                            target_fish, body_facing, water_side, target_quality,
                                            warm_snow=profile.warm_snow, dim_snow=profile.dim_snow, night_snow=night_snow,
                                        )
                                    _aim_wm_cache: list[np.ndarray | None] = [None]
                                    _aim_wm_calls = [0]

                                    def _cancel_bank(img: np.ndarray) -> tuple[int, int] | None:
                                        wm = segment_river_water(
                                            img, water_side=water_side, tracker=river_tracker, aiming=True,
                                        )
                                        return _river_cancel_bank(
                                            wm, water_side, snow_frame=img if snow_cast else None,
                                            warm_snow=profile.warm_snow, dim_snow=profile.dim_snow, night_snow=night_snow,
                                        )

                                    def _live_river_detector(aim_img: np.ndarray) -> list[FishShadow]:
                                        # Holding LMB freezes the aiming camera after initial zoom settle;
                                        # cache `water_mask` once we have a healthy mask (>=4% water) so
                                        # one brief glare frame can never lock an empty mask for 4.5s!
                                        _aim_wm_calls[0] += 1
                                        first_snow_scan = snow_cast and snow_vision.initial is not None
                                        if first_snow_scan:
                                            snow_vision.initial = None
                                        cached = _aim_wm_cache[0]
                                        cached_px = int(np.count_nonzero(cached)) if cached is not None else 0
                                        if cached is None or _aim_wm_calls[0] <= 3 or cached_px < 35000:
                                            wm_try = segment_river_water(
                                                aim_img, water_side=water_side, tracker=river_tracker, aiming=True
                                            )
                                            if int(np.count_nonzero(wm_try)) >= max(12000, int(cached_px * 0.55)):
                                                _aim_wm_cache[0] = wm_try
                                                cached = wm_try
                                            elif cached is None:
                                                cached = wm_try
                                        if first_snow_scan and cached is not None:
                                            # Use only a single well-defined body in the actual pool.
                                            # Ambiguity, foam and the water's edge use the full detector.
                                            edge = snow_vision.edge_body
                                            outward = snow_vision.outward
                                            shift = min(155., max(0., (aim_target.cx-640)*outward*.40))
                                            centre = (aim_target.cx-outward*shift, aim_target.cy)
                                            bodies = [edge] if edge is not None else snow_pool_bodies(
                                                aim_img, centre, 130, warm=profile.warm_snow, dim=profile.dim_snow,
                                            )
                                            if len(bodies) == 1:
                                                f = bodies[0]
                                                x, y = round(f.cx), round(f.cy)
                                                if (190 <= y <= 510 and 205 <= x <= 1075
                                                        and (x-640)*outward <= 385 and abs(f.cy-aim_target.cy) <= 135
                                                        and -90 <= (aim_target.cx-f.cx)*outward <= 270
                                                        and f.peak_contrast >= (8 if night_snow else 26) and f.area_px >= 150
                                                        and np.mean(cached[y-48:y+49, x-48:x+49] > 0) >= .90
                                                        and cached[y, x] and (edge is not None or abs(x-640) >= 65)):
                                                    if edge is not None:
                                                        runtime.log(f"积雪首圈边缘复瞄 鱼体=({x},{y})", detail=True)
                                                    return [f]
                                        return detect_river_fish(
                                            aim_img,
                                            water_mask=cached,
                                            water_side=water_side,
                                            tracker=river_tracker,
                                            max_y=540,
                                            aiming=True,
                                        )

                                    aim_trace = [] if live_dbg._is_active() else None
                                    aim_start = wall_time.monotonic()
                                    aim_res = aim_and_cast_reticle(
                                        runtime,
                                        adapter,
                                        snow_vision if snow_cast else coastal_vision,
                                        fishing_vision,
                                        mode="strict",
                                        initial_target=aim_target,
                                        ocean_side=water_side,
                                        fallback_hold_s=0.18,
                                        timeout_s=profile.aim_timeout_s,
                                        target_quality=target_quality,
                                        fish_detector=_live_river_detector,
                                        cancel_direction="river",
                                        river_cancel_bank=_cancel_bank,
                                        river_cool_day=profile.confirm_fast_hit,
                                        river_trace=aim_trace,
                                        tracker=river_tracker,
                                        abort_check=stop_ctrl.make_duration_abort_check(),
                                    )
                                    live_dbg.emit(
                                        "aim_done",
                                        aim_ms=round((wall_time.monotonic() - aim_start) * 1000),
                                        steps=aim_trace, ring=aim_res.ring_diag, same_stop=stop_catches_here,
                                        status=aim_res.status,
                                        cancel_reason=aim_res.cancel_reason,
                                        cancel_no_red=aim_res.cancel_no_red,
                                        target_xy=[round(target_fish.cx, 1), round(target_fish.cy, 1)],
                                        source=target_fish.source,
                                        facing=body_facing,
                                        drop_xy=list(aim_res.drop_xy) if aim_res.drop_xy else None,
                                    )
                                    live_dbg.save_frame(
                                        f"aim_{aim_res.status}",
                                        aim_res.aim_frame if aim_res.aim_frame is not None else spot_frame,
                                        fishes=[target_fish],
                                        extra_text=f"reason={aim_res.cancel_reason} face={body_facing} drop={aim_res.drop_xy}",
                                    )
                                    if aim_res.status == "stopped" or runtime.stopped:
                                        return False
                                    if (
                                        aim_res.status == "cancelled"
                                        and aim_res.cancel_reason == "duration_reached"
                                    ):
                                        stop_reason = stop_ctrl.duration_reason_label()
                                        stop_aborted = True
                                        break

                                    if aim_res.status == "cancelled":
                                        cancelled_here += 1
                                        if (profile.snow_ground and not night_snow and target_fish.source == "river_cv"
                                                and not target_fish.is_gold
                                                and aim_res.cancel_reason in ("on_target_miss", "out_of_range")):
                                            snow_cv_pause_until = task_time.monotonic() + 1.6
                                        runtime.log(
                                            f"河鱼瞄准取消：{aim_res.cancel_reason}，来源={target_fish.source}，"
                                            f"耗时={wall_time.monotonic() - aim_start:.2f}s。", detail=True,
                                        )
                                        live_dbg.sample("cancel", aim_res.aim_frame)
                                        stop_rejected_xy.append((target_fish.cx, target_fish.cy))
                                        rejected_view = _scene_thumb(spot_frame)
                                        patrol_rejected_spots.append((target_fish.cx, target_fish.cy, task_time.monotonic() + 6.0))
                                        if aim_res.cancel_reason == "no_reticle":
                                            toast_chk_f = aim_res.aim_frame if aim_res.aim_frame is not None else aim_res.frame
                                            if toast_chk_f is not None and (
                                                runtime.find_text(
                                                    COOP_VITALITY_KEYWORDS,
                                                    roi=CENTER_TOAST_ROI,
                                                    frame=toast_chk_f,
                                                    ignore_case=True,
                                                )
                                                is not None
                                            ):
                                                stop_reason = "联机生机值已耗尽"
                                                runtime.log("检测到「联机生机值已耗尽」，当前客星已达采钓上限，河鱼巡逻自动钓鱼安全停止。")
                                                stop_aborted = True
                                                break
                                        if aim_res.cancel_reason == "no_reticle" or aim_res.cancel_no_red:
                                            _restore_patrol_pitch()
                                            if runtime.stopped:
                                                return False
                                            # Leave an unresolved line to the patrol HUD guard
                                            # instead of starting another hold at this stop.
                                            if hud_checkable and not is_idle_hud(fishing_vision, aim_res.frame):
                                                break
                                        if regular_night and target_fish.source == "river_cv" and not target_fish.is_gold:
                                            blocked = aim_res.cancel_reason in ("no_reticle", "stuck_on_red")
                                            if night_snow or blocked:
                                                # A single miss excludes its location. A cluster of failures
                                                # across different marks warrants moving on; AI/gold stay live.
                                                failed_at = task_time.monotonic()
                                                repeated = failed_at - night_cv_failed_at <= regular_night.cv_repeat_window_s
                                                night_cv_failed_at = failed_at
                                                if blocked or repeated:
                                                    brief, extended = regular_night.cv_retry_s
                                                    night_cv_retry_after = failed_at + (extended if repeated else brief)
                                                continue
                                        if aim_res.cancel_reason == "no_reticle":
                                            if target_fish.source == "river_cv" and cv_retry and not (
                                                night_recovery and target_fish.is_gold
                                            ):
                                                # Turning moves the same crown out of the screen-space
                                                # veto. Let patrol resume without escalating a CV miss
                                                # into a navigation stall. AI and gold remain eligible.
                                                failed_at = task_time.monotonic()
                                                brief, extended = cv_retry
                                                repeated = cv_retry_after > 0 and failed_at < cv_retry_after + extended
                                                cv_retry_after = failed_at + (extended if repeated else brief)
                                                continue
                                            stop_no_reticle_cnt += 1
                                            if stepped_to_lip_here and water_side in ("left", "right"):
                                                pullback_key = "right" if water_side == "left" else "left"
                                                self._hold_keys_timed(adapter, (pullback_key,), 0.18)
                                                stepped_to_lip_here = False
                                            else:
                                                self._hold_keys_timed(adapter, ("backward",), 0.16)
                                            runtime.sleep(0.04)
                                            if stop_no_reticle_cnt >= 2 and stop_catches_here == 0:
                                                break
                                        continue

                                    if aim_res.status == "stamina":
                                        if night_snow:
                                            runtime.log(f"夜雪瞄准因体力中断，来源={target_fish.source}，"
                                                        f"耗时={wall_time.monotonic()-aim_start:.2f}s。", detail=True)
                                        outcome, rec_frame = "stamina", aim_res.frame
                                    else:
                                        stop_casts_here += 1
                                        casts += 1
                                        if night_patrol:
                                            night_cv_failed_at = -math.inf
                                            night_cv_retry_after = 0.0
                                        outcome, rec_frame = self._finish_river_cast_and_reel(
                                            runtime,
                                            adapter,
                                            fishing_vision,
                                            detector,
                                            food_vision,
                                            bite_timeout=bite_timeout,
                                            reel_timeout=reel_timeout,
                                            record_harvest=record_harvest,
                                            harvest_counts=harvest_counts,
                                            cast_idx=casts,
                                            drop_xy=aim_res.drop_xy,
                                            aim_frame=aim_res.aim_frame,
                                            patrol_xy=(round(target_fish.cx), round(target_fish.cy)),
                                            ring_diag=aim_res.ring_diag,
                                            snow_gold=snow_cast and bool(target_fish.is_gold or aim_res.target_is_gold),
                                            water_side=water_side,
                                            tracker=river_tracker,
                                            profile=profile,
                                            duration_expired_fn=(
                                                stop_ctrl.is_duration_reached
                                                if stop_policy.max_duration_seconds > 0.0
                                                else None
                                            ),
                                            network_guard=network_guard,
                                        )

                                    if outcome == "stopped" or runtime.stopped:
                                        return False
                                    if outcome == "duration_reached":
                                        stop_reason = stop_ctrl.duration_reason_label()
                                        stop_aborted = True
                                        break
                                    if outcome == "network_failed":
                                        network_error_reason = self._last_network_error or "网络断线重连失败"
                                        stop_reason = network_error_reason
                                        stop_aborted = True
                                        break
                                    if outcome == "network_recovered":
                                        if fishing_vision.tool_tab_ready:
                                            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                                return False
                                        self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                                        break
                                    if outcome == "stamina":
                                        rec_ok, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                            runtime,
                                            food_vision,
                                            rec_frame,
                                            auto_eat=auto_eat,
                                            exhausted_recoveries=exhausted_recoveries,
                                            reason="抛竿时检测到角色没有力气",
                                            fishing_vision=fishing_vision,
                                            adapter=adapter,
                                            dialogue_detector=detector,
                                        )
                                        if not rec_ok:
                                            stop_reason = "体力不足或餐食耗尽"
                                            stop_aborted = True
                                            break
                                        if ate_ok:
                                            eats += 1
                                        continue

                                    if profile.repeat_guard_s and not target_fish.is_gold and (
                                        outcome in ("caught", "escaped")
                                        or (profile.snow_ground and outcome == "miss")
                                    ):
                                        just_fished = (target_fish.cx, target_fish.cy)
                                        just_fished_view = _scene_thumb(spot_frame)
                                        retry_after = task_time.monotonic() + profile.repeat_guard_s
                                    if outcome == "caught":
                                        catches += 1
                                        stop_catches_here += 1
                                        is_gold_hit = bool(target_fish.is_gold or aim_res.target_is_gold)
                                        if is_gold_hit:
                                            gold_catches += 1
                                        c_name, c_rarity, _ = self._last_catch_info
                                        live_dbg.emit(
                                            "caught",
                                            casts=casts,
                                            catches=catches,
                                            name=c_name,
                                            rarity=c_rarity,
                                            radiant=self._last_catch_radiant,
                                            is_new=self._last_catch_new,
                                        )
                                        if stats_tracker is not None:
                                            stats_tracker.record_catch(
                                                c_name,
                                                is_gold=is_gold_hit,
                                                rarity=c_rarity,
                                                is_radiant=self._last_catch_radiant,
                                                is_new=self._last_catch_new,
                                                red_pauses=0,
                                                casts=casts,
                                                eats=eats,
                                                escaped=escaped,
                                                timeouts=misses,
                                            )
                                        if (
                                            auto_claim_footprints
                                            and footprints_vision is not None
                                            and not runtime.stopped
                                        ):
                                            idle_chk = runtime.capture()
                                            fp_res = maybe_claim_hud_footprints(
                                                runtime,
                                                idle_chk,
                                                footprints_vision,
                                                footprints_state,
                                                adapter=adapter,
                                                now_fn=task_time.monotonic,
                                            )
                                            if fp_res.triggered and not runtime.stopped:
                                                self._pitch_to_top_down(runtime, adapter, steps=5, dy_step=200)
                                    elif outcome == "cast_rejected":
                                        casts = max(0, casts - 1)
                                        stop_rejected_xy.append((target_fish.cx, target_fish.cy))
                                        rejected_view = _scene_thumb(spot_frame)
                                        patrol_rejected_spots.append((target_fish.cx, target_fish.cy, task_time.monotonic() + 6.0))
                                    elif outcome == "escaped":
                                        escaped += 1
                                        if stats_tracker is not None:
                                            stats_tracker.sync(casts=casts, escaped=escaped, timeouts=misses)
                                    else:
                                        misses += 1
                                        stop_rejected_xy.append((target_fish.cx, target_fish.cy))
                                        if night_snow and not target_fish.is_gold and not aim_res.target_is_gold:
                                            # A timeout outlives the stop. Retire just this point until the view moves.
                                            rejected_view = _scene_thumb(spot_frame)
                                            patrol_rejected_spots.append((*stop_rejected_xy[-1], task_time.monotonic() + 6.0))
                                        if stats_tracker is not None:
                                            stats_tracker.sync(casts=casts, escaped=escaped, timeouts=misses)

                                if stop_aborted:
                                    if stop_reason:
                                        runtime.log(f"河鱼巡逻结束（{stop_reason}）。", detail=True)
                                    break

                                # Finished clearing visible fish at this stop -> if we explicitly stepped onto
                                # the bank lip for a far-bank fish, step cleanly back 0.16s to the 1-tile lane.
                                if stepped_to_lip_here and water_side in ("left", "right"):
                                    pullback_key = "right" if water_side == "left" else "left"
                                    self._hold_keys_timed(adapter, (pullback_key,), 0.16)
                                relative_camera(runtime.controller, 0, 160)
                                runtime.sleep(0.02)
                                stop_end_t = task_time.monotonic()
                                if stop_casts_here or cancelled_here:
                                    search_start = stop_end_t
                                    next_crop_at = stop_end_t + (profile.crop_after_s or math.inf)
                                last_pitch_keep_at = stop_end_t
                                last_tick = 0.0
                                if stop_catches_here > 0:
                                    # Only a real catch proves we made genuine progress; failed/cancelled
                                    # stops near a wall/corner must NEVER wipe stall escalation or macro tracking!
                                    _reset_motion(reset_macro=True, grace_s=0.28)
                                    consecutive_stalls = 0
                                    unbroken_stall_streak = 0
                                    unimpeded_walk_s = 0.0
                                    osc_breaks_recent = 0
                                    consec_no_reticle_stops = 0
                                    last_escape_side = ""
                                    last_stall_at = 0.0
                                    consec_lost_water = 0
                                    inland_axis = None
                                    inland_legs = 0
                                    last_cool_bank_side = None
                                    pool_step_thumb = None
                                    pool_backed_off = False
                                    cum_outward_dx = 0.0
                                    # We just scanned this exact stationary view. Resume W from
                                    # a fresh navigation frame without paying for the same scan twice.
                                    skip_fish_until = stop_end_t + (0.24 if empty_stop_view and not stepped_to_lip_here else 0.05)
                                else:
                                    # Keep macro displacement intact & short grace so repeated failed casts
                                    # near a wall/tree never starve the stall detector!
                                    _reset_motion(reset_macro=False, grace_s=0.45)
                                    if stop_no_reticle_cnt > 0:
                                        if (stop_end_t - last_no_reticle_stop_at) <= 18.0:
                                            consec_no_reticle_stops += 1
                                        else:
                                            consec_no_reticle_stops = 1
                                        last_no_reticle_stop_at = stop_end_t
                                        skip_fish_until = stop_end_t + 0.55
                                        if consec_no_reticle_stops >= 2 or stop_no_reticle_cnt >= 2:
                                            consec_no_reticle_stops = 0
                                            runtime.log(
                                                "连续未识别到抛竿落点（疑似贴墙/树冠遮挡），立即触发脱困绕行重对齐。",
                                                detail=True,
                                            )
                                            stall_ticks = 3
                                    else:
                                        skip_fish_until = stop_end_t + 0.45
                                continue
                    else:
                        fish_confirm_streak = 0
                else:
                    fish_confirm_streak = 0

                if live_dbg._is_active():
                    scan_end = wall_time.monotonic()
                    live_dbg.emit(
                        "patrol_frame", gap_ms=round(tick_gap * 1000), walking=walking,
                        capture_ms=round((captured_at - tick_start) * 1000),
                        hud_ms=round((segment_start - captured_at) * 1000),
                        segment_ms=round((segment_end - segment_start) * 1000),
                        waterfall_ms=round((waterfall_end - segment_end) * 1000),
                        plan_ms=round((scan_start - waterfall_end) * 1000),
                        scan_ms=round((scan_end - scan_start) * 1000) if scan_due else None, fish=len(fishes),
                        bend_scan=scan_due and bend_scan,
                        corner=corner, warning=bridge_warning, guard=bridge_guard, fork=fork_ahead,
                        strips=[round(r, 3) for r in (cur_w_strip, cur_inl_strip, cur_inl_low)],
                        glow=_safe_is_sprinting(frame), sprint_prev=sprint_engaged,
                    )
                live_dbg.maybe_patrol_tick(
                    now,
                    frame,
                    water_mask,
                    plan,
                    fishes,
                    walking=walking,
                    stall_ticks=stall_ticks,
                )

                # 7. Reacquire river moat if lost for consecutive frames (with anti-spin dead-end retreat)
                w_ratio_now = plan.water_ratio if plan is not None else float(np.mean(water_mask > 0))
                if (not profile.snow_ground and w_ratio_now < .08
                        and now - last_snow_loss_log >= 5.0 and "warm_tint=" in environment.evidence):
                    last_snow_loss_log = now
                    runtime.log(
                        f"河鱼低水光照复核 env_profile={profile.name} (water={w_ratio_now:.3f}, "
                        f"{environment.evidence})", detail=True,
                    )
                if profile.snow_ground and w_ratio_now < .08:
                    if now - last_snow_loss_log >= 5.0:
                        last_snow_loss_log = now
                        runtime.log(
                            f"积雪岸线复核 env_profile={profile.name} (water={w_ratio_now:.3f}, "
                            f"strip={cur_w_strip:.3f}, verify={verify_bank}, {environment.evidence})",
                            detail=True,
                        )
                    # Never walk on an old mask. Brake on the first sudden
                    # occlusion and demand a fresh view before undoing a stride.
                    if (not night_snow and walking and not lost_water_ticks and last_cool_bank_side == water_side
                            and now - last_cool_bank_at <= 1.6
                            and not (bridge_warning or facing_lake_wall_now or near_wf_now or stall_ticks)):
                        _stop_walking()
                        good_plan_streak = 0
                        runtime.sleep(.06)
                        continue
                if night_snow and (plan is None or w_ratio_now < .08):
                    lost_start = wall_time.monotonic()
                if (
                    night_patrol and night_idle_frames >= night_patrol.idle_frames
                    and now - night_idle_since >= night_patrol.idle_s
                ):
                    runtime.log(
                        f"夜间巡逻连续 {now - night_idle_since:.1f}s 未前进或扫鱼，重新脱困"
                        f"（水面={w_ratio_now:.0%}，复核={verify_bank}，弱水={bool(night_recovery)}，"
                        f"航道水比={plan.ahead_corridor_water_ratio if plan else -1:.2f}）。", detail=True,
                    )
                    night_idle_frames = bank_checks = 0
                    verify_bank = True
                    if plan is None or w_ratio_now < 0.08:
                        # An untracked inland probe may already see a bank and
                        # return without moving. Change the view before retrying.
                        _restore_patrol_pitch()
                        if runtime.stopped:
                            return False
                        if bridge_warning or _has_river_divider(water_mask):
                            self._back_off_divider(runtime, adapter, water_side, probe_env=environment)
                        else:
                            self._hold_keys_timed(adapter, ("backward",), 0.30)
                            inward = 1 if water_side == "left" else -1
                            yaw = 220 if near_wf_now or facing_lake_wall_now else -210
                            relative_camera(runtime.controller, inward * yaw, 0)
                            runtime.sleep(0.06)
                        inland_axis = pool_step_thumb = None
                        inland_legs = lost_water_ticks = 0
                        _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.55)
                        continue
                    # With a valid plan use the normal bridge/wall-aware escape,
                    # including escalation if the same heading keeps failing.
                    stall_ticks = 3
                if (
                    walking and plan is not None and w_ratio_now >= 0.14
                    and cur_w_strip >= 0.14 and cur_inl_strip < 0.08
                    and plan.player_water_dist_px <= eff_bank_offset + 60
                    and now - last_cool_bank_at >= 0.5
                    and profile.recover_bank
                ):
                    last_cool_bank_at, last_cool_bank_side = now, water_side
                # A collapsing shoreline during W is not an inland start. Undo
                # the last stride once before a camera sweep changes the axes.
                if (
                    walking and last_cool_bank_side == water_side and now - last_cool_bank_at <= 1.6
                    and w_ratio_now < 0.115 and max(cur_w_strip, cur_inl_strip, cur_inl_low) < 0.08
                    and (plan is None or plan.player_water_dist_px > eff_bank_offset + 65)
                    and not (bridge_warning or near_wf_now or facing_lake_wall_now or stall_ticks)
                ):
                    _stop_walking()
                    last_cool_bank_at = -math.inf
                    _restore_patrol_pitch()
                    if runtime.stopped:
                        return False
                    self._hold_keys_timed(adapter, ("backward",), 0.26)
                    relative_camera(runtime.controller, -110 if water_side == "left" else 110, 0)
                    runtime.sleep(0.05)
                    runtime.log("巡逻岸线骤减，退回上一步并朝原水侧复核。", detail=True)
                    verify_bank = True
                    bank_checks = 0
                    _reset_motion(reset_pivots=True, reset_outward=True, grace_s=0.35)
                    continue
                if plan is None or w_ratio_now < 0.08:
                    _stop_walking()
                    good_plan_streak = 0
                    lost_water_ticks += 1
                    if lost_water_ticks == 1:
                        # Discard the possibly sky-facing mask before choosing a step or yaw.
                        _restore_patrol_pitch()
                        continue
                    if lost_water_ticks < (2 if w_ratio_now < 0.08 else 5):
                        runtime.sleep(0.04)
                        continue
                    consec_lost_water += 1
                    camera_only = w_ratio_now < 0.08
                    if w_ratio_now < 0.08:
                        leg_limit = night_recovery.leg_limit if night_recovery else profile.twilight_leg_limit
                        if profile.snow_ground:
                            # Don't chase isolated shadow fragments across the
                            # orchard. Reorient after one bounded search leg.
                            leg_limit = 1
                        terrain_diff = _side_thumb_motion_diff(cur_thumb, pool_step_thumb)
                        blocked = terrain_diff is not None and terrain_diff < 1.8
                        pool_step_thumb = None
                        if (
                            not blocked and consec_lost_water < 3 and not near_wf_now
                            and not (leg_limit and w_ratio_now < 0.055)
                            and max(cur_w_strip, cur_inl_strip) < 0.10
                            # A distant blue patch without any adjacent water
                            # needs a fresh camera sweep before taking a step.
                            and (not profile.dim_snow or cur_w_strip >= .03)
                            and self._step_toward_pool(adapter, water_mask)
                        ):
                            runtime.log(f"视野内水面过少（占比 {w_ratio_now:.0%}），朝可见水域短步回岸。", detail=True)
                            pool_step_thumb = cur_thumb
                            verify_bank = True
                            lost_water_ticks = 0
                            _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.55)
                            continue
                        if consec_lost_water >= 3 and not (bridge_warning or near_wf_now):
                            return_side = water_side if last_cool_bank_side == water_side else None
                            if (return_side and inland_legs == 2) or (
                                leg_limit and inland_legs >= leg_limit
                            ):
                                # Two straight legs without a bank: look toward the
                                # original shore again instead of crossing the island.
                                relative_camera(runtime.controller, -240 if water_side == "left" else 240, 0)
                                runtime.sleep(0.06)
                                inland_axis = None
                                inland_legs = 0
                                _reacquire_and_sync(water_side, after_bridge=True, camera_only=True)
                                verify_bank = True
                                _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.55)
                                continue
                            next_axis = self._inland_bank_leg(
                                runtime, adapter, inland_axis, return_side=return_side, profile=profile,
                                probe_env=environment,
                            )
                            if next_axis is not None:
                                inland_legs += 1
                                inland_axis = next_axis
                                verify_bank = True
                                _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.55)
                                # Revisit the normal stop/HUD guards before the next leg.
                                continue
                            bank_checks = 0
                        elif blocked or consec_lost_water >= 3:
                            if not pool_backed_off and (blocked or facing_lake_wall_now or near_wf_now):
                                self._hold_keys_timed(adapter, ("backward",), 0.22)
                                pool_backed_off = True
                            yaw = 240 if water_side == "left" else -240
                            relative_camera(runtime.controller, yaw, 0)
                            runtime.sleep(0.06)
                        if consec_lost_water < 3 or bridge_warning or near_wf_now:
                            runtime.log(
                                f"视野内水面过少（占比 {w_ratio_now:.0%}），原地寻岸"
                                f"（次数={consec_lost_water}，短步受阻={blocked}）。", detail=True,
                            )
                    elif bridge_warning:
                        self._back_off_divider(runtime, adapter, water_side, probe_env=environment)
                    else:
                        runtime.log("河岸轮廓丢失，保持巡逻方向并原地寻找岸线。", detail=True)
                        if consec_lost_water > 1:
                            relative_camera(runtime.controller, 180 if water_side == "left" else -180, 0)
                            runtime.sleep(0.05)
                    inland_axis = None
                    inland_legs = 0
                    _reacquire_and_sync(water_side, after_bridge=True, camera_only=camera_only)
                    verify_bank = True
                    lost_water_ticks = 0
                    _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.65)
                    skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.55)
                    continue
                else:
                    lost_water_ticks = 0
                    pool_step_thumb = None
                    good_plan_streak += 1
                    if good_plan_streak >= 4 and plan.water_ratio >= 0.08:
                        consec_lost_water = 0
                        inland_axis = None
                        inland_legs = 0
                        pool_backed_off = False

                # 7b. Proactive 1-tile divider-bridge guard: if BOTH left & right adjacent strips
                #     hold river water (>=18% & >=15%), OR a diagonal bridge exposes the rear pool
                #     on the lower-inland side (>=22% & >=28%), immediately back straight off!
                #     Strong unmistakable bilateral water (>=22% & >=20%, or >=24% & >=30%) retreats on tick 1
                #     so the character never marches all the way to a dead-end twin-pillar bridge tip.
                cur_inl_bridge = max(cur_inl_strip, cur_inl_low if cur_inl_low >= 0.28 else 0.0)
                strong_bridge_pinch = bridge_tip or (cur_w_strip >= 0.22 and cur_inl_strip >= 0.20) or (
                    cur_w_strip >= 0.24 and cur_inl_low >= 0.30
                )
                if walking and bridge_warning and stall_ticks < 3 and (
                    bridge_tip or cur_inl_strip >= 0.15 or (cur_w_strip >= 0.22 and cur_inl_low >= 0.28)
                ):
                    bridge_pinch_ticks += 1
                    if strong_bridge_pinch or bridge_pinch_ticks >= 2:
                        escape_start = wall_time.monotonic()
                        _stop_walking()
                        bridge_pinch_ticks = 0
                        runtime.log(
                            f"检测到误入两池间 1 格分隔窄桥（双侧邻水 {cur_w_strip:.0%}/{cur_inl_bridge:.0%}），立即直线后退返回中央草岛。",
                            detail=True,
                        )
                        live_dbg.save_frame("bridge", frame, plan=plan)
                        live_dbg.sample("bridge", frame)
                        self._back_off_divider(runtime, adapter, water_side, probe_env=environment)
                        _reacquire_and_sync(water_side, after_bridge=True)
                        verify_bank = True
                        bridge_guard_until = task_time.monotonic() + 2.0
                        unimpeded_walk_s = 0.0
                        _reset_motion(reset_outward=True, reset_pivots=True, reset_macro=True, grace_s=0.65)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.60)
                        if night_snow:
                            escape_seconds += wall_time.monotonic() - escape_start
                        continue
                else:
                    bridge_pinch_ticks = 0

                # Keep the wide navigation corridor for turns and bridges. A parallel
                # bank can fill its outer third while the running lane is dry.
                edge_lane = False
                night_lane_check = (
                    (regular_night is not None or profile.snow_ground)
                    and verify_bank and not walking and bank_checks > 0
                    and normal_scan and not fork_ahead and now >= bridge_guard_until
                    and w_ratio_now >= 0.13 and not divider
                )
                if (
                    plan is not None and 0.10 <= plan.ahead_corridor_water_ratio <= 0.33
                    and (not bridge_guard or night_lane_check)
                    and not (corner or bridge_warning or near_wf_now or facing_lake_wall_now)
                    and abs(plan.bearing_deg) <= 14.0 and abs(plan.preview_bearing_deg) <= 18.0
                    and cur_w_strip >= 0.18 and cur_inl_strip < 0.06 and cur_inl_low < 0.10
                    and 30.0 <= plan.player_water_dist_px <= eff_bank_offset + 52.0
                    and not (stall_ticks or consecutive_stalls or fish_confirm_streak)
                ):
                    mh, mw = water_mask.shape[:2]
                    lane = water_mask[mh*235//720:mh*410//720, mw*618//1280:mw*662//1280]
                    wet_rows = np.mean(lane > 0, axis=1)
                    edge_lane = bool(wet_rows.mean() < 0.06 and np.count_nonzero(wet_rows > 0.35) < 4)

                # The wide corridor can include the outside of a parallel
                # snow bank. Verify the actual running strip and its surface.
                snow_lane = False
                if (
                    profile.snow_ground and plan is not None
                    and not (bridge_guard or bridge_warning or corner or near_wf_now or facing_lake_wall_now)
                    and not (stall_ticks or consecutive_stalls or fish_confirm_streak or fishes)
                    and plan.water_ratio >= .17 and cur_w_strip >= .22
                    and cur_inl_strip < .05 and cur_inl_low < .08
                    and 34 <= plan.player_water_dist_px <= eff_bank_offset + 52
                    and abs(plan.bearing_deg) <= 20 and abs(plan.preview_bearing_deg) <= 26
                    and abs(plan.preview_bearing_deg - plan.bearing_deg) <= 12
                    and plan.ahead_corridor_water_ratio < .21 and not divider
                ):
                    mh, mw = water_mask.shape[:2]
                    path = np.s_[mh*222//720:mh*384//720, mw*609//1280:mw*671//1280]
                    band = water_mask[path]
                    if band.size and np.mean(band > 0) < .03 and np.max(np.mean(band > 0, axis=1)) < .25:
                        path_hsv = cv2.cvtColor(frame[path], cv2.COLOR_BGR2HSV)
                        surface = (night_snow_land(path_hsv) if night_snow else
                                   river_snow_land(path_hsv, warm=profile.warm_snow, dim=profile.dim_snow))
                        snow_lane = cv2.countNonZero(surface) >= .65 * surface.size
                # 8. Only shorten the first motion sample on an open, straight bank.
                straight_start = (
                    plan is not None and not (bridge_guard or bridge_warning or near_wf_now or facing_lake_wall_now)
                    and not (stall_ticks or consecutive_stalls or fish_confirm_streak)
                    and abs(plan.bearing_deg) <= 15.0 and abs(plan.preview_bearing_deg) <= 18.0
                    and (plan.ahead_corridor_water_ratio < 0.10 or edge_lane) and cur_w_strip >= 0.18
                    and cur_inl_strip < 0.06 and cur_inl_low < 0.10
                )
                straight_start = straight_start or snow_lane
                straight_delay = profile.straight_start_s if straight_start else .22
                motion_window = straight_delay if straight_start and not unimpeded_walk_s else 0.26
                if walking and now >= stall_grace_until:
                    if prev_motion_frame is None or motion_ref_at <= 0.0:
                        prev_motion_frame = frame
                        motion_ref_at = now
                        motion_ref_thumb = cur_thumb
                    elif (now - motion_ref_at) >= motion_window:
                        dt_m = min(1.2, now - motion_ref_at)
                        mdx, mdy, mconf = river_scene_motion(prev_motion_frame, frame)
                        mdy_per_s = mdy / dt_m
                        fh_m, fw_m = frame.shape[:2]
                        y0_m, y1_m = int(round(fh_m * 475 / 720)), int(round(fh_m * 665 / 720))
                        x0_m, x1_m = int(round(fw_m * 380 / 1280)), int(round(fw_m * 900 / 1280))
                        roi_diff = float(
                            np.mean(cv2.absdiff(frame[y0_m:y1_m, x0_m:x1_m], prev_motion_frame[y0_m:y1_m, x0_m:x1_m]))
                        )
                        step_thumb_diff = (
                            float(np.mean(np.abs(cur_thumb - motion_ref_thumb)))
                            if (cur_thumb is not None and motion_ref_thumb is not None)
                            else 0.0
                        )
                        side_thumb_diff = _side_thumb_motion_diff(cur_thumb, motion_ref_thumb)
                        if side_thumb_diff is None:
                            side_thumb_diff = step_thumb_diff
                        # Count a genuine stall immediately whenever:
                        # - The full-frame OR NPC/waterfall-immune outer terrain thumbnail is frozen,
                        #   catching wall/cliff stalls in ~0.8s even with moving companions or waterfalls, OR
                        # - Optical flow confirms forward scroll < 5.0 px/s with real texture.
                        if (
                            step_thumb_diff < 1.95
                            or side_thumb_diff < 1.50
                            or (
                                mdy_per_s < 5.0
                                and (
                                    (mconf >= 0.14 and step_thumb_diff < 3.4)
                                    or (roi_diff < 3.2 and step_thumb_diff < 2.6)
                                )
                            )
                        ):
                            if dt_m >= 0.26:
                                stall_ticks += 1
                            unimpeded_walk_s = 0.0
                        elif (mdy_per_s >= 6.5 and mconf >= 0.12) or (
                            (not turned_since_motion_ref)
                            and (
                                (step_thumb_diff >= 3.6 and side_thumb_diff >= 2.2)
                                or (stall_ticks == 0 and roi_diff >= 3.2 and step_thumb_diff >= 2.6)
                            )
                        ):
                            stall_ticks = 0
                            unimpeded_walk_s += dt_m
                            if unimpeded_walk_s >= 4.5:
                                consecutive_stalls = 0
                                unbroken_stall_streak = 0
                                last_escape_side = ""
                        # Keep the original stall baseline if the early sample was inconclusive.
                        if dt_m >= 0.26 or unimpeded_walk_s > 0.0:
                            prev_motion_frame = frame
                            motion_ref_at = now
                            motion_ref_thumb = cur_thumb
                            turned_since_motion_ref = False
                elif not walking:
                    prev_motion_frame = None
                    motion_ref_at = 0.0
                    motion_ref_thumb = None
                    turned_since_motion_ref = False

                # Track macro displacement strictly WHILE walking (`macro_walk_s >= 1.5s`),
                # using both full-frame & outer-band terrain diff so NPCs or waterfalls never mask a stall.
                if cur_thumb is not None:
                    if (not walking) or macro_anchor_thumb is None:
                        macro_anchor_thumb = cur_thumb
                        macro_walk_s = 0.0
                    else:
                        dt_mac = max(0.0, min(1.0, now - last_motion_tick_at)) if last_motion_tick_at > 0.0 else 0.0
                        macro_walk_s += dt_mac
                        if macro_walk_s >= 1.5:
                            thumb_diff = float(np.mean(np.abs(cur_thumb - macro_anchor_thumb)))
                            side_macro_diff = _side_thumb_motion_diff(cur_thumb, macro_anchor_thumb)
                            if side_macro_diff is None:
                                side_macro_diff = thumb_diff
                            mean_luma = float(np.mean(cur_thumb))
                            macro_th = max(3.6, min(7.5, mean_luma * 0.055))
                            side_macro_th = max(2.2, macro_th * 0.48)
                            if (thumb_diff < macro_th or side_macro_diff < side_macro_th) and unimpeded_walk_s < 1.2:
                                runtime.log(
                                    f"宏观画面 1.5s 位移过小（diff={thumb_diff:.1f}<{macro_th:.1f}, side={side_macro_diff:.1f}<{side_macro_th:.1f}，疑似卡在墙边/树干或路口分叉），快速触发脱困绕行。",
                                    detail=True,
                                )
                                stall_ticks = max(stall_ticks, 3)
                                unimpeded_walk_s = 0.0
                            elif thumb_diff >= (macro_th * 1.55) and side_macro_diff >= (side_macro_th * 1.25) and (now - last_stall_at) >= 10.0:
                                consecutive_stalls = 0
                                unbroken_stall_streak = 0
                                last_escape_side = ""
                            macro_anchor_thumb = cur_thumb
                            macro_walk_s = 0.0
                last_motion_tick_at = now

                if stall_ticks >= 3:
                    escape_start = wall_time.monotonic()
                    _stop_walking()
                    stalls += 1
                    # Keep escalating whenever a new stall happens within 28s of the previous one
                    # without having walked 4.5s unimpeded or caught a fish.
                    if last_stall_at > 0.0 and (now - last_stall_at) <= 28.0:
                        consecutive_stalls += 1
                        unbroken_stall_streak += 1
                    else:
                        consecutive_stalls = 1
                        unbroken_stall_streak = 1
                    last_stall_at = now
                    unimpeded_walk_s = 0.0
                    if consecutive_stalls >= 2:
                        _restore_patrol_pitch()
                        if runtime.stopped:
                            return False
                    d_now = plan.player_water_dist_px if plan is not None else 95.0
                    water_key = "left" if water_side == "left" else "right"
                    inland_key = "right" if water_side == "left" else "left"
                    pref_escape_side, w_strip_frac = _classify_stall_escape_side(water_mask, water_side, d_now)
                    _, inl_strip_frac = _side_water_strip_ratio(water_mask, water_side)
                    is_bridge_pinch = bridge_warning
                    facing_lake_wall_stall = facing_lake_wall_now
                    live_dbg.emit(
                        "stall",
                        stalls=stalls,
                        consecutive=consecutive_stalls,
                        water_side=water_side,
                        d_water=round(d_now, 1),
                        w_strip=round(w_strip_frac, 3),
                        inl_strip=round(inl_strip_frac, 3),
                        bridge=is_bridge_pinch,
                        facing_lake=facing_lake_wall_stall,
                        pref_escape=pref_escape_side,
                    )
                    live_dbg.save_frame(
                        "stall",
                        frame,
                        water_mask=water_mask,
                        plan=plan,
                        extra_text=f"stalls={stalls} seq={consecutive_stalls} d={d_now:.0f} ws={w_strip_frac:.2f}/{inl_strip_frac:.2f} esc={pref_escape_side} lake={facing_lake_wall_stall}",
                    )
                    _reset_motion(reset_pivots=True, reset_macro=True, reset_outward=True)
                    if unbroken_stall_streak >= 4 or (
                        consecutive_stalls == 3 and last_escape_side == "corner" and not is_bridge_pinch
                    ):
                        # Probe a stuck corner before reversing the patrol direction.
                        runtime.log(
                            f"连续 {unbroken_stall_streak} 次卡阻未能脱离（疑似窄桥尽头双柱死路），启动 8 向视觉位移探测寻找真实出口。",
                            detail=True,
                        )
                        escaped_ok = self._escape_dead_end_compass(
                            runtime, adapter, water_side, probe_env=environment,
                        )
                        verify_bank = True
                        consecutive_stalls = 0
                        unbroken_stall_streak = 0 if escaped_ok else 2
                        last_escape_side = ""
                        last_stall_at = 0.0 if escaped_ok else now
                        _reacquire_and_sync(water_side, after_bridge=True)
                        facing_lake_wall_ticks = 0
                        facing_wall_cooldown_until = task_time.monotonic() + 2.5
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.65)
                    elif is_bridge_pinch:
                        # Stuck on a 1-tile divider bridge (water on BOTH left & right):
                        # NEVER sidestep into water or push forward; back straight off onto the central island!
                        runtime.log(
                            f"检测到卡在 1 格分隔窄桥死路（双侧邻水 {w_strip_frac:.0%}/{inl_strip_frac:.0%}），直线大幅后退返回中央草岛。",
                            detail=True,
                        )
                        self._back_off_divider(runtime, adapter, water_side, probe_env=environment)
                        verify_bank = True
                        _reacquire_and_sync(water_side, after_bridge=True)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.55)
                    elif facing_lake_wall_stall and consecutive_stalls <= 2:
                        # Facing straight into the lake / bridge cliff / coastal fruit tree:
                        # Back straight off the lip onto open grass and turn ~90 deg inland parallel to the shore!
                        runtime.log(
                            "检测到面朝湖面/岸边树桥受阻，先后退脱离水岸再顺岸转向 90° 恢复巡逻。",
                            detail=True,
                        )
                        self._hold_keys_timed(adapter, ("backward",), 0.58)
                        turn_step = 165 if water_side == "left" else -165
                        for _ in range(3):
                            if runtime.stopped:
                                return False
                            relative_camera(runtime.controller, turn_step, 0)
                            runtime.sleep(0.04)
                        _reacquire_and_sync(water_side)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.45)
                    elif consecutive_stalls == 1:
                        if pref_escape_side == "inland" and w_strip_frac >= 0.14:
                            last_escape_side = "inland"
                            if near_wf_now:
                                # Elevated near-side waterfall terrace: twin 1x1 raised bridge pillars
                                # can sit right behind the player; sidestep inland FIRST onto open grass!
                                runtime.log(
                                    f"检测到高位瀑布岸边柱/分叉受阻（邻水占比 {w_strip_frac:.0%}），先向内侧草地横移避柱再对齐航向。",
                                    detail=True,
                                )
                                self._hold_keys_timed(adapter, (inland_key,), 0.30)
                            else:
                                runtime.log(
                                    f"检测到路口分叉或贴岸拐角受阻（邻水占比 {w_strip_frac:.0%}），后退并贴岸重新对齐航向。",
                                    detail=True,
                                )
                                self._hold_keys_timed(adapter, ("backward", inland_key), 0.35)
                            verify_bank = True
                            _reacquire_and_sync(water_side)
                        else:
                            last_escape_side = "water"
                            # Truly deep inland behind a fruit tree trunk: back clear, sidestep toward
                            # the 1-tile water lane, and ALWAYS realign camera parallel to the moat.
                            runtime.log("检测到卡在内侧果树下，先后退脱离树干再横移回水岸 1 格草道。", detail=True)
                            self._hold_keys_timed(adapter, ("backward",), 0.50)
                            self._hold_keys_timed(adapter, (water_key,), 0.45)
                            _reacquire_and_sync(water_side)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.45)
                    elif (
                        consecutive_stalls == 2 and last_escape_side == "water"
                        and _open_inland_corner(
                            frame, water_mask, water_side, snow_ground=profile.snow_ground,
                            warm_snow=profile.warm_snow, dim_snow=profile.dim_snow,
                        )
                        and not _has_river_divider(water_mask)
                    ):
                        last_escape_side = "corner"
                        runtime.log("二次卡阻，向开阔草地横移绕过岸壁转角，保持原巡逻方向。", detail=True)
                        self._hold_keys_timed(adapter, (inland_key,), 0.46)
                        if runtime.stopped:
                            return False
                        relative_camera(runtime.controller, 240 if water_side == "left" else -240, 0)
                        runtime.sleep(0.08)
                        exit_frame = runtime.capture()
                        if exit_frame is not None and not runtime.stopped:
                            exit_water = segment_river_water(exit_frame, water_side=water_side, probe_env=environment)
                            h, w = exit_water.shape
                            ahead = exit_water[h*3//10:h*9//20, w*45//100:w*55//100]
                            if (
                                np.mean(exit_water > 0) >= 0.10 and np.mean(ahead > 0) < 0.12
                                and not is_facing_river_wall(exit_water) and not _has_river_divider(exit_water)
                            ):
                                self._hold_keys_timed(adapter, ("forward",), 0.28)
                        verify_bank = True
                        bank_checks = 0
                        _reacquire_and_sync(water_side, after_bridge=True, camera_only=True)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.45)
                    elif consecutive_stalls == 2:
                        if w_strip_frac < 0.14 or d_now > eff_bank_offset + 35.0:
                            esc2_side = "water"
                        elif w_strip_frac >= 0.30 or near_wf_now:
                            esc2_side = "inland"
                        else:
                            esc2_side = "water" if last_escape_side == "inland" else "inland"
                        last_escape_side = esc2_side
                        esc2_key = inland_key if esc2_side == "inland" else water_key
                        runtime.log(
                            f"二次卡阻，大幅后退并向{'内侧草地' if esc2_side == 'inland' else '水岸草道'}撤出绕行后重新对齐航向。",
                            detail=True,
                        )
                        if esc2_side == "inland":
                            self._hold_keys_timed(adapter, ("backward", esc2_key), 0.35)
                            verify_bank = True
                        else:
                            self._hold_keys_timed(adapter, ("backward",), 0.68)
                            self._hold_keys_timed(adapter, (esc2_key,), 0.48)
                        _reacquire_and_sync(water_side)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.50)
                    else:
                        # Turn in place and verify the new bank before allowing W.
                        # Keep `unbroken_stall_streak` & `last_stall_at` intact so if this 180-deg turnaround
                        # STILL fails in a dead-end pocket, Stall #4 escalates directly to 8-way compass escape!
                        consecutive_stalls = 0
                        last_escape_side = ""
                        water_side = "right" if water_side == "left" else "left"
                        dir_flip_cn = "顺时针（河水在左侧）" if water_side == "left" else "逆时针（河水在右侧）"
                        runtime.log(f"连续卡阻，原地掉头并重新确认岸线，切换为{dir_flip_cn}。", detail=True)
                        self._hold_keys_timed(adapter, ("backward",), 0.35)
                        for _ in range(7):
                            if runtime.stopped:
                                return False
                            relative_camera(runtime.controller, 210, 0)
                            runtime.sleep(0.04)
                        verify_bank = True
                        _reacquire_and_sync(water_side, after_bridge=True)
                        facing_lake_wall_ticks = 0
                        facing_wall_cooldown_until = task_time.monotonic() + 2.5
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.55)
                    stall_grace_until = task_time.monotonic() + 0.55
                    if night_snow:
                        escape_seconds += wall_time.monotonic() - escape_start
                    continue

                # 9. Apply 2D inner-ring pure-pursuit steering with anti-oscillation pivot breaker
                if plan is None and not facing_lake_wall_now:
                    _stop_walking()
                    runtime.sleep(0.035)
                    continue
                if facing_lake_wall_now and now >= facing_wall_cooldown_until:
                    facing_lake_wall_ticks += 1
                    if facing_lake_wall_ticks >= 4:
                        if night_snow:
                            turn_start = wall_time.monotonic()
                        _stop_walking()
                        facing_lake_wall_ticks = 0
                        if profile.twilight_wall_step and pivot_streak >= 3:
                            # Three inland pivots already turned the camera. Reacquire
                            # from a fresh view before issuing another turn or walking.
                            runtime.log("连续面向河壁/岸边栏阻，暮色转弯后重新确认岸线。", detail=True)
                            self._hold_keys_timed(adapter, ("backward",), 0.26)
                            _reacquire_and_sync(water_side, after_bridge=True, camera_only=True)
                            verify_bank = True
                            bank_checks = 0
                        else:
                            runtime.log("连续面向河壁/岸边栏阻，立即后退并顺岸 90° 恢复巡逻。", detail=True)
                            self._hold_keys_timed(adapter, ("backward",), 0.48)
                            wall_turn_step = 165 if water_side == "left" else -165
                            for _ in range(3):
                                if runtime.stopped:
                                    return False
                                relative_camera(runtime.controller, wall_turn_step, 0)
                                runtime.sleep(0.035)
                            if not verify_bank and not bridge_tip:
                                self._hold_keys_timed(adapter, ("forward",), 0.26)
                            _reacquire_and_sync(water_side, camera_only=night_snow)
                        facing_wall_cooldown_until = task_time.monotonic() + 2.0
                        _reset_motion(reset_pivots=True, reset_macro=True, grace_s=0.35)
                        skip_fish_until = max(skip_fish_until, task_time.monotonic() + 0.45)
                        continue
                else:
                    facing_lake_wall_ticks = 0
                if plan is not None or facing_lake_wall_now:
                    if facing_lake_wall_now:
                        # River stretches across BOTH top-left and top-right ahead while dry land is below:
                        # NEVER walk forward (`W`) into the lake/cliff/coastal tree — pivot briskly inland!
                        need_pivot = True
                        wall_step = profile.twilight_wall_step or 220
                        steer_dx = wall_step if water_side == "left" else -wall_step
                        eff_bearing = 90.0 if water_side == "left" else -90.0
                    else:
                        assert plan is not None
                        need_pivot, steer_dx, eff_bearing = _river_ring_steer_step(
                            plan,
                            last_bearing_deg,
                            bank_offset_px=eff_bank_offset,
                            currently_walking=walking,
                            water_side_strip_frac=cur_w_strip,
                            bridge_guard=bridge_guard,
                            fork_ahead=fork_ahead,
                        )
                        # Do not chase a spurious near tangent across a pillar.
                        # On snow, the closer contour can point sharply out while
                        # the far bank is almost straight. Keep W off during the pivot.
                        if (profile.snow_ground and need_pivot
                                and 26 < abs(eff_bearing) < 60 and abs(plan.preview_bearing_deg) < 16
                                and abs(eff_bearing - plan.preview_bearing_deg) >= 28
                                and .18 <= cur_w_strip and cur_inl_low < .08
                                and not (bridge_warning or corner or near_wf_now)
                                and plan.ahead_corridor_water_ratio <= .16):
                            steer_dx = max(-88, min(88, steer_dx))
                        # Cumulative outward-yaw guard: only cap outward turns when ALREADY close to
                        # the moat bank (`d_water <= eff_bank_offset + 25` and `cur_w_strip >= 0.16`);
                        # never block returning toward the shore if we drifted inland!
                        outward_sign = -1 if water_side == "left" else 1
                        if (
                            steer_dx * outward_sign > 0
                            and cur_w_strip >= 0.16
                            and plan.player_water_dist_px <= (eff_bank_offset + 25.0)
                        ):
                            if cum_outward_dx >= 210.0:
                                steer_dx = 0
                                need_pivot = False
                            else:
                                cum_outward_dx += abs(steer_dx)
                        elif steer_dx * outward_sign < 0:
                            cum_outward_dx = max(0.0, cum_outward_dx - abs(steer_dx) * 1.2)
                    last_bearing_deg = eff_bearing
                    if need_pivot:
                        if profile.snow_ground:
                            snow_turns += 1
                        _stop_walking()
                        pivot_streak += 1
                        # Directional commitment during large pivots:
                        # - At a beveled water corner (`ahead_corridor >= 0.40`) or true rear cut (`>=145 deg`)
                        #   on entry, turn strictly inland (`inland_turn_sign`).
                        # - Once committed to a pivot direction (`last_pivot_sign != 0`), NEVER reverse sign
                        #   while `abs(eff_bearing) >= 55 deg` (eliminates threshold-crossing bounce flips!).
                        inland_turn_sign = 1 if water_side == "left" else -1
                        if (
                            plan is not None
                            and plan.ahead_corridor_water_ratio >= 0.40
                            and abs(eff_bearing) > 38.0
                        ):
                            if steer_dx * inland_turn_sign <= 0:
                                steer_dx = inland_turn_sign * max(110, min(185, abs(steer_dx) or 165))
                        elif (last_pivot_sign != 0 and abs(eff_bearing) >= 55.0
                              and not (profile.twilight_wall_step and facing_lake_wall_now)):
                            if steer_dx * last_pivot_sign <= 0:
                                steer_dx = last_pivot_sign * max(110, min(185, abs(steer_dx) or 155))
                        elif last_pivot_sign == 0 and abs(eff_bearing) >= 145.0:
                            if steer_dx * inland_turn_sign <= 0:
                                steer_dx = inland_turn_sign * max(125, min(185, abs(steer_dx) or 165))
                        cur_sign = 1 if steer_dx > 0 else (-1 if steer_dx < 0 else 0)
                        if cur_sign != 0 and last_pivot_sign != 0 and cur_sign != last_pivot_sign:
                            pivot_flip_count += 1
                            steer_dx = int(max(-95, min(95, round(steer_dx * 0.45))))
                            if (profile.snow_ground and plan is not None
                                    and not (bridge_guard or bridge_warning or facing_lake_wall_now or near_wf_now)
                                    and abs(eff_bearing) < 55 and plan.ahead_corridor_water_ratio < .30
                                    and cur_w_strip >= .16 and cur_inl_low < .10):
                                # Dampen overshoot only on direction reversals;
                                # keep the same flip counter and recovery limits.
                                steer_dx = max(-54, min(54, round(steer_dx * .72)))
                        if cur_sign != 0:
                            last_pivot_sign = cur_sign

                        # True oscillation (`flips >= 3`), mixed stutter (`flips >= 1 & streak >= 8`),
                        # or abnormally long unidirectional spin (`streak >= 13`) triggers recovery;
                        # clean unidirectional 90-135 deg sharp-corner pivots (`flips == 0, streak 8..12`)
                        # finish naturally without wasting 4-6s on a step-back recovery.
                        if (
                            pivot_flip_count >= 3
                            or (pivot_flip_count >= 1 and pivot_streak >= 8)
                            or pivot_streak >= 13
                        ):
                            if (now - last_osc_break_at) <= 14.0:
                                osc_breaks_recent += 1
                            else:
                                osc_breaks_recent = 1
                            last_osc_break_at = now
                            if night_snow:
                                turn_start = wall_time.monotonic()
                            _restore_patrol_pitch()
                            if runtime.stopped:
                                return False
                            runtime.log("弯道转向检测到方向反复振荡，微调步位解除原地停滞。", detail=True)
                            live_dbg.emit(
                                "pivot_oscillation_break",
                                streak=pivot_streak,
                                flips=pivot_flip_count,
                                recent=osc_breaks_recent,
                                brg=round(plan.bearing_deg, 1) if plan is not None else round(eff_bearing, 1),
                                d_water=round(plan.player_water_dist_px, 1) if plan is not None else -1.0,
                            )
                            pivot_streak = 0
                            pivot_flip_count = 0
                            last_pivot_sign = 0
                            water_key = "left" if water_side == "left" else "right"
                            inland_key = "right" if water_side == "left" else "left"
                            if osc_breaks_recent >= 2:
                                # Repeated oscillation at the same tree/corner: escalate directly to stall recovery
                                osc_breaks_recent = 0
                                _reset_motion(reset_pivots=True)
                                stall_ticks = 3
                                continue
                            d_plan_now = plan.player_water_dist_px if plan is not None else 60.0
                            corr_plan_now = plan.ahead_corridor_water_ratio if plan is not None else 0.5
                            osc_esc_side, _ = _classify_stall_escape_side(
                                water_mask, water_side, d_plan_now
                            )
                            if facing_lake_wall_now:
                                self._hold_keys_timed(adapter, ("backward",), 0.42)
                                relative_camera(runtime.controller, 260 if water_side == "left" else -260, 0)
                                runtime.sleep(0.04)
                            elif (cur_w_strip < 0.10 and cur_inl_strip < 0.10) or d_plan_now > (eff_bank_offset + 32.0):
                                # Already drifted inland toward the forest: ALWAYS pull back to the 1-tile shore!
                                self._hold_keys_timed(adapter, ("backward",), 0.30)
                                self._hold_keys_timed(adapter, (water_key,), 0.42)
                            elif osc_esc_side == "inland" and (
                                cur_w_strip >= 0.14 or (cur_w_strip + cur_inl_strip) >= 0.24 or corr_plan_now >= 0.25
                            ):
                                # Water/wall is genuinely right beside/ahead: back clear gently inland & realign
                                self._hold_keys_timed(adapter, ("backward",), 0.32)
                                self._hold_keys_timed(adapter, (inland_key,), 0.26)
                                relative_camera(runtime.controller, 180 if water_side == "left" else -180, 0)
                                runtime.sleep(0.04)
                            else:
                                # Pure camera oscillation on clear grass: realign in place without shoving inland
                                relative_camera(runtime.controller, 160 if water_side == "left" else -160, 0)
                                runtime.sleep(0.04)
                            _reacquire_and_sync(water_side)
                            _reset_motion(reset_pivots=True, grace_s=1.0)
                            continue

                        if steer_dx != 0:
                            adapter.check()
                            relative_camera(runtime.controller, steer_dx, 0)
                        prev_motion_frame = None
                        runtime.sleep(0.055)
                        continue
                    pivot_streak = 0
                    pivot_flip_count = 0
                    last_pivot_sign = 0
                    if steer_dx != 0:
                        adapter.check()
                        relative_camera(runtime.controller, steer_dx, 0)
                        # Small bank corrections still leave usable terrain motion.
                        if walking and abs(steer_dx) >= 48:
                            turned_since_motion_ref = True

                    # Adaptive straight/sweeping-bank Shift sprint patrol: toggle ON promptly on
                    # verified open bank lanes (zero sharp corners, zero bridges, zero near waterfalls),
                    # and brake OFF immediately before any tight bend, obstacle, or fish lock.
                    if plan is not None and walking:
                        edge_sprint = edge_lane and abs(eff_bearing) <= 14.0
                        clear_straight = (
                            abs(eff_bearing) <= 15.0 and abs(plan.preview_bearing_deg) <= 18.0
                            and plan.ahead_corridor_water_ratio < 0.10 and cur_w_strip >= 0.18
                            and cur_inl_strip < 0.06 and cur_inl_low < 0.10
                        )
                        if sprint_engaged:
                            want_sprint = (
                                (not near_wf_now)
                                and (not facing_lake_wall_now)
                                and (abs(eff_bearing) <= 23.0)
                                and (abs(plan.preview_bearing_deg) <= 29.0)
                                and (plan.ahead_corridor_water_ratio < 0.22 or edge_sprint)
                                and (plan.water_ratio >= 0.11)
                                and (cur_w_strip >= 0.11)
                                and (cur_inl_strip < 0.10)
                                and (cur_inl_low < 0.16)
                                and (plan.player_water_dist_px <= eff_bank_offset + (80.0 if clear_straight else 60.0))
                                and (stall_ticks == 0)
                                and (fish_confirm_streak == 0)
                            )
                        else:
                            snow_start = snow_lane and abs(steer_dx) < 48
                            want_sprint = (
                                (not near_wf_now)
                                and (not facing_lake_wall_now)
                                and (abs(eff_bearing) <= (20.0 if snow_start else 18.0))
                                and (abs(plan.preview_bearing_deg) <= (26.0 if snow_start else 24.0))
                                and (plan.ahead_corridor_water_ratio < 0.18 or edge_sprint or snow_start)
                                and (plan.water_ratio >= 0.13)
                                and (cur_w_strip >= 0.13)
                                and (cur_inl_strip < 0.08)
                                and (cur_inl_low < 0.12)
                                and (plan.player_water_dist_px <= eff_bank_offset + (72.0 if clear_straight else 52.0))
                                and (unimpeded_walk_s >= straight_delay)
                                and (stall_ticks == 0)
                                and (consecutive_stalls == 0)
                                and (fish_confirm_streak == 0)
                                and (now >= stall_grace_until)
                            )
                        want_sprint = want_sprint and not bridge_guard and not bridge_warning
                        if night_snow and divider:
                            want_sprint = False
                        if profile.snow_ground and want_sprint:
                            snow_sprint_requests += 1
                        prev_toggle = last_sprint_chk_at
                        last_sprint_chk_at, sprint_engaged = self._sync_sprint_state(
                            runtime, adapter, frame, want_sprint, task_time.monotonic(), last_sprint_chk_at
                        )
                        if live_dbg._is_active():
                            if prev_toggle != last_sprint_chk_at or now - last_sprint_chk_at <= 1.2:
                                from tidekit.navigation.beacon_nav import SPRINT_GLOW_ROI

                                sx, sy, sw, sh = SPRINT_GLOW_ROI
                                live_dbg.sample("sprint", frame[sy-12:sy+sh+12, sx-12:sx+sw+12], 32)
                            live_dbg.emit(
                                "sprint", want=want_sprint, toggled=prev_toggle != last_sprint_chk_at,
                                brg=round(eff_bearing, 1), prv=round(plan.preview_bearing_deg, 1),
                                free_s=round(unimpeded_walk_s, 2), d_water=round(plan.player_water_dist_px, 1),
                                corridor=round(plan.ahead_corridor_water_ratio, 3), edge_sprint=edge_sprint,
                                waterfall=near_wf_now,
                                grace=now < stall_grace_until, stalls=consecutive_stalls,
                            )

                if not walking and fwd_b is not None:
                    if verify_bank:
                        if (
                            bridge_warning
                            or (plan.ahead_corridor_water_ratio >= 0.30 and not (night_lane_check and edge_lane))
                            or plan.player_water_dist_px > eff_bank_offset + 75.0
                        ):
                            # A rejected stationary heading is not a movement stall.
                            bank_checks += 1
                            if bank_checks >= 3:
                                bank_checks = 0
                                _reacquire_and_sync(water_side, after_bridge=True)
                            elif bridge_warning or plan.ahead_corridor_water_ratio >= 0.30:
                                relative_camera(runtime.controller, 125 if water_side == "left" else -125, 0)
                                runtime.sleep(0.06)
                            else:
                                self._step_toward_pool(adapter, water_mask)
                            _reset_motion(reset_outward=True, reset_pivots=True, grace_s=0.55)
                            continue
                        bank_checks = 0
                        verify_bank = False
                        # Night snow keeps the actual divider deadline. A plain
                        # bank recheck must not restart the sprint lockout.
                        if not night_snow:
                            bridge_guard_until = task_time.monotonic() + 2.0
                    adapter.check()
                    adapter._down(fwd_b)
                    walking = True
                    just_fished = None
                    unimpeded_walk_s = 0.0
                    prev_motion_frame = frame
                    motion_ref_thumb = cur_thumb
                    motion_ref_at = task_time.monotonic()
                    turned_since_motion_ref = abs(steer_dx) >= 48
                    pivot_streak = 0
                    pivot_flip_count = 0
                    last_pivot_sign = 0
                    stall_grace_until = max(stall_grace_until, motion_ref_at + (straight_delay if straight_start else 0.28))

                runtime.sleep(.015 if snow_lane else .035)

            if network_error_reason:
                runtime.log(_summary("异常中断"))
                return False
            runtime.log(_summary("完成"))
            return True
        finally:
            _stop_walking()
            set_left_hold(adapter, False, allow_background=False)
            adapter.release()
            if stats_tracker is not None:
                final_status = (
                    "stopped"
                    if runtime.stopped
                    else ("failed" if network_error_reason else "completed")
                )
                final_reason = "手动停止" if runtime.stopped and not stop_reason else stop_reason
                stats_tracker.finish(
                    status=final_status,
                    stop_reason=final_reason,
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    escaped=escaped,
                    timeouts=misses,
                    fish=harvest_counts if record_harvest else None,
                )
