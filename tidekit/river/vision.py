"""Registration-free OpenCV + ONNX vision helpers for river-farm ring patrol fishing.

Designed for the symmetric 8-pool square river fishing farm in 《星布谷地》(Petit Planet)
under top-down camera pitch (`最俯视视角`), normalized to 1280x720:

1. `segment_river_water_and_island`:
   - Day / Dusk / Night adaptive freshwater segmentation running at 1/2 scale (`640x360` -> `320x180`)
     for ~5x faster CPU throughput: sunlit & tree-shaded emerald tiers for Day, two-stage hysteresis
     (high-saturation seed + smooth shallow/dawn sheet) for Night/Dawn, and illuminant-invariant
     log-chromaticity fallback for Dusk/Sunset.
   - Isotropic topological divider-bridge opening (`85x85` ellipse at `320x180`) on the inland
     island mask completely erases all 8 narrow 1-tile outer divider grass bridges and their
     2-tile raised cliff roots at any viewing angle while preserving the central grass island ring.
2. `plan_river_ring_contour`:
   - 2D Euclidean distance-field contour pure-pursuit planner along the inner island bank
     (`bank_offset_px ~ 54 px`), pairing smoothed island-contour steering with true water-edge
     distance (`min(island_dist, real_water_dist)`) so corner rounding never triggers false inland pulls.
3. `detect_river_fish`:
   - Hybrid ONNX YOLOv8n (`FishDetectorAI`) + OpenCV local-contrast submerged silhouette /
     minnow-school (`river_cv`) + gold-rimmed high-quality fish (`river_gold`) detector,
     strictly gated inside segmented river pools and immune to tree shadows cast on water.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from tidekit.coastal.ai import get_fish_detector
from tidekit.coastal.vision import FishShadow, PLAYER_SCREEN_CENTER
from tidekit.river.profiles import DIM_SNOW_NAMES, PROFILES, UNCONFIRMED, RiverEnvironment, RiverProfile


RIVER_FISH_MAX_Y = 595
RIVER_PLAYER_FEET = (640.0, 432.0)


@dataclass(frozen=True)
class RiverRingPlan:
    """2D distance-field inner-ring pure-pursuit plan (1280x720 normalized)."""

    water_side: str  # "left" (clockwise around island) | "right" (counter-clockwise)
    bearing_deg: float  # [-180, +180]: >0 steer right, <0 steer left
    preview_bearing_deg: float  # farther lookahead bearing for proactive corner speed control
    dist_to_lane_px: float  # player distance to planned patrol contour (px)
    player_water_dist_px: float  # player distance inside island to nearest moat edge (px)
    target_xy: tuple[float, float]
    nearest_xy: tuple[float, float]
    preview_xy: tuple[float, float]
    arc_ahead_px: float
    water_ratio: float
    ahead_corridor_water_ratio: float


@dataclass
class RiverAdaptiveTracker:
    """Session-scoped online EMA lighting tracker and per-PC reticle gain cache.

    Exposes `reticle_gain_x`, `reticle_gain_y`, and `branch_scale(branch)` so it can be
    passed directly to `coastal_vision.aim_and_cast_reticle(..., tracker=...)`.
    """

    reticle_gain_x: float | None = None
    reticle_gain_y: float | None = None
    confirmed_frames: int = 0
    ema_log_br: float = 0.35
    ema_log_gr: float = 0.78
    environment: RiverEnvironment | None = None
    branch_bias: dict[str, float] = field(
        default_factory=lambda: {
            "ai_fish": 1.0,
            "ai_gold": 1.0,
            "river_cv": 1.0,
            "river_gold": 1.0,
        }
    )

    def branch_scale(self, branch: str) -> float:
        return float(self.branch_bias.get(branch, 1.0))

    def observe_water(
        self,
        bb: np.ndarray,
        gg: np.ndarray,
        rr: np.ndarray,
        water_mask: np.ndarray,
        *,
        mode: str,
        step: int = 4,
    ) -> None:
        sub = water_mask[::step, ::step] > 0
        if int(np.count_nonzero(sub)) < 180:
            return
        bs = np.maximum(bb[::step, ::step][sub], 4.0)
        gs = np.maximum(gg[::step, ::step][sub], 4.0)
        rs = np.maximum(rr[::step, ::step][sub], 4.0)

        med_lbr = float(np.median(np.log(bs / rs)))
        med_lgr = float(np.median(np.log(gs / rs)))

        alpha = 1.0 if self.confirmed_frames == 0 else (0.20 if mode == "static_day" else 0.10)
        self.ema_log_br = (1.0 - alpha) * self.ema_log_br + alpha * med_lbr
        self.ema_log_gr = (1.0 - alpha) * self.ema_log_gr + alpha * med_lgr
        self.confirmed_frames += 1


def build_river_hud_mask(h: int, w: int) -> np.ndarray:
    """Mask static HUD overlays in 1280x720 (or arbitrary scaled resolution)."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[: max(1, int(round(h * 68 / 720))), int(round(w * 0.55)) :] = 255
    hud[: max(1, int(round(h * 180 / 720))), : int(round(w * 0.25))] = 255
    hud[int(round(h * 0.87)) :, : int(round(w * 0.16))] = 255
    hud[int(round(h * 0.72)) :, int(round(w * 0.80)) :] = 255
    return hud


def ahead_corridor_river_ratio(water_mask: np.ndarray | None) -> float:
    """Return river-water fraction inside the character's immediate forward walking corridor."""
    if water_mask is None or getattr(water_mask, "ndim", 0) < 2 or water_mask.size == 0:
        return 0.0
    h, w = water_mask.shape[:2]
    y0, y1 = int(round(h * 235.0 / 720.0)), int(round(h * 410.0 / 720.0))
    x0, x1 = int(round(w * 555.0 / 1280.0)), int(round(w * 725.0 / 1280.0))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(np.mean(water_mask[y0:y1, x0:x1] > 0))


def is_facing_river_wall(water_mask: np.ndarray | None) -> bool:
    """Return True when the river moat spans BOTH top-left and top-right ahead while the lower screen is dry land.

    This happens when the player turns head-on into the lake (e.g. next to a coastal fruit tree or
    vertical 1-tile divider bridge), where walking forward (`W`) would run straight into the cliff/lake.
    Normal parallel patrol and 90-deg corners always keep substantial water in the lower half (`bot_w > 0.14`)
    or keep water confined to one side.
    """
    if water_mask is None or getattr(water_mask, "ndim", 0) < 2 or water_mask.size == 0:
        return False
    h, w = water_mask.shape[:2]
    y0, y1 = int(round(h * 60.0 / 720.0)), int(round(h * 340.0 / 720.0))
    tl = water_mask[y0:y1, int(round(w * 40.0 / 1280.0)) : int(round(w * 600.0 / 1280.0))]
    tr = water_mask[y0:y1, int(round(w * 680.0 / 1280.0)) : int(round(w * 1240.0 / 1280.0))]
    bot = water_mask[int(round(h * 460.0 / 720.0)) : int(round(h * 680.0 / 720.0)), :]
    if tl.size == 0 or tr.size == 0 or bot.size == 0:
        return False
    tl_w = float(np.mean(tl > 0))
    tr_w = float(np.mean(tr > 0))
    bot_w = float(np.mean(bot > 0))
    return (tl_w >= 0.20) and (tr_w >= 0.20) and (bot_w <= 0.14)


def _seeded_water_regions(mask: np.ndarray, seeds: np.ndarray, minimum: int) -> np.ndarray:
    """Count seed pixels once instead of scanning the whole image for every component."""
    count, labels = cv2.connectedComponents(mask)
    accepted = np.bincount(labels[seeds != 0], minlength=count) >= minimum
    accepted[0] = False
    return accepted[labels]


def _recover_upper_pool(
    mask: np.ndarray, hsv: np.ndarray, bgr: np.ndarray, side: str,
    std_v: np.ndarray, std_h: np.ndarray,
) -> None:
    """Seed an isolated warm pool across a divider only beside a sustained foam ribbon."""
    h, w = mask.shape
    cols = slice(0, int(w * 0.59)) if side == "left" else slice(int(w * 0.41), w)
    roi = np.s_[int(h * 0.10):int(h * 0.46), cols]
    upper = mask[roi]
    if np.mean(upper > 0) >= 0.48:
        return
    hue, sat, val = cv2.split(hsv[roi])
    foam = ((val >= 155) & (sat <= 90)).astype(np.uint8)
    foam = cv2.morphologyEx(foam, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(foam) < 65:
        return
    b, g, r = cv2.split(bgr[roi])
    olive = (
        (hue >= 38) & (hue <= 65) & (sat >= 72) & (sat <= 172)
        & (val >= 46) & (val <= 148) & (g - r >= 11)
        & (b - r >= -42) & (b >= 0.43 * r)
        & (std_v[roi] <= 8) & (std_h[roi] <= 2.4)
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    patches = cv2.morphologyEx(olive.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(patches)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 480 or bw < 28 or bh < 16 or y > 22:
            continue
        pool = labels == i
        if np.mean(upper[pool] > 0) > 0.75 or np.mean(olive[pool]) < 0.65:
            continue
        if np.median(std_h[roi][pool]) > 1.65 or np.median(std_v[roi][pool]) > 5.5:
            continue
        rim = cv2.dilate(pool.astype(np.uint8), np.ones((15, 15), np.uint8))
        if np.count_nonzero(np.any((rim & foam) != 0, axis=1)) >= 12:
            upper[pool] = 255


def is_cool_river_day(hsv: np.ndarray) -> bool:
    """Snow light puts both broadleaf crowns and water in the same teal band."""
    grass = cv2.inRange(hsv, (39, 105, 90), (52, 192, 230))
    if cv2.countNonZero(grass) < grass.size * 0.035:
        return False
    teal = cv2.inRange(hsv, (71, 85, 52), (88, 162, 166))
    return cv2.countNonZero(teal) >= teal.size * 0.015


def _river_light_bucket(f, legacy):
    from tidekit.vision.env_optical_features import weather_particle_evidence
    v, high, s = f["V"], f["p78"], f["S"]
    r, b, g = f["rb"], f["bg"], f["greenH"]
    evidence = weather_particle_evidence(f)
    if legacy == "night" and high < 106:
        return legacy
    if (legacy in ("dusk", "twilight") and high >= 119 and v >= 95 and 74 <= f["waterH"] <= 87
            and b <= -7 and g >= 38 and f["warm"] < .115 and s >= 125):
        return "day_sunny"
    if (legacy == "day_snow" and b <= -26 and f["waterH"] <= 79 and f["snow"] < .04
            and s > 145 and evidence == "unknown"):
        return "day_sunny"
    if legacy == "twilight" and (evidence == "rain" or f["streaks"] >= 13) and v < 80:
        return legacy
    if v <= 83 and r < 5:
        return "night"
    if r > 27 and (g <= 36 or f["warm"] > .075 or high < 115):
        return "dusk"
    if v < 105 and high < 117:
        return "twilight"
    if evidence == "rain" and high >= 106:
        return "day_rain"
    if (evidence == "snow" and ((s < 146 and g <= 56 and -18 <= b <= 3) or f["snow"] > .12)
            and legacy != "day_sunny"):
        return "day_snow"
    if (evidence == "unknown" and -25 <= b <= -17 and 80 <= f["waterH"] <= 84
            and g >= 43 and high >= 136 and abs(r) < 13):
        return "day_overcast"
    if legacy is None and g >= 36 and r > -10 and high >= 125 and b > -25:
        return "day_sunny"
    return legacy


def _observe_river_light(
    env: RiverEnvironment, hsv: np.ndarray, bgr: np.ndarray, water: np.ndarray,
    *, day: float, night: float, night_seed: float, amber: bool, twilight: bool,
    cool_day: bool,
) -> None:
    """Measure grass and pool separately so a shaded crown cannot vote for both."""
    env.observed = None
    # Only debounce a handover. Keep the classifier's raw vote and colour EMA intact.
    env.weak_night = (
        env.active.name == "twilight" and night_seed < 0.05
        and cv2.countNonZero(water) < water.size * 0.08
    )
    env.evidence = f"day={day:.2f}, night={night:.2f}, seed={night_seed:.2f}"
    if amber:
        env.observed = "dusk"
    elif twilight:
        env.observed = "twilight"
    elif day < 0.08:
        if night_seed >= 0.03 or night >= 0.05:
            env.observed = "night"
    elif day <= 0.18 and night >= 0.05:
        env.observed = "twilight"
    else:
        hsv = hsv[::2, ::2]
        water = water[::2, ::2]
        h, s, v = cv2.split(hsv)
        b, g, r = cv2.split(bgr[::2, ::2].astype(np.float32, copy=False))
        grass = (
            (water == 0) & (h >= 34) & (h <= 53) & (s >= 110) & (v >= 75)
            & (r - b >= 25) & (g - r >= 12)
        )
        wet = water > 0
        if grass.mean() < 0.055 or wet.mean() < 0.08:
            return
        warm = np.mean((b[grass] <= 0.26 * r[grass]) & (g[grass] <= 1.26 * r[grass]))
        cool = np.mean((h[grass] >= 39) & (s[grass] <= 182) & (b[grass] >= 0.43 * r[grass]))
        teal = cv2.inRange(hsv, (71, 85, 52), (88, 162, 166))
        pool = np.mean(teal[wet] > 0)
        env.evidence += f", warm={warm:.2f}, cool={cool:.2f}, teal={pool:.2f}"
        if warm >= 0.50:
            env.observed = "dusk"
        elif cool_day and cool >= 0.55 and pool >= 0.22:
            env.observed = "day_snow"
        elif cool <= 0.40 or (pool < 0.14 and (cool < 0.55 or not cool_day)):
            env.observed = "day_sunny"


def _trim_cool_day_canopies(
    water: np.ndarray, hsv: np.ndarray, bgr: np.ndarray, std_v: np.ndarray,
) -> None:
    """Separate land-backed crowns from adjoining pools on the 320x180 grid."""
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(bgr)
    grass = (hue >= 34) & (hue <= 59) & (sat >= 75) & (r - b >= 14)
    fruit = (hue >= 125) & (hue <= 174) & (r - g >= 6) & (b - g >= 4) & (val < 185)
    fruit = cv2.morphologyEx(fruit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    leaf = (hue >= 69) & (hue <= 97) & (sat >= 92) & (val >= 28) & (val <= 175)

    # Count textured leaf interiors, not the high gradient along a straight
    # bank. A few dark fish, snowflakes or an isolated ripple cannot fill a tile.
    def density(pixels: np.ndarray, size: int) -> np.ndarray:
        return cv2.blur(pixels.astype(np.float32), (size, size))

    rough = density(leaf & (std_v >= 6.0), 17)
    shade = density(leaf & (val <= 88), 21)
    near_land = density(grass, 45) >= 0.07
    near_fruit = cv2.dilate(fruit, np.ones((61, 61), np.uint8)) > 0
    crown = (
        (water > 0) & leaf & (rough >= 0.22) & (near_land | near_fruit)
        & ((shade >= 0.12) | (rough >= 0.43) | near_fruit)
    )
    crown = cv2.morphologyEx(crown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    crown = cv2.morphologyEx(crown, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Include the smoother tops and the attached green shadow on dry grass.
    fringe = cv2.dilate(crown, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0
    shadow = (hue < 62) & (b - r < 0) & near_land
    cut = fringe & (leaf | shadow | (fruit > 0))
    # A fish beside the bank raises local texture just like a leaf cluster.
    # Protect only compact blue-black cores backed by calmer teal water.
    blue = (
        (hue >= 92) & (hue <= 123) & (sat >= 60) & (val >= 15) & (val <= 105)
        & (b - g >= 4) & ~near_fruit
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8))
    cores = np.zeros_like(water)
    calm = (water > 0) & (hue >= 64) & (hue <= 90) & (val >= 70) & (std_v <= 6)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (9 <= area <= 230 and max(bw, bh) <= 28 and area >= 0.20 * bw * bh):
            continue
        rim = np.s_[max(0, y-10):y+bh+10, max(0, x-10):x+bw+10]
        if not np.any(cut[rim]) or np.mean(calm[rim]) < 0.25:
            continue
        body = np.s_[y:y+bh, x:x+bw]
        pixels = labels[body] == i
        if np.median(g[body][pixels]) <= 0.75 * np.median(g[rim][calm[rim]]):
            cores[body][pixels] = 255
    if cv2.countNonZero(cores):
        # Open notches touch land, so ordinary enclosed-hole filling misses them.
        near_body = cv2.distanceTransform(255 - cores, cv2.DIST_L2, 3) <= 20
        patch = near_body & ~near_fruit & ((leaf & (water > 0)) | (cores > 0))
        contact = (water > 0) & ~cut & calm
        keep = _seeded_water_regions(patch.astype(np.uint8), contact, 25)
        water[cut] = 0
        water[keep] = 255
    else:
        water[cut] = 0


def _trim_foreground_dither(water: np.ndarray, frame: np.ndarray) -> None:
    """The transparent crown's pixel grid disappears on the 320x180 colour pass."""
    h, w = water.shape
    y, x = h * 5 // 8, w // 6
    lower = water[y:, x:w-x]
    if not cv2.countNonZero(lower):
        return
    fh, fw = frame.shape[:2]
    green = frame[y*fh//h:, x*fw//w:(w-x)*fw//w, 1]
    if min(green.shape) < 16:
        return
    # Dense changes on BOTH axes distinguish the grid from a bank or fish outline.
    dx = cv2.absdiff(green[:-1, :-1], green[:-1, 1:])
    dy = cv2.absdiff(green[:-1, :-1], green[1:, :-1])
    coarse = cv2.resize(
        ((dx >= 10) & (dy >= 10)).astype(np.float32), lower.shape[::-1], interpolation=cv2.INTER_AREA
    )
    grid = (cv2.blur(coarse, (7, 7)) >= 0.14).astype(np.uint8)
    grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lower[cv2.dilate(grid, np.ones((7, 7), np.uint8)) > 0] = 0


def _amber_grass_ratio(bgr: np.ndarray) -> float | None:
    """Return the grass B/R reference only under the dark amber cast."""
    b, g, r = cv2.split(bgr.astype(np.float32, copy=False))
    grass = (r >= 45) & (r <= 175) & (g >= 0.83*r) & (g <= 1.18*r) & (b <= 0.30*r)
    if np.count_nonzero(grass) < grass.size * 0.035:
        return None
    orange = (r >= 115) & (r >= 1.3*g) & (g > 1.35*b)
    if np.count_nonzero(orange) < grass.size * 0.003 and np.mean(grass) < 0.12:
        return None
    return float(np.median(b[grass] / r[grass]))


def _recover_amber_water(
    mask: np.ndarray, hsv: np.ndarray, bgr: np.ndarray, grass_br: float,
) -> None:
    """Restore shaded pools at 320x180, independent of the day/night mode switch."""
    h, w = mask.shape
    b, g, r = cv2.split(bgr)
    _, sat, val = cv2.split(hsv)
    # The wall may be the ONLY segmented region. Locate its foam in the
    # original image, not just within the existing water mask.
    foam = ((val >= 150) & (sat <= 85)).astype(np.uint8)
    foam[:8] = 0
    foam[h*2//3:] = 0
    foam = cv2.morphologyEx(foam, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foam)
    rows = np.arange(h)[:, None]
    wall = np.zeros_like(mask, dtype=bool)
    below = np.zeros_like(wall)
    teal = (g >= r + 6) & (b >= 0.70*r) & (val < 150)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < 27 or area < 3*bw or bh > 1.8*bw:
            continue
        cols = slice(x, x+bw)
        strip = labels[:, cols] == i
        edge = h - np.argmax(strip[::-1], axis=0)
        depth = rows - edge
        valid = (strip.sum(axis=0) >= 3) & (strip.sum(axis=0) <= 19)
        above = (depth < 0) & (depth >= -42)
        backed = np.sum(above & teal[:, cols], axis=0) >= 3
        if np.count_nonzero(valid & backed) < 0.30*bw:
            continue
        wall[:, cols] |= above & valid
        below[:, cols] |= (depth >= 0) & (depth <= 12) & valid

    # In shadow G can fall just below R. Relative blue separates the grey
    # pool from golden turf; local texture and seed support exclude foliage.
    v = val.astype(np.float32)
    mean = cv2.blur(v, (5, 5))
    std = np.sqrt(np.maximum(0, cv2.blur(v*v, (5, 5)) - mean*mean))
    olive = (
        (v >= 18) & (v <= 120) & (sat >= 35) & (sat <= 180)
        & (g >= 0.84*r) & (g <= 1.35*r) & (b >= max(0.32, grass_br + 0.16)*r)
        & (b <= 0.90*g) & (std <= np.maximum(3.6, v*0.085)) & ~wall
    )
    olive[80:118, 150:170] = False
    calm = olive & (std <= np.maximum(2.4, v*0.055)) & (b >= max(0.38, grass_br + 0.22)*r)
    mask[wall] = 0
    wet_edge = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    seeds = calm & (below | wet_edge)
    if np.count_nonzero(seeds) < 24:
        return
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pools = cv2.morphologyEx(olive.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pools = cv2.morphologyEx(pools, cv2.MORPH_CLOSE, kernel)
    pools[wall] = 0
    count, regions, stats, _ = cv2.connectedComponentsWithStats(pools)
    support = np.bincount(regions[seeds], minlength=count)
    smooth = np.bincount(regions[calm], minlength=count)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = (areas >= 120) & (support >= 24) & (smooth >= 0.35*areas)
    keep[0] = False
    mask[keep[regions]] = 255


def _recover_twilight_pools(
    mask: np.ndarray, hsv: np.ndarray, bgr: np.ndarray, foam: np.ndarray,
    side: str | None, frame: np.ndarray,
) -> None:
    """Restore broad, calm slate/teal pools on the 320x180 grid under snow light."""
    h, w = mask.shape
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(bgr)
    # Median filtering removes isolated flakes before measuring water texture.
    smooth = cv2.medianBlur(val, 3).astype(np.float32)
    mean = cv2.blur(smooth, (7, 7))
    std = np.sqrt(np.maximum(0.0, cv2.blur(smooth * smooth, (7, 7)) - mean * mean))
    shade = (b >= r - 6) & (b >= g - 22) & (g <= 1.55 * r) & (sat <= 148)
    teal = (hue >= 65) & (b >= r + 8) & (b >= g - 28) & (sat >= 70)
    surface = (
        (shade | teal) & (hue >= 46) & (hue <= 113) & (sat >= 30) & (sat <= 204)
        & (val >= 24) & (val <= 160) & (g >= r + 4) & (foam == 0)
    )
    surface[:17] = False
    surface[80:118, 150:170] = False
    # Never join two pools through a thin strip of foliage or a raised bank.
    calm = surface & (std <= np.clip(mean * 0.047, 1.8, 4.5))
    sheet = (surface & (std <= np.clip(mean * 0.10, 4.0, 9.0))).astype(np.uint8) * 255
    sheet = cv2.morphologyEx(sheet, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sheet = cv2.morphologyEx(sheet, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _trim_cool_day_canopies(sheet, hsv, bgr, std)
    _trim_foreground_dither(sheet, frame)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(sheet)
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if area < 600 or min(bw, bh) < 16 or max(bw, bh) < 42:
            continue
        if side == "left" and x > w * 0.56 and y > h * 0.38:
            continue
        if side == "right" and x + bw < w * 0.44 and y > h * 0.38:
            continue
        region = labels == label
        if np.count_nonzero(calm & region) < area * 0.32:
            continue
        # A detached pool needs a long foam edge or a large open screen edge.
        if np.count_nonzero(region & (mask > 0)) < 90:
            edge = x <= 4 or x + bw >= w - 4 or y <= 21
            if not (edge and area >= 1800):
                rim = cv2.dilate(region.astype(np.uint8), np.ones((11, 11), np.uint8))
                if np.count_nonzero((rim > 0) & (foam > 0)) < 60:
                    continue
        mask[region] = 255


def _recover_night_pools(
    mask: np.ndarray, small_bgr: np.ndarray, foam: np.ndarray, frame: np.ndarray,
    side: str | None,
) -> None:
    """Recover smooth, less saturated pools missed by the strict night seeds."""
    h, w = mask.shape
    # A bright flake can spoil both local variance tests on the original frame.
    denoised = cv2.medianBlur(small_bgr, 3)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    bgr = denoised.astype(np.float32)
    b, g, r = cv2.split(bgr)
    v = val.astype(np.float32)
    mean = cv2.blur(v, (7, 7))
    std = np.sqrt(np.maximum(0.0, cv2.blur(v * v, (7, 7)) - mean * mean))
    surface = (
        (hue >= 76) & (hue <= 112) & (sat >= 100) & (val >= 21) & (val <= 146)
        & (b - r >= 16) & (b - g >= -15) & (g - r >= 6)
        & (std <= np.clip(mean * 0.105, 3.5, 8.0))
    )
    surface[:17] = False
    surface[80:118, 150:170] = False
    core = (
        surface & (b - r >= 22) & (b - g >= -6)
        & (std <= np.clip(mean * 0.053, 1.8, 4.2))
    )
    sheet = cv2.morphologyEx(surface.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sheet = cv2.morphologyEx(sheet, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _trim_cool_day_canopies(sheet, hsv, bgr, std)
    _trim_foreground_dither(sheet, frame)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(sheet)
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if area < 620 or min(bw, bh) < 18 or max(bw, bh) < 48:
            continue
        if y > h * 0.38 and (
            (side == "left" and x > w * 0.55) or (side == "right" and x + bw < w * 0.45)
        ):
            continue
        region = labels == label
        if np.count_nonzero(core & region) < area * 0.24:
            continue
        # Detached shadows in the orchard must not seed a new pool.
        if np.count_nonzero(region & (mask > 0)) < 110:
            open_edge = (x <= 4 or x + bw >= w - 4 or y <= 21) and area >= 1600
            if not open_edge:
                rim = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8))
                if np.count_nonzero((rim > 0) & (foam > 0)) < 55:
                    continue
        mask[region] = 255
        # Fish cores can be much darker than the restored surface. Fill only
        # compact enclosed holes, never a dry strip leading out to the bank.
        roi = np.s_[y:y+bh, x:x+bw]
        holes = (mask[roi] == 0).astype(np.uint8)
        n, pieces, boxes, _ = cv2.connectedComponentsWithStats(holes)
        for i in range(1, n):
            hx, hy, hw, hh, size = boxes[i]
            if size > 420 or hx == 0 or hy == 0 or hx + hw >= bw or hy + hh >= bh:
                continue
            hole = pieces == i
            if np.mean(hue[roi][hole] >= 76) >= 0.65:
                mask[roi][hole] = 255


def river_snow_land(hsv: np.ndarray, *, warm: bool = False, dim: bool = False) -> np.ndarray:
    """Include the grey-blue shadows on a snow bank, but not green leaves."""
    pale = cv2.inRange(hsv, (0, 0, 100), (179, 63, 255))
    if warm:
        # Cream, peach and pink highlights, including the hue wrap at red.
        pale |= cv2.inRange(hsv, (0, 0, 138), (33, 148, 255))
        pale |= cv2.inRange(hsv, (165, 0, 138), (179, 135, 255))
    if dim:
        # The snow sheet cools through grey to blue. Keep dark, saturated
        # teal and low-value ochre out of both the dry lane and cancel bank.
        pale |= cv2.inRange(hsv, (0, 0, 81), (179, 55, 255))
        pale |= cv2.inRange(hsv, (90, 0, 88), (145, 108, 255))
        # Blue snow in shade is considerably more saturated than white
        # daylight snow. Keep the teal channel available for dark pools.
        pale |= cv2.inRange(hsv, (99, 34, 68), (137, 139, 255))
        pale |= cv2.inRange(hsv, (0, 0, 106), (32, 106, 255))
        pale |= cv2.inRange(hsv, (163, 0, 106), (179, 106, 255))
    return pale


def _sunset_snow_tint(hsv: np.ndarray, established: bool) -> np.ndarray:
    """A light cue only. The ground shape and a real pool must still agree."""
    hue, sat, val = cv2.split(hsv)
    return ((val >= 163) & (sat >= (44 if established else 52))
            & (((hue <= 33) & (sat <= 148)) | ((hue >= 165) & (sat <= 135))))


@dataclass
class _SnowLight:
    """One frame only. Never use a previous view's water pixels to steer."""

    previous: str
    name: str | None = None
    bank_v: float = 0.
    bank_br: float = 0.
    hue: int = 0
    value: float = 0.
    bg: float = 0.
    support: int = 0
    cool_bank: np.ndarray | None = None
    bank_s: float = 0.
    blue_sheet: bool = False
    occluded: bool = False
    deep_px: int = 0
    shade_px: int = 0
    recovered: int = 0
    night_core: int = 0
    night_hold: bool = False

    def describe(self) -> str:
        night_info = (f", nightCore={self.night_core}, nightHold={int(self.night_hold)}"
                      if self.previous == "night_snow_ground" else "")
        return (f", bankV={self.bank_v:.0f}, bankBR={self.bank_br:.0f}"
                f", anchorH={self.hue}, anchorV={self.value:.0f}"
                f", anchorBG={self.bg:.0f}, anchorPx={self.support}, recoveryPx={self.recovered}"
                f", bankS={self.bank_s:.0f}, blueBank={int(self.blue_sheet)}, hidden={int(self.occluded)}"
                f", deepPx={self.deep_px}, shadePx={self.shade_px}{night_info}")


def _night_snow_sheet(hsv):
    # Under the fully blue illuminant, the bright bank can exceed S=139.
    # Do not extend that tolerance down into the dark pool or its shadows.
    return cv2.inRange(hsv, (97, 86, 132), (132, 196, 255))


def night_snow_land(hsv):
    """Dry colour for a confirmed night snow bank, including saturated lit snow."""
    return river_snow_land(hsv, warm=True, dim=True) | _night_snow_sheet(hsv)


def night_snow_bridge_tip(frame: np.ndarray, water: np.ndarray) -> bool:
    """Detect a capped post in the walking lane, including a diagonal bridge end."""
    wet = cv2.resize(water, (320, 180), interpolation=cv2.INTER_NEAREST) > 0
    # At the end of a sloping bridge the two pools are on DIFFERENT rows.
    # The near pool can also be partly occluded by a snow-covered tree.
    left, right = wet[:, 54:151], wet[:, 169:266]
    if not ((left[26:82].mean() >= .16 and right[63:133].mean() >= .095)
            or (right[26:82].mean() >= .16 and left[63:133].mean() >= .095)):
        return False
    h, w = frame.shape[:2]
    patch = frame[36*h//180:116*h//180, 113*w//320:207*w//320]
    hsv = cv2.cvtColor(cv2.resize(patch, (94, 80), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    caps = cv2.inRange(hsv, (96, 76, 133), (118, 196, 255))
    # The wall is almost neutral even where it looks brown in daylight.
    # Look vertically above it for a blue cap. Exclude the player and HUD.
    face = cv2.inRange(hsv, (0, 0, 35), (179, 77, 152))
    face[42:, 32:62] = 0
    face[:22] = 0
    face[wet[36:116, 113:207]] = 0
    above = cv2.boxFilter(caps, cv2.CV_32F, (5, 16), anchor=(2, 15), borderType=cv2.BORDER_CONSTANT)
    face[above < 62] = 0
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(face)
    # The ends of the wall are visible even if the sprite hides its middle.
    return any(size >= 45 and bw >= 7 and bh >= 4 and x < 72 and x+bw > 22 and y+bh >= 35
               for x, y, bw, bh, size in stats[1:])


def _night_snow_shoulder(hue, val, bg):
    # On a saturated blue bank, even a smooth snow shadow can pass the
    # daytime texture test. Use the blue excess relative to local exposure.
    return ((hue >= 99) & (bg >= np.maximum(14., .23 * val))
            & ((val >= 73) | (hue >= 103)))


def _dim_snow_band(light, hsv, bgr, ground, std_v, mean, var, var_h, *, zoom):
    """Separate blue snow from simultaneous lit and shaded pool interiors."""
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(bgr)
    bg, br = b-g, b-r
    bank_v = light.bank_v or 150.
    # At dusk snow itself forms a very smooth H102..106 patch. Its shadow
    # has nearly the same saturation as the bright bank. It must not win a
    # single global hue vote over the darker H73..95 water beside it.
    # With a dim foreground (p78 around 110) a calm 85-level pool may
    # be only 20% below its bank. Retain the stricter bright-bank ceiling.
    low = min(111., .72*bank_v + max(0., 146.-bank_v)*.27)
    high = min(148., .90*bank_v)
    shaded = ((hue >= 71) & (hue < 89) & (bg >= -23) & (br >= 7)
              & (g-r >= 10) & (sat >= 86) & (val <= low))
    deep = ((hue >= 85) & (hue <= 112) & (br >= 14) & (g-r >= 5)
            & (bg >= -12) & (bg <= 53) & (sat >= 76)
            & ((val <= low) | ((sat >= 148) & (val <= high))))
    snow_like = ((hue >= 98) & (sat < max(122., light.bank_s + 22.))
                 & (val > min(78., .58*bank_v)))
    visible = (val >= 18) & ~ground & ~snow_like
    night_patrol = light.previous == "night_snow_ground" and not zoom
    if night_patrol:
        # Deep, saturated blue water can share the hue of the lit bank.
        # Keep it only on the dark side of the measured exposure gap.
        night_blue = ((sat >= 187) & (val <= min(98., .54 * bank_v))
                      & (hue >= 89) & (hue <= 107) & (br >= 24) & (g-r >= 8))
        visible |= night_blue & ~ground
        visible &= ~(_night_snow_shoulder(hue, val, bg) & ~night_blue)
        visible &= _night_snow_sheet(hsv) == 0
    visible[:16] = False
    if not zoom:
        visible[80:118, 150:170] = False
    smooth = ((var <= np.clip(.062*mean, 2.1, 5.5)**2) & (var_h <= 12.) & (std_v <= 12.))
    seed = visible & (shaded | deep) & smooth
    seed &= cv2.blur(seed.astype(np.float32), (11, 11)) >= .48
    if night_patrol:
        # A connected interior must support a navigation component. Do not
        # add up isolated smooth fragments on opposite sides of a tree.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
        broad = ((stats[:, cv2.CC_STAT_AREA] >= 145)
                 & (stats[:, cv2.CC_STAT_WIDTH] >= 11) & (stats[:, cv2.CC_STAT_HEIGHT] >= 10))
        broad[0] = False
        seed &= broad[labels]
        interior = seed & (((hue >= 78) & (hue <= 98) & (bg <= 16) & (val <= 92)) | night_blue)
        light.night_core = int(np.count_nonzero(interior))
    light.deep_px = int(np.count_nonzero(seed & deep))
    light.shade_px = int(np.count_nonzero(seed & shaded & ~deep))
    light.support = light.deep_px + light.shade_px
    if light.support < (650 if light.occluded else 300):
        return None
    # Use the blue interior for the phase vote if there is one. A nearby
    # bridge can darken the entire other half of a pool for several frames.
    sample = seed & deep if light.deep_px >= max(360, .18*light.support) else seed
    if night_patrol and light.night_core >= max(360, .18 * light.support):
        sample = interior
    light.hue = int(np.median(hue[sample]))
    light.value = float(np.median(val[sample]))
    light.bg = float(np.median(bg[sample]))
    was_night = light.previous == "night_snow_ground"
    if zoom or light.occluded:
        light.name = light.previous
    else:
        night = (light.value <= (92 if was_night else 80) and (
            bank_v <= (160 if was_night else 139) or
            (float(np.median(sat[sample])) >= (162 if was_night else 178)
             and light.hue >= 80 and light.bg >= -14)))
        # A high V on the blue snow shoulder alone is not a phase change.
        # Release normally when the bank desaturates or the pool warms.
        if (was_night and not night and light.blue_sheet and light.bank_s >= 110
                and light.bank_br >= max(70., .39 * bank_v) and light.hue >= 83
                and light.bg >= -12 and (light.night_core >= 360 or light.bg >= 15)):
            light.night_hold = True
            night = True
        light.name = "night_snow_ground" if night else "twilight_snow_ground"
    # Grow through the colour transition between two calm cores, never
    # through an equally blue snow shoulder or a detached rough canopy.
    extend = (visible & (hue >= 68) & (hue <= 115) & (sat >= 63)
              & (br >= 5) & (g-r >= 3) & (bg >= -27) & (bg <= 57)
              & (val <= high) & ((val <= low+8) | (sat >= 134))
              & (std_v <= np.clip(.20*mean, 6., 17.)))
    reach = cv2.dilate(seed.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    return seed, seed | (extend & reach)


def _snow_pool_band(light, hsv, bgr, ground, std_v, *, dim_bank, established, zoom):
    """Fit a calm water colour on the quarter grid BEFORE applying the old pool mask."""
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(bgr)
    if np.count_nonzero(ground) >= 300:
        light.bank_v = float(np.percentile(val[ground], 70))
        light.bank_br = float(np.median((b-r)[ground]))
        if dim_bank:
            light.bank_s = float(np.median(sat[ground]))
            full_blue = (light.previous == "night_snow_ground" and light.bank_v >= 145
                         and light.bank_br >= .39 * light.bank_v)
            light.blue_sheet = (light.bank_br >= max(16., .19*light.bank_v)
                                and 38 <= light.bank_s <= (196 if full_blue else 139)
                                and np.mean((hue[ground] >= 96) & (hue[ground] <= 142)) >= .55)
            if not light.blue_sheet and light.bank_v > (205 if established else 193):
                return None
            light.cool_bank = ground
    # Suppress flakes before comparing neighbouring hues. A smooth interior
    # must be supported in two dimensions, not just along a narrow bank edge.
    v = cv2.medianBlur(val, 3).astype(np.float32)
    mean = cv2.blur(v, (5, 5))
    var = cv2.blur(v*v, (5, 5)) - mean*mean
    sm_h = cv2.medianBlur(hue, 3).astype(np.float32)
    var_h = cv2.blur(sm_h*sm_h, (5, 5)) - cv2.blur(sm_h, (5, 5))**2
    if light.blue_sheet or light.occluded or (zoom and light.previous in DIM_SNOW_NAMES):
        dark_band = _dim_snow_band(light, hsv, bgr, ground, std_v, mean, var, var_h, zoom=zoom)
        if dark_band is not None or not zoom:
            return dark_band
        # A zoom over amber twilight water may have no blue interior.
    # The unpacked river has time-dependent reflection. Its colour can
    # swing from ochre through olive to blue while bright snow holds V up.
    # Use the bank only as a ceiling, never as a substitute for pool seeds.
    ceiling = min(132., .74 * light.bank_v) if light.bank_v and not zoom else 126.
    yellow = ((hue >= 16) & (hue < 48) & (g >= .66*r) & (b >= .15*r) & (g-b >= 7))
    green = (hue >= 48) & (hue < 78) & (g-r >= 8) & (g-b >= 4)
    # The shared waterH summary can include a blue snow shadow. Accept
    # H=110..119 only on the dark side of the bank, and only for a sheet
    # with measurable saturation. Low-chroma water needs separate support.
    blue = ((hue >= 78) & (hue <= 119) & (b-r >= 11) & (g-r >= 1)
            & (b-g <= 58) & ((hue <= 105) | ((sat >= 82) & (val <= .89*ceiling))))
    slate = ((hue >= 47) & (hue <= 103) & (sat >= 26) & (sat < 55)
             & (g-r >= 4) & (val <= min(87., .8*ceiling)))
    sheet = ((((yellow | green | blue) & (sat >= 38)) | slate) & (sat <= 222)
             & (val >= 19) & (val <= ceiling) & ~ground)
    sheet[:16] = False
    if not zoom:
        sheet[80:118, 150:170] = False
    calm = (sheet & (var <= np.clip(.083*mean, 2.6, 7.)**2)
            & (var_h <= 12.) & (std_v <= 14))
    calm &= cv2.blur(calm.astype(np.float32), (11, 11)) >= .46
    if np.count_nonzero(calm) < 240:
        return None
    # Fit the dominant mode, not the average of two differently lit pools.
    counts = np.bincount(hue[calm], minlength=180)
    peak = int(np.argmax(np.convolve(counts, (1, 2, 3, 4, 3, 2, 1), mode="same")))
    delta = np.abs(hue.astype(np.int16) - peak)
    sample = calm & (delta <= 6)
    light.support = int(np.count_nonzero(sample))
    if light.support < (220 if established else 360):
        return None
    light.hue = int(np.median(hue[sample]))
    light.value = float(np.median(val[sample]))
    light.bg = float(np.median((b-g)[sample]))
    # Hysteresis here separates shade from a sustained colour change. The
    # patrol still requires four votes before changing the cast profile.
    was_night = light.previous == "night_snow_ground"
    was_dim = light.previous in DIM_SNOW_NAMES
    # Snow can be bright well into twilight. Use the bank/pool separation
    # and the local blue shift together, never a clock or a global V cutoff.
    cold = light.hue >= 75 and light.bg >= -18 and light.bank_br >= -12
    blue_night = (light.hue >= (79 if was_night else 84)
                  and light.bg >= (-14 if was_night else -9)
                  and light.value <= (100 if was_night else 86)
                  and light.bank_v <= (158 if was_night else 144) and light.bank_br >= -10)
    if dim_bank and not zoom:
        # Neutral daylight with an emerald pool stays with day_snow_ground.
        # A fresh entry needs two surfaces, including a dark calm pool.
        fading = (light.bank_v <= (162 if established else 146) and light.value <= 90
                  and (light.bank_br >= 8 or light.hue <= 43 or light.hue >= 72))
        reflected = cold and light.bank_v <= (202 if established else 191) and (
            light.bank_br >= 8 or light.bg >= 2 or light.hue >= 88)
        if not (fading or reflected or (established and light.hue <= 43 and light.value <= 94)):
            return None
    if blue_night:
        light.name = "night_snow_ground"
    elif (dim_bank or light.hue <= (38 if was_dim else 34) or light.hue >= (65 if was_dim else 71)
          or light.value <= (56 if was_dim else 49) or light.bank_v < (151 if was_dim else 140)):
        light.name = "twilight_snow_ground"
    else:
        light.name = "dusk_snow_ground"
    if light.name == "dusk_snow_ground" and not was_dim:
        return None  # Preserve the original olive pool on ordinary sunset frames.
    # Extend a dense seed along its own hue/saturation band only. Relative
    # brightness tolerates shade, but never grows onto the snow reference.
    sat0 = float(np.median(sat[sample]))
    close = (sheet & (delta <= 12) & (np.abs(sat.astype(np.float32)-sat0) <= 60)
             & (val >= .44*light.value) & (val <= 1.64*light.value)
             & (std_v <= np.clip(.23*mean, 7., 19.)))
    seed = calm & close & (delta <= 8)
    close &= cv2.dilate(seed.astype(np.uint8), np.ones((29, 29), np.uint8)) > 0
    # A tree shadow can cool part of an amber pool by tens of hue units.
    # Admit only calm patches that actually meet the fitted water. Isolated
    # cold crowns and separate banks must earn their own seeds.
    shade = (sheet & (hue >= 44) & (hue <= 112) & (val <= 1.08*light.value)
             & (g-r >= 4) & (std_v <= np.clip(.14*mean, 4., 10.)))
    if np.count_nonzero(shade & ~close) >= 240:
        shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, zones, stats, _ = cv2.connectedComponentsWithStats(shade)
        edge = cv2.dilate(close.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        hits = np.bincount(zones[edge], minlength=n)
        smooth = np.bincount(zones[calm], minlength=n)
        area = stats[:, cv2.CC_STAT_AREA]
        joined = (area >= 300) & (hits >= 75) & (smooth >= .30*area)
        joined[0] = False
        close |= joined[zones] & edge
        close |= joined[zones] & (cv2.dilate(close.astype(np.uint8), np.ones((39, 39), np.uint8)) > 0)
    return seed, close


def snow_light_changed(frame: np.ndarray, profile: RiverProfile) -> bool:
    """Yield a long multi-cast stop to patrol for a new vote, never vote here."""
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    if profile.warm_snow:
        light = _SnowLight(profile.name)
        pool, _ = _snow_ground_pool(
            hsv, small.astype(np.float32), established=True, zoom=False, warm=True, light=light,
        )
        if pool is not None:
            return light.name is not None and light.name != profile.name
        low = hsv[90:]
        return (np.mean(_sunset_snow_tint(low, True)) < .01
                and np.mean((low[:, :, 1] < 45) & (low[:, :, 2] >= 163)) > .16)
    if np.mean(_sunset_snow_tint(hsv[72:], False)) < .03:
        return False
    pool, _ = _snow_ground_pool(hsv, small.astype(np.float32), established=False, zoom=False, warm=True)
    return pool is not None


def _snow_ground_pool(
    hsv: np.ndarray, bgr: np.ndarray, *, established: bool, zoom: bool, warm: bool = False,
    light: _SnowLight | None = None, night_shadows: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Independent 320x180 bank and adjacent pool evidence for a snow-covered island."""
    hue, sat, val = cv2.split(hsv)
    h, w = val.shape
    # A wide sheet extending into the foreground distinguishes settled snow
    # from scattered flakes, orchard crowns and the foam beyond the pool.
    dim_bank = False
    night_surface = warm and not zoom and light is not None and light.previous == "night_snow_ground"
    if warm and not zoom:
        tint = _sunset_snow_tint(hsv, established)
        start = h // 5 if established else h * 2 // 5
        dim_bank = (np.count_nonzero(tint[start:]) < val.size * (.006 if established else .018)
                    or np.count_nonzero(val >= 153) < val.size * .05)
        # Warm objects may survive in a view whose snow has already cooled.
        # Measure their share on the bright sheet before choosing a bank mask.
        lit_sheet = (val[start:] >= 163) & ((sat[start:] <= 63) | tint[start:])
        dim_bank |= np.count_nonzero(tint[start:]) < np.count_nonzero(lit_sheet) * (.30 if established else .48)
        # In the 17:20 views only a few warm objects passed the old lit
        # test. Measure the *blue* sheet independently of those objects.
        blue_bank = ((hue >= 98) & (hue <= 137) & (sat >= 38) & (sat <= 139) & (val >= 68))
        if night_surface:
            blue_bank |= _night_snow_sheet(hsv) > 0
        front_blue = np.count_nonzero(blue_bank[start:])
        if (front_blue >= val.size * (.035 if established else .070)
                and front_blue >= 3*np.count_nonzero(tint[start:])):
            dim_bank = True
    confirmed_dim = warm and light is not None and light.previous in DIM_SNOW_NAMES
    if confirmed_dim and not zoom and np.mean(tint[start:]) < .028:
        dim_bank = True
    pale = (night_snow_land(hsv) if night_surface and dim_bank
            else river_snow_land(hsv, warm=warm, dim=dim_bank))
    if dim_bank:
        # Base the floor on the foreground, not the upper waterfall. The
        # latter becomes visible when the established crop moves upwards.
        reference = val[h*2//5:][pale[h*2//5:] > 0]
        if reference.size < val.size * .018:
            reference = val[start:][pale[start:] > 0]
        if reference.size:
            bank_floor = max(65., float(np.percentile(reference, 75)) * .76)
            pale[val < bank_floor] = 0
            if front_blue >= .05*val.size:
                # In a low-contrast view the teal pool may satisfy the
                # broad dry-colour mask. Keep it out of the bank reference.
                pale[(hue >= 76) & (hue <= 97) & (sat >= 72)] = 0
    pale[:h // 5 if established else h * 2 // 5] = 0
    if (not zoom and not (confirmed_dim and dim_bank)
            and cv2.countNonZero(pale) < val.size * (.018 if established else .045)):
        return None, 0.

    def local_std(channel):
        plane = channel.astype(np.float32)
        mean = cv2.blur(plane, (5, 5))
        return np.sqrt(np.maximum(0., cv2.blur(plane * plane, (5, 5)) - mean * mean))

    std_v = local_std(val)
    pale[std_v > 10] = 0
    bank = cv2.morphologyEx(pale, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bank)
    bottom = np.bincount(labels[h * 2 // 3:].ravel(), minlength=count)
    bright = np.bincount(labels[val >= (70 if dim_bank else 163)], minlength=count)
    large = ((stats[:, cv2.CC_STAT_AREA] >= 850) & (stats[:, cv2.CC_STAT_WIDTH] >= 28)
             & (bottom >= 280) & (bright >= 100))
    if established:
        large |= ((stats[:, cv2.CC_STAT_AREA] >= 450) & (stats[:, cv2.CC_STAT_WIDTH] >= 18)
                  & (stats[:, cv2.CC_STAT_HEIGHT] >= 16) & (bright >= 85)
                  & (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] >= h // 2))
    large[0] = False
    ground = large[labels]
    ground_ratio = float(ground.mean())
    if warm and not zoom and not dim_bank:
        # Retest the tint on actual connected foreground, away from fruit.
        lit = ground & (val >= 163)
        tinted = np.count_nonzero(ground & tint)
        dim_bank = (tinted < val.size * (.005 if established else .015)
                    or tinted < np.count_nonzero(lit) * (.30 if established else .48))
    if dim_bank:
        # A cool entry needs a broad foreground sheet and an independent
        # dark pool. Never allow a few pale leaves to start the night route.
        blue_front = np.count_nonzero(ground & blue_bank) >= .6*np.count_nonzero(ground)
        entry_min = .048 if blue_front else .075
        if ground_ratio < (.018 if established else entry_min):
            if not confirmed_dim:
                return None, 0.
            # A confirmed bank can leave the frame during a turn. Accept
            # only fresh broad pool interiors, never a cached navigation mask.
            light.occluded = True
            ground = np.zeros_like(ground)
            ground_ratio = 0.
        min_component = 1850 if blue_front else 2600
        if not established and not np.any(large & (stats[:, cv2.CC_STAT_AREA] >= min_component)):
            return None, 0.
    # Only a committed snow cast may lose the ground reference during zoom.
    if not zoom and not dim_bank:
        if (ground_ratio < (.012 if established else .035)
                or np.count_nonzero(ground & (val >= 163)) < (120 if established else 320)
                or np.count_nonzero(val >= 153) < val.size * .05):
            return None, 0. if established or warm else ground_ratio

    b, g, r = cv2.split(bgr)
    band = None
    if warm:
        if light is None:
            light = _SnowLight("dusk_snow_ground")
        band = _snow_pool_band(
            light, hsv, bgr, ground, std_v, dim_bank=dim_bank, established=established, zoom=zoom,
        )
        if dim_bank and band is None:
            if light.blue_sheet and confirmed_dim:
                return None, ground_ratio
            # During a turn, retain a confirmed evening surface when a
            # trunk hides the water. A clear day pool can still take over.
            if (established and ground_ratio >= .035 and light.bank_v <= 196
                    and not (48 <= light.hue <= 73 and light.value >= 72)):
                return None, ground_ratio
            return None, 0.
    # The waterfall is teal and the upper spring is bright cyan. Neither
    # can seed an emerald pool. Shaded water must connect to a calm core.
    std_h = local_std(hue)
    # A measured dim band already supplies both seeds and their connected reach.
    # Do not build daylight/olive masks only to overwrite both arrays below.
    use_band = band is not None and (dim_bank or (zoom and light.deep_px + light.shade_px >= 300))
    if use_band:
        core = band[0]
        if not (light.blue_sheet or light.occluded or zoom):
            core = core & (cv2.blur(core.astype(np.float32), (11, 11)) >= .50)
    else:
        core = (
            (hue >= 56) & (hue <= 72) & (sat >= 70) & (sat <= 185)
            & (val >= 78) & (val <= 181) & (g - b >= 18) & (g - r >= 28)
            & (b - r >= -9) & (std_v <= 8.5) & (std_h <= 3.2)
        )
        if warm:
            # A warm pool can itself satisfy the legacy grass test. Separate it
            # from golden turf by relative blue, fine texture and a dense interior.
            olive = ((hue >= 35) & (hue <= 67) & (sat >= 53) & (sat <= 200)
                     & (val >= 48) & (val <= 171) & (g - r >= 6) & (g - b >= 11)
                     & (b >= .32*r) & (std_v <= 7.5) & (std_h <= 2.6))
            amber = ((hue >= 26) & (hue < 40) & (sat >= 48) & (sat <= 173)
                     & (val >= 40) & (val <= 128) & (g >= .91*r) & (b >= .38*r)
                     & (g - b >= 12) & (std_v <= 5.) & (std_h <= 2.0))
            core |= olive | amber
            if band is not None:
                core |= band[0]
        if established or warm:
            # Midday pools turn olive beside the white wall. At the old H=56 /
            # B-R=-9 boundary a whole sheet could disappear on a single yaw.
            core |= (
                (hue >= 48) & (hue <= 73) & (sat >= 67) & (sat <= 195)
                & (val >= 66) & (val <= 185) & (g - b >= 14) & (g - r >= 22)
                & (b - r >= -27) & (std_v <= 8) & (std_h <= 2.8)
            )
            # Require a broad, calm interior. Snow-capped leaves can contain
            # small smooth green patches separated by high-contrast white edges.
            core &= cv2.blur(core.astype(np.float32), (11, 11)) >= .50
    if np.count_nonzero(core) < (320 if zoom else 240):
        return None, ground_ratio
    if use_band:
        surface = band[1].astype(np.uint8)
    else:
        green = ((hue >= 54) & (hue <= 76) & (g - b >= 10) & (b - r >= -14))
        shade = (hue >= 70) & (hue <= 89) & (val <= 125) & (b - r >= 10)
        if established or warm:
            green |= (hue >= 46) & (hue <= 76) & (g - b >= 9) & (b - r >= -32)
            shade |= ((hue >= 63) & (hue <= 93) & (val <= 132)
                      & (b - r >= 4) & (b - g <= 6))
        surface = (
            (green | shade) & (g - r >= 16) & (sat >= 65) & (sat <= 219)
            & (val >= 39) & (val <= 188) & (std_v <= 15)
        ).astype(np.uint8)
        if established or warm:
            # Let a sharp shadow edge join the underlying pool, without closing
            # across a white divider. Discard foliage mixed with snow or fruit.
            edge = (green | shade) & (sat >= 70) & (sat <= 219) & (g - r >= 13)
            surface[edge & (val >= 34) & (val <= 176) & (std_v <= 34)] = 1
        if warm:
            # Keep the connected shaded extension, but exclude warm snow,
            # bright foam and the ochre wall even when they touch the pool.
            pool = ((hue >= 25) & (hue <= 76) & (sat >= 43) & (sat <= 216)
                    & (val >= 32) & (val <= 184) & (g >= .88*r)
                    & (g - b >= 7) & (b >= .29*r) & (std_v <= 19)
                    & ((hue >= 35) | ((val <= 132) & (b >= .34*r))))
            surface[pool] = 1
            if band is not None:
                surface[band[1]] = 1
    if established or warm:
        cap = (sat < 65) & (val >= 136)
        if warm:
            cap |= (river_snow_land(hsv, warm=True) > 0) & (val >= 138)
            surface[cap | ground] = 0
        rough = (std_v >= 12) | (std_h >= 6)
        crown = ((cv2.blur(cap.astype(np.float32), (15, 15)) > .10)
                 & (cv2.blur(rough.astype(np.float32), (15, 15)) > .50))
        fruit = (hue <= 19) & (sat >= 110) & (val >= 95) & (r - g >= 33)
        fruit = cv2.morphologyEx(fruit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        crown |= cv2.dilate(fruit, np.ones((11, 11), np.uint8)) > 0
        if night_shadows and night_surface and band is not None and light.name == "night_snow_ground":
            # A cast shadow crosses the G=B boundary. Trace it from measured
            # teal water only, without adding new seeds or changing phase votes.
            teal = ((hue >= 81) & (hue <= 98) & (sat >= 156) & (val >= 27) & (val <= 78)
                    & (g-r >= 16) & (b-r >= 17) & (b-g <= 16) & (g-b <= 14)
                    & ~ground & ~cap & ~crown & (std_h <= 4.) & (std_v <= 10.))
            teal[:16] = False
            teal[80:118, 150:170] = False
            dense_teal = teal & (cv2.blur(teal.astype(np.float32), (7, 7)) >= .62)
            # Only follow a continuous sheet. A tree, pillar or blue snow
            # between two patches must not be bridged by a wide dilation.
            if np.any(dense_teal & (surface == 0)):
                surface[_seeded_water_regions(dense_teal.astype(np.uint8), band[0], 90)] = 1
        surface[crown] = 0
        # A real lawn survives the green-grass test over a wide, smooth
        # area. Do not let a previous snow vote latch onto a thawed island.
        if not zoom and not warm:
            grass = ((hue >= 34) & (hue <= 46) & (sat >= 110) & (val >= 75)
                     & (b - r <= -25) & (g - r >= 12) & (std_v < 8))
            if np.mean(grass) > .10:
                return None, 0.
    if not zoom:
        surface[81:117, 150:170] = 0  # 720p player exclusion on the quarter grid
    k3 = np.ones((3, 3), np.uint8)
    surface = cv2.morphologyEx(surface, cv2.MORPH_OPEN, k3)
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, k3)
    if band is not None:
        surface[ground | cap | crown] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(surface)
    seeds = np.bincount(labels[core], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = ((area >= 420) & (seeds >= 100) & (seeds >= .10 * area)
            & (stats[:, cv2.CC_STAT_WIDTH] >= 15) & (stats[:, cv2.CC_STAT_HEIGHT] >= 12))
    if established or warm:
        # Do not turn a detached crown into a second bank. A large sunlit
        # seed can support a much wider connected swath of blue tree shade.
        keep |= (area >= 2000) & (seeds >= 180) & (seeds >= .045 * area)
        keep &= ((area >= 800) | ((seeds >= 180) & (seeds >= .32 * area)))
    keep[0] = False
    if (established or warm) and not zoom and np.any(keep & (area >= 4800)) and np.any(fruit):
        # A snow-capped fruit tree beside a bridge can leave a disconnected
        # green underside right beside the feet. Never remove the main pool.
        for i in np.flatnonzero(keep & (area < 3000)):
            x, y, bw, bh, _ = map(int, stats[i])
            if (x < 8 or x+bw > w-8 or y < 8 or y+bh > h-8
                    or x > 184 or x+bw < 136 or y > 128 or y+bh < 70):
                continue
            roi = np.s_[max(0, y-12):y+bh+12, max(0, x-12):x+bw+12]
            component = (labels[roi] == i).astype(np.uint8)
            rim = (cv2.dilate(component, np.ones((21, 21), np.uint8)) > 0) & (component == 0)
            if (np.count_nonzero(fruit[roi][rim]) >= 6 and np.mean(cap[roi][rim]) >= .12
                    and np.mean(crown[roi][rim]) >= .18):
                keep[i] = False
    wet = keep[labels].astype(np.uint8) * 255
    if cv2.countNonZero(wet) < val.size * (.05 if zoom else .025):
        return None, ground_ratio
    if not zoom:
        near = cv2.dilate(wet, np.ones((33, 33), np.uint8))
        if warm and not established:
            # A new vote needs a sizeable pool next to the same bank. Do
            # not infer a pool from snow alone or from an isolated tree.
            if (not np.any(keep & (area >= 1550) & (seeds >= 320))
                    or np.count_nonzero(ground & (near > 0)) < 100):
                return None, ground_ratio
        # A trunk can separate all visible dry snow from the pool by more
        # than 64 screen pixels. Require a substantial open sheet instead.
        wide_pool = (established and cv2.countNonZero(wet) >= .09 * wet.size
                     and np.any(keep & (seeds >= 450) & (area >= 2400)))
        if warm and light.occluded:
            wide_pool = wide_pool and np.any(keep & (seeds >= 800) & (area >= 3600))
        if not wide_pool and np.count_nonzero(ground & (near > 0)) < 60:
            return None, ground_ratio

    # Dark fish, rings and caustics make holes in the green sheet. Repair
    # enclosed pockets only. Never close across a snow divider or canopy.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(wet))
    for i in range(1, count):
        x, y, bw, bh, size = stats[i]
        if size > 520 or max(bw, bh) > 40 or x == 0 or y == 0 or x+bw >= w or y+bh >= h:
            continue
        roi = np.s_[y:y+bh, x:x+bw]
        hole = labels[roi] == i
        if (established or warm) and size >= 30 and np.mean(crown[roi][hole]) > .30:
            continue
        if np.mean(ground[roi][hole]) > .05 or np.mean(sat[roi][hole] < 60) > .35:
            continue
        wet[roi][hole] = 255
    if not zoom:
        wet[81:117, 150:170] = 0
    return wet, ground_ratio


def _snow_shadow_pool(light: _SnowLight, hsv, raw, *, established: bool):
    """Use current-frame legacy components only with a separate, connected snow bank."""
    ground = light.cool_bank
    if ground is None or ground.shape != raw.shape or cv2.countNonZero(raw) < .035*raw.size:
        return None
    hue, sat, val = cv2.split(hsv)
    # Neutral water can lose hue as the reflected light crosses grey. Here
    # the independent river segmenter supplies geometry, not a colour prior.
    dark = (val >= 17) & (val <= min(121., .72*light.bank_v)) & (sat <= 230)
    sheet = (raw > 0) & dark & ~ground
    if light.blue_sheet:
        # A raw 50-75% mask often contains blue snow itself. Never copy it
        # or let the bright H102 shoulder become a new isolated water seed.
        sheet &= ((hue >= 70) & (hue <= 113) & (sat >= 67)
                  & ((hue < 98) | (val <= 78) | (sat >= max(122., light.bank_s + 22.))))
    if light.previous == "night_snow_ground" and light.blue_sheet:
        # The legacy fallback must not reintroduce the rejected blue shoulder.
        b, g, _ = cv2.split(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        sheet &= ~_night_snow_shoulder(hue, val, b.astype(np.int16) - g)
    sheet[:17] = False
    sheet[81:117, 150:170] = False
    v = cv2.medianBlur(val, 3).astype(np.float32)
    avg = cv2.blur(v, (7, 7))
    variance = cv2.blur(v*v, (7, 7)) - avg*avg
    calm = sheet & (variance <= np.clip(.075*avg, 2.3, 6.)**2)
    sheet &= variance <= np.clip(.17*avg, 5., 14.)**2
    wet = cv2.morphologyEx(sheet.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(wet)
    area = stats[:, cv2.CC_STAT_AREA]
    support = np.bincount(labels[calm], minlength=n)
    bank_rim = cv2.dilate(ground.astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
    contact = np.bincount(labels[bank_rim], minlength=n)
    keep = ((area >= (1300 if established else 2150)) & (contact >= 120)
            & (support >= .36*area) & (stats[:, cv2.CC_STAT_WIDTH] >= 30)
            & (stats[:, cv2.CC_STAT_HEIGHT] >= 22))
    if light.previous == "night_snow_ground" and light.blue_sheet:
        core = calm & (hue >= 73) & (hue <= 98) & (val <= 92)
        core_px = np.bincount(labels[core], minlength=n)
        keep &= (core_px >= 240) & (core_px >= .16 * area)
    keep[0] = False
    candidate = keep[labels]
    if not np.any(keep):
        return None
    sample = candidate & calm
    pool_h = float(np.median(hue[sample]))
    pool_v = float(np.median(val[sample]))
    pool_s = float(np.median(sat[sample]))
    if not (pool_h >= 73 or pool_s <= 54 or (established and pool_h <= 42)):
        return None
    if not established and not light.blue_sheet and (light.bank_v > 187 or (pool_v > 92 and light.bank_br < 8)):
        return None
    # Repair compact enclosed fish holes only inside the original water.
    filled = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    filled[~dark | ground | (raw == 0)] = 0
    if light.blue_sheet:
        filled[~sheet & (val >= 78)] = 0
    filled[81:117, 150:170] = 0
    return filled * 255


def _night_snow_entry(hsv, bgr, night_seeds, features, day_grass, night_grass):
    """Require separate ground and pool evidence before promoting a plain night vote."""
    if (not features or night_seeds is None or day_grass >= .025 or night_grass >= .045
            or features["warm"] >= .035 or features["p78"] < 148 or features["p24"] > 105
            or features["p78"] - features["p24"] < 58 or not 83 <= features["waterH"] <= 115
            or features["bg"] < -12 or features["S"] < 95):
        return None
    h, w = hsv.shape[:2]
    blue = _night_snow_sheet(hsv) > 0
    if np.count_nonzero(blue[h//2:]) < .022 * h * w:
        return None
    # Reuse the exact segmentation that the committed profile will run.
    # A median over all blue pixels is not a water measurement: waterH can
    # be dominated by the illuminated snow well above the actual river.
    probe = _SnowLight("night_snow_ground")
    pool, ratio = _snow_ground_pool(hsv, bgr, established=True, zoom=False, warm=True, light=probe)
    if (pool is None or probe.occluded or not probe.blue_sheet or probe.cool_bank is None
            or ratio < .04 or probe.bank_v < 145 or probe.bank_br < max(58., .37*probe.bank_v)
            or not 95 <= probe.bank_s <= 196 or np.count_nonzero(pool) < .07*pool.size):
        return None
    bank = probe.cool_bank & blue
    if np.count_nonzero(bank[h//2:]) < .018*h*w:
        return None
    seeds = cv2.resize(night_seeds, (w, h), interpolation=cv2.INTER_AREA) >= 100
    dark = (pool > 0) & seeds & (hsv[:, :, 2] <= min(110., .64 * probe.bank_v))
    if np.count_nonzero(dark) < max(580, .12 * cv2.countNonZero(pool)):
        return None
    # A waterfall high in the frame is not an island. Require a sizeable
    # dark component with an adjacent foreground bank and a calm interior.
    rim = cv2.dilate(bank.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pool)
    core = np.bincount(labels[dark], minlength=count)
    contact = np.bincount(labels[rim], minlength=count)
    supported = (stats[:, cv2.CC_STAT_AREA] >= .045 * pool.size) & (core >= 480) & (contact >= 90)
    if not np.any(supported[1:]):
        return None
    probe.name = "night_snow_ground"
    return pool, ratio, probe, int(core[supported].sum())


def _fill_river_water(frame, mask, cfg, features):
    """Only extend a substantial, overlapping seed. Never feed repairs back into the EMA."""
    if (not features or not cfg.min_high <= features["p78"] <= cfg.max_high
            or cv2.countNonZero(mask) < mask.size * .025):
        return mask
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    candidates = cv2.inRange(hsv, cfg.lower, cfg.upper)
    b, g, r = cv2.split(frame.astype(np.int16))
    bg = b - g
    candidates[(bg < cfg.bg[0]) | (bg > cfg.bg[1]) | (b - r < cfg.br_min)] = 0
    candidates[(hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 123)] = 0
    candidates &= cv2.dilate(mask, np.ones((45, 45), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    overlap = np.bincount(labels[mask > 0], minlength=len(stats))
    keep = (stats[:, cv2.CC_STAT_AREA] >= 3200) & (overlap >= 128)
    keep[0] = False
    if keep.any():
        wall, ribbon = detect_waterfall_wall_mask(frame, mask)
        # Reject mixed shoreline pixels and narrow spray streaks, preserving every seed.
        interior = cv2.erode(candidates, np.ones((5, 5), np.uint8))
        mask[keep[labels] & (interior > 0) & ~wall & ~ribbon] = 255
    return mask


def segment_river_water(
    bgr: np.ndarray,
    *,
    water_side: str | None = None,
    tracker: RiverAdaptiveTracker | None = None,
    environment: RiverEnvironment | None = None,
    profile: RiverProfile = UNCONFIRMED,
    probe_env: RiverEnvironment | None = None,
    aiming: bool = False,
) -> np.ndarray:
    """Return binary uint8 mask (0/255) of freshwater river pools across Day, Dusk, and Night."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return np.zeros((720, 1280), dtype=np.uint8)

    orig_h, orig_w = bgr.shape[:2]
    session = environment or probe_env or (tracker.environment if tracker is not None else None)
    current = session.active if session is not None else profile
    on_snow = current.snow_ground and (session is None or session.env_mode == "active")
    # During a confirmed snow patrol measure the current pool once. A broad
    # pool and a continuous bank give the same vote as the full path below.
    # Ambiguous frames still run the lighting classifier and handover logic.
    snow_pool, ground_ratio = None, 0.
    warm_ground_ratio = 0.
    snow_name = "day_snow_ground"
    light = _SnowLight(current.name)
    if on_snow:
        snow_bgr = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        snow_hsv = cv2.cvtColor(snow_bgr, cv2.COLOR_BGR2HSV)
        snow_f = snow_bgr.astype(np.float32)
        # Check the bank tint before taking the large-pool shortcut. Zoom,
        # bite and recovery probes follow the committed profile without voting.
        if current.warm_snow or environment is not None:
            snow_pool, ground_ratio = _snow_ground_pool(
                snow_hsv, snow_f, established=current.warm_snow, zoom=aiming, warm=True, light=light,
                night_shadows=current.name == "night_snow_ground" and not aiming,
            )
            warm_ground_ratio = ground_ratio
            if snow_pool is not None or current.warm_snow:
                snow_name = light.name or (current.name if current.warm_snow else "dusk_snow_ground")
        if snow_pool is None and (not current.warm_snow or (not aiming and not ground_ratio)):
            # The island is already known to carry snow. When the tint
            # clears, retain the daylight detector's shaded-pool support.
            day_pool, day_ground = _snow_ground_pool(
                snow_hsv, snow_f, established=True, zoom=aiming,
            )
            if day_pool is not None or not current.warm_snow:
                snow_name = "day_snow_ground"
                snow_pool, ground_ratio = day_pool, day_ground
        if (snow_pool is not None and environment is None and not light.occluded
                and (aiming or light.cool_bank is None or cv2.countNonZero(snow_pool) >= (
                    .14 if light.blue_sheet else .08)*snow_pool.size)):
            return cv2.resize(snow_pool, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        if environment is None and (aiming or (light.cool_bank is None and (
                ground_ratio >= .035 or (current.warm_snow and warm_ground_ratio >= .018)))):
            return np.zeros((orig_h, orig_w), np.uint8)
        if (snow_pool is not None and ground_ratio >= .06 and environment is not None
                and snow_name == current.name):
            pool_ratio = cv2.countNonZero(snow_pool) / snow_pool.size
            if pool_ratio >= .14 and environment.pending is None:
                environment.observed = environment.proposed = current.name
                environment.legacy = None
                environment.weak_night = environment.patchy_night = False
                environment.evidence = (
                    f"legacy=skipped, proposed={current.name}, env_mode=active, "
                    f"snow_ground={ground_ratio:.3f}, green_pool={pool_ratio:.3f}"
                )
                if current.warm_snow:
                    environment.evidence += light.describe()
                return cv2.resize(snow_pool, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    # Run pixel classification & texture filters at 1/2 scale (640x360) since morphological
    # aggregation happens at 320x180 — ~4.5x faster CPU throughput with cleaner anti-aliased features.
    half_scale = (orig_w >= 800) and (orig_h >= 450)
    work_bgr = (
        cv2.resize(bgr, (orig_w // 2, orig_h // 2), interpolation=cv2.INTER_AREA)
        if half_scale
        else bgr
    )
    h, w = work_bgr.shape[:2]
    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0].astype(np.int16)
    ss = hsv[:, :, 1].astype(np.int16)
    vv = hsv[:, :, 2].astype(np.int16)
    bb = work_bgr[:, :, 0].astype(np.float32)
    gg = work_bgr[:, :, 1].astype(np.float32)
    rr = work_bgr[:, :, 2].astype(np.float32)
    br = bb - rr

    # Detect daytime green grass (H in [34, 53], G > R + 12, excluding yellow star tiles H <= 33 / R >= G)
    # vs nighttime cool-green grass (H in [54, 70], G >> B)
    day_green_grass = (
        (hh >= 34)
        & (hh <= 53)
        & (ss >= 110)
        & (vv >= 75)
        & (br <= -25.0)
        & ((gg - rr) >= 12.0)
    )
    day_grass_ratio = float(np.mean(day_green_grass))
    night_green_grass = (
        (hh >= 54)
        & (hh <= 70)
        & (ss >= 100)
        & (vv >= 30)
        & (br >= -12.0)
        & (br <= 16.0)
        & ((gg - bb) >= 16.0)
    )
    night_grass_ratio = float(np.mean(night_green_grass))
    warm_land = ((hh >= 4) & (hh <= 54) & (ss >= 50)) | (br <= -10.0)

    night_seed_u8: np.ndarray | None = None
    night_ext_u8: np.ndarray | None = None
    early_night_seed_u8: np.ndarray | None = None
    early_night_ext_u8: np.ndarray | None = None
    night_shallow_u8: np.ndarray | None = None
    day_std_v: np.ndarray | None = None
    day_std_h: np.ndarray | None = None
    lbr_day = None
    if day_grass_ratio >= 0.08:
        # Precompute local value texture (`std_v`) once so both `tier_sunlit` (green-teal pine/cypress
        # canopy exclusion) and `shaded_ext` (shaded pool hysteresis) share the same fast blur.
        vv_df = vv.astype(np.float32)
        k19_d = 9 if half_scale else 19
        mu_dv = cv2.blur(vv_df, (k19_d, k19_d))
        day_std_v = np.sqrt(np.maximum(0.0, cv2.blur(vv_df * vv_df, (k19_d, k19_d)) - mu_dv * mu_dv))
        # Local minimum texture (`erode(std_v)` and illuminant-invariant `erode(std_h)`):
        # water beside fish shadows or waterfall foam still has glassy calm water (`std_v ~ 2.4..3.1`,
        # `std_h ~ 0.4..1.0`) within 4-8px, whereas conical dark-teal pine canopies stay jagged across
        # every neighborhood (`min_std_v >= 4.6`, or in dark sunset shadow `min_std_v/V >= 0.06` &
        # `min_std_h >= 1.40..2.15`).
        hh_df = hh.astype(np.float32)
        mu_dh = cv2.blur(hh_df, (k19_d, k19_d))
        day_std_h = np.sqrt(np.maximum(0.0, cv2.blur(hh_df * hh_df, (k19_d, k19_d)) - mu_dh * mu_dh))
        k_el_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k19_d, k19_d))
        day_min_std = cv2.erode(day_std_v, k_el_d)
        day_min_std_h = cv2.erode(day_std_h, k_el_d)
        smooth_overlap = (hh >= 70) | (br >= 15.0) | ((bb - gg) > -36.0) | (day_min_std <= 4.6)
        # Sunlit teal + bright afternoon emerald river water
        # During cool blue-evening (`dgr <= 0.18 & ngr >= 0.05`), grass itself shifts to
        # `H 54..59, B-R -12..-5, G-R +44, B-G -56`, so disable the green-emerald 2nd branch
        # and `tier_warm_olive` (blue-evening pools have `B-R >= +12, B-G >= -16, H >= 66`).
        is_cool_evening = (day_grass_ratio <= 0.18) and (night_grass_ratio >= 0.05)
        tier_sunlit = (
            (~warm_land)
            & (vv >= 88)
            & (hh >= 62)
            & (hh <= 112)
            & (ss >= 85)
            & (br >= 5.0)
            & ((hh >= 72) | ((gg - rr) >= 34.0))
            & smooth_overlap
        )
        if not is_cool_evening:
            tier_sunlit = tier_sunlit | (
                (vv >= 98)
                & (hh >= 57)
                & (hh <= 112)
                & (ss >= 95)
                & (ss <= 155)
                & (br >= -10.0)
                & ((gg - rr) >= 43.0)
                & smooth_overlap
            )
        # Tree-shaded river water (water red-absorption shifts H >= 72, S >= 120, B-R >= 12,
        # while staying glassy smooth in BOTH luminance (`min_std <= min(3.0, 0.048*V)`) and
        # hue (`min_std_h <= 1.35`) vs shadowed conical pine needles (`min_std/V >= 0.063`,
        # `min_std_h 1.40..2.15`); strong cyan-blue pools `B-R >= 28` pass directly).
        tier_shaded = (
            (~warm_land)
            & (vv >= 30)
            & (hh >= 72)
            & (hh <= 116)
            & (ss >= 120)
            & (br >= 12.0)
            & (
                (br >= 28.0)
                | (
                    (day_min_std <= np.minimum(3.0, vv_df * 0.048))
                    & (day_min_std_h <= 1.35)
                )
            )
        )
        # Warm-afternoon & golden-hour smooth olive river water (15:30-16:30):
        # Skip during late dusk/twilight (`day_grass_ratio <= 0.12`) or cool blue-evening
        # (`is_cool_evening`), where grass shifts into `H 50..59, B-R -14..-5`.
        tier_warm_olive = np.zeros((h, w), dtype=bool)
        if water_side in ("left", "right") and day_grass_ratio > 0.12 and not is_cool_evening:
            pdg_day = (
                (hh >= 24)
                & (hh <= 42)
                & (ss >= 135)
                & (vv >= 95)
                & (br <= -50.0)
                & ((gg - rr) >= 1.0)
            )
            if int(np.count_nonzero(pdg_day)) >= (250 if not half_scale else 600):
                lbr_day = np.log(np.maximum(bb, 4.0) / np.maximum(rr, 4.0))
                ref_lbr_day = float(np.median(lbr_day[pdg_day]))
                warm_sunlit_olive = (
                    (hh >= 45)
                    & (hh <= 59)
                    & (ss >= 95)
                    & (ss <= 162)
                    & (vv >= 62)
                    & (vv <= 145)
                    & (br >= -28.0)
                    & (br <= 6.0)
                    & ((gg - rr) >= 24.0)
                    & (lbr_day >= max(ref_lbr_day + 0.72, -0.68))
                    & (day_std_v <= 4.0)
                )
                opp_sunlit_olive = (
                    (hh >= 47)
                    & (hh <= 59)
                    & (ss >= 95)
                    & (ss <= 148)
                    & (vv >= 82)
                    & (vv <= 145)
                    & (br >= -22.0)
                    & (br <= 6.0)
                    & ((gg - rr) >= 24.0)
                    & (lbr_day >= max(ref_lbr_day + 0.72, -0.68))
                    & (day_std_v <= 4.4)
                )
                opp_sunlit_olive[int(h * 0.48) :, :] = False
                if water_side == "left":
                    warm_sunlit_olive[:, int(w * 0.50) :] = opp_sunlit_olive[:, int(w * 0.50) :]
                else:
                    warm_sunlit_olive[:, : int(w * 0.50)] = opp_sunlit_olive[:, : int(w * 0.50)]
                tier_warm_olive = warm_sunlit_olive
        static_water = tier_sunlit | tier_shaded | tier_warm_olive
    else:
        static_water = np.zeros((h, w), dtype=bool)
        # Nighttime & dawn blue-teal river pools (two-stage hysteresis):
        # - Stage 1 (`S >= 196..198, B-R >= 28..30`): cuts out nighttime/dawn fruit tree canopies
        #   (`S_med ~ 182..187`, `BR_med ~ 29`) at the pixel level BEFORE connected components so
        #   coastal trees NEVER merge into pools, preserving upper waterfall pools & split pockets.
        # - Stage 2 (`night_shallow_u8`): full connected-component hysteresis growth from confirmed
        #   Stage 1 pools across brighter dawn & shallow near-bank water (`S >= 172, V 56..140,
        #   minV15 >= 56, BR_mu >= 44, smooth std21`), preventing the near 65% of the river pool
        #   from disappearing during night->dawn lighting shifts while keeping 0% tree leakage.
        vv_nf = vv.astype(np.float32)
        k11 = 5 if half_scale else 11
        k21 = 11 if half_scale else 21
        k15 = 7 if half_scale else 15
        mu_nv = cv2.blur(vv_nf, (k11, k11))
        std_nv = np.sqrt(np.maximum(0.0, cv2.blur(vv_nf * vv_nf, (k11, k11)) - mu_nv * mu_nv))
        mu21_nv = cv2.blur(vv_nf, (k21, k21))
        std21_nv = np.sqrt(np.maximum(0.0, cv2.blur(vv_nf * vv_nf, (k21, k21)) - mu21_nv * mu21_nv))
        min15_nv = cv2.erode(vv_nf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k15, k15)))
        mu_br_nv = cv2.blur(br, (k15, k15))
        bg_diff = bb - gg
        # Deep-night pools (`S >= 196..198, B-R >= 28..30`) plus evening/dawn cyan-teal pools
        # (`S >= 182, muBR >= 68, min15 >= 82, glassy std11 <= 3.8 & std21 <= 7.0`):
        # Cool-evening sunlit fruit tree tops reach S ~ 181..190 & muBR ~ +56..+66, but always
        # stay textured (`std11 >= 5.0, std21 >= 8.9`), whereas evening water is glassy smooth
        # (`std11 2.7..3.3, std21 5.1..6.3`) with much stronger blue excess (`muBR +71..+80, min15 90..101`).
        evening_seed_bool = (
            (hh >= 86)
            & (hh <= 116)
            & (ss >= 182)
            & (vv >= 76)
            & (vv <= 165)
            & (br >= 66.0)
            & (mu_br_nv >= 68.0)
            & (min15_nv >= 82.0)
            & (bg_diff >= 4.0)
            & (std_nv <= 3.8)
            & (std21_nv <= 7.0)
        )
        # Early-night / deep-evening calm pools (`17:25..18:05`, S 180..197, V 26..105, B-R 24..66,
        # B-G >= 0, glassy smooth `std11 <= 2.4 & std21 <= 3.9` vs night trees `S 167..173, B-G -3..-5,
        # std11 2.2..4.0, std21 4.3..7.7`): closes the gap between `evening_seed_bool` (`V>=76, BR>=66`)
        # and `night_seed_bool` (`S>=198`).
        early_night_seed_bool = (
            (hh >= 89)
            & (hh <= 116)
            & (ss >= 180)
            & (vv >= 26)
            & (vv <= 105)
            & (br >= 24.0)
            & (bg_diff >= 0.0)
            & (std_nv <= np.minimum(2.4, vv_nf * 0.036))
            & (std21_nv <= np.minimum(3.9, vv_nf * 0.058))
        )
        # Bridge-shadowed deep-night pools (`H 79..85, S >= 198, B-G -16..-6, B-R >= 24`, glassy
        # `std11 <= 3.8 & std21 <= 6.5` vs textured night trees `S_med ~ 178..184, std11 >= 5.0, std21 >= 8.4`):
        # prevents 1-tile bridge shadows from hiding half the adjacent night river pool.
        night_shaded_seed = (
            (hh >= 79)
            & (hh <= 116)
            & (ss >= 198)
            & (vv >= 30)
            & (vv <= 85)
            & (br >= 24.0)
            & (bg_diff >= -16.0)
            & (std_nv <= 3.8)
            & (std21_nv <= 6.5)
        )
        night_shaded_ext = (
            (hh >= 79)
            & (hh <= 116)
            & (ss >= 196)
            & (vv >= 28)
            & (vv <= 88)
            & (br >= 24.0)
            & (bg_diff >= -16.0)
            & (std_nv <= 4.2)
            & (std21_nv <= 7.2)
        )
        night_seed_bool = (
            (hh >= 86)
            & (hh <= 116)
            & (ss >= 198)
            & (vv >= 26)
            & (vv <= 158)
            & (br >= 30.0)
            & (bg_diff >= -6.0)
            & (std_nv <= 4.8)
        ) | evening_seed_bool | night_shaded_seed
        night_ext_bool = (
            (hh >= 85)
            & (hh <= 116)
            & (ss >= 196)
            & (vv >= 24)
            & (vv <= 165)
            & (br >= 28.0)
            & (bg_diff >= -8.0)
            & (std_nv <= 7.5)
        ) | (
            (hh >= 86)
            & (hh <= 116)
            & (ss >= 178)
            & (vv >= 70)
            & (vv <= 170)
            & (br >= 62.0)
            & (mu_br_nv >= 65.0)
            & (min15_nv >= 78.0)
            & (bg_diff >= 2.0)
            & (std_nv <= 4.4)
            & (std21_nv <= 7.8)
        ) | night_shaded_ext
        early_night_ext_bool = (
            (hh >= 88)
            & (hh <= 116)
            & (ss >= 178)
            & (vv >= 24)
            & (vv <= 108)
            & (br >= 22.0)
            & (bg_diff >= 0.0)
            & (std_nv <= np.minimum(2.6, vv_nf * 0.038))
            & (std21_nv <= np.minimum(4.1, vv_nf * 0.060))
        )
        night_shallow_bool = (
            (hh >= 82)
            & (hh <= 104)
            & (ss >= 172)
            & (vv >= 56)
            & (vv <= 140)
            & (br >= 38.0)
            & (bg_diff >= -16.0)
            & (min15_nv >= 56.0)
            & (mu_br_nv >= 44.0)
            & ((std21_nv <= 5.2) | ((mu_br_nv >= 62.0) & (ss >= 184) & (std21_nv <= 8.5)))
        )
        night_seed_u8 = night_seed_bool.astype(np.uint8) * 255
        night_ext_u8 = night_ext_bool.astype(np.uint8) * 255
        early_night_seed_u8 = early_night_seed_bool.astype(np.uint8) * 255
        early_night_ext_u8 = early_night_ext_bool.astype(np.uint8) * 255
        night_shallow_u8 = night_shallow_bool.astype(np.uint8) * 255

    used_mode = "static_day" if day_grass_ratio >= 0.08 else "static_night"
    rel_water = np.zeros((h, w), dtype=bool)
    # Only fall back to Dusk/Sunset relative log-chromaticity when NEITHER daytime grass NOR
    # nighttime cool-green grass is present, OR during golden-hour dusk/sunset when bright warm
    # grass drives foreground river water olive (`static_water` drops below 6%, or <16% under
    # deep golden-hour grass `ref_log_br <= -1.62` while only far waterfalls stay cyan).
    night_seed_px = int(np.count_nonzero(night_seed_u8)) if night_seed_u8 is not None else 0
    static_w_px = int(np.count_nonzero(static_water))
    pure_day_grass_pre = (
        (hh >= 20)
        & (hh <= 44)
        & (ss >= 175)
        & (vv >= 55)
        & (br <= -36.0)
        & (((gg - rr) >= 1.0) | ((vv <= 155) & ((gg - rr) >= -16.0)))
    )
    deep_sunset_pre = False
    if day_grass_ratio >= 0.08 and int(h * w * 0.06) <= static_w_px < int(h * w * 0.22):
        if int(np.count_nonzero(pure_day_grass_pre)) >= (250 if not half_scale else 600):
            _pre_lbr = float(
                np.median(
                    np.log(
                        np.maximum(bb[pure_day_grass_pre], 4.0)
                        / np.maximum(rr[pure_day_grass_pre], 4.0)
                    )
                )
            )
            _pre_lgr = float(
                np.median(
                    np.log(
                        np.maximum(gg[pure_day_grass_pre], 4.0)
                        / np.maximum(rr[pure_day_grass_pre], 4.0)
                    )
                )
            )
            deep_sunset_pre = (_pre_lbr <= -1.42) and (_pre_lgr <= 0.22)
    is_twilight_dgr = day_grass_ratio <= 0.12
    is_cool_ev_scene = (day_grass_ratio <= 0.18) and (night_grass_ratio >= 0.05)
    need_rel_fallback = (
        (day_grass_ratio < 0.08 and night_seed_px < int(h * w * 0.03))
        or (
            day_grass_ratio >= 0.08
            and (
                static_w_px < int(h * w * 0.06)
                or deep_sunset_pre
                or ((is_twilight_dgr or is_cool_ev_scene) and static_w_px < int(h * w * 0.20))
            )
        )
    )
    tw_mode_active = False
    if need_rel_fallback:
        # Dusk / Sunset illuminant-invariant log-chromaticity segmentation:
        # Under any multiplicative ambient tint (sunset orange), water's red absorption keeps
        # both log(B/R) and log(G/R) well above inland grass & foliage.
        ry0, ry1 = int(h * 0.66), int(h * 0.92)
        if water_side == "right":
            rx0, rx1 = int(w * 0.16), int(w * 0.48)
        elif water_side == "left":
            rx0, rx1 = int(w * 0.52), int(w * 0.84)
        else:
            rx0, rx1 = int(w * 0.40), int(w * 0.60)

        g_ref = np.maximum(gg[ry0:ry1, rx0:rx1], 4.0)
        r_ref = np.maximum(rr[ry0:ry1, rx0:rx1], 4.0)
        b_ref = np.maximum(bb[ry0:ry1, rx0:rx1], 4.0)
        h_ref = hh[ry0:ry1, rx0:rx1]
        v_ref = vv[ry0:ry1, rx0:rx1]
        # Exclude bright warm yellow star paving tiles so they cannot skew the grass reference downward
        yellow_star_ref = (v_ref >= 120) & (h_ref <= 45) & ((b_ref - r_ref) <= -30.0)
        valid_ref = (v_ref >= 14) & (~yellow_star_ref)

        log_br_map = lbr_day if lbr_day is not None else np.log(np.maximum(bb, 4.0) / np.maximum(rr, 4.0))
        log_gr_map = np.log(np.maximum(gg, 4.0) / np.maximum(rr, 4.0))

        pure_day_grass = pure_day_grass_pre
        grass_only_ref = valid_ref & (h_ref <= 42) & ((b_ref - r_ref) <= -50.0)
        min_pdg = 250 if not half_scale else 600
        if int(np.count_nonzero(pure_day_grass)) >= min_pdg:
            ref_log_br = float(np.percentile(log_br_map[pure_day_grass], 50))
            ref_log_gr = float(np.percentile(log_gr_map[pure_day_grass], 50))
        elif int(np.count_nonzero(grass_only_ref)) >= 250:
            ref_log_br = float(np.percentile(np.log(b_ref[grass_only_ref] / r_ref[grass_only_ref]), 50))
            ref_log_gr = float(np.percentile(np.log(g_ref[grass_only_ref] / r_ref[grass_only_ref]), 50))
        elif day_grass_ratio < 0.08 and int(np.count_nonzero(valid_ref)) >= 300:
            ref_log_br = float(np.percentile(np.log(b_ref[valid_ref] / r_ref[valid_ref]), 50))
            ref_log_gr = float(np.percentile(np.log(g_ref[valid_ref] / r_ref[valid_ref]), 50))
        else:
            frame_grass_ref = (
                (hh >= 20)
                & (hh <= 44)
                & (ss >= 110)
                & (vv >= 50)
                & (br <= -35.0)
            )
            if int(np.count_nonzero(frame_grass_ref)) >= 300:
                ref_log_br = float(np.percentile(log_br_map[frame_grass_ref], 50))
                ref_log_gr = float(np.percentile(log_gr_map[frame_grass_ref], 50))
            elif tracker is not None and tracker.confirmed_frames >= 3:
                ref_log_br = tracker.ema_log_br - 0.80
                ref_log_gr = tracker.ema_log_gr - 0.30
            else:
                ref_log_br = None
                ref_log_gr = None

        if ref_log_br is not None and ref_log_gr is not None:
            vv_rf = vv.astype(np.float32)
            hh_rf = hh.astype(np.float32)
            k19_r = 9 if half_scale else 19
            k7_r = 7 if half_scale else 13
            if day_std_v is not None and day_std_h is not None:
                std_vr, std_hr = day_std_v, day_std_h
            else:
                mu_vr = cv2.blur(vv_rf, (k19_r, k19_r))
                std_vr = np.sqrt(np.maximum(0.0, cv2.blur(vv_rf * vv_rf, (k19_r, k19_r)) - mu_vr * mu_vr))
                mu_hr = cv2.blur(hh_rf, (k19_r, k19_r))
                std_hr = np.sqrt(np.maximum(0.0, cv2.blur(hh_rf * hh_rf, (k19_r, k19_r)) - mu_hr * mu_hr))
            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k7_r, k7_r))
            min_vr = cv2.erode(std_vr, k_er)
            min_hr = cv2.erode(std_hr, k_er)
            # 1) Pink-magenta twilight smooth slate-water (`17:05..17:15`):
            #    desaturated mirror-smooth slate-olive (`S 30..165, B-R -8..+65, lGR 0.10..0.36`).
            tw_seed = (
                (hh >= 38)
                & (hh <= 112)
                & (ss >= 30)
                & (ss <= 165)
                & (vv >= 28)
                & (vv <= 96)
                & (br >= -8.0)
                & (br <= 65.0)
                & ((gg - rr) >= 4.0)
                & ((bb - gg) >= -20.0)
                & (log_br_map >= -0.18)
                & (log_gr_map >= 0.10)
                & (log_gr_map <= 0.36)
                & (std_vr <= 2.4)
                & (min_vr <= np.minimum(1.7, vv_rf * 0.038))
            )
            tw_ext = (
                (hh >= 36)
                & (hh <= 114)
                & (ss >= 26)
                & (ss <= 178)
                & (vv >= 22)
                & (vv <= 104)
                & (br >= -12.0)
                & (br <= 70.0)
                & ((gg - rr) >= 3.0)
                & ((bb - gg) >= -24.0)
                & (log_br_map >= -0.24)
                & (log_gr_map >= 0.08)
                & (log_gr_map <= 0.39)
                & (min_vr <= np.minimum(2.4, vv_rf * 0.048))
            )
            # 2) Cool blue-evening smooth slate/teal water (`17:15..17:50`, bridging seamlessly
            #    into `static_night` `S >= 182`): `H 66..116, S 85..198, B-R >= +12, B-G >= -16`,
            #    illuminant-invariant smoothness (`stdV/V <= 0.056, minV/V <= 0.033, minH <= 1.50`)
            #    separates calm evening pools (`minV/V 0.021..0.031`) from evening trees (`0.059..0.070`).
            tw_blue_seed = (
                (hh >= 66)
                & (hh <= 116)
                & (ss >= 85)
                & (ss <= 198)
                & (vv >= 28)
                & (vv <= 105)
                & (br >= 12.0)
                & ((bb - gg) >= -16.0)
                & ((gg - rr) >= 10.0)
                & (log_br_map >= 0.30)
                & (std_vr <= np.minimum(3.2, vv_rf * 0.056))
                & (min_vr <= np.minimum(1.70, vv_rf * 0.033))
                & (min_hr <= 1.50)
            )
            tw_blue_ext = (
                (hh >= 62)
                & (hh <= 116)
                & (ss >= 75)
                & (ss <= 215)
                & (vv >= 22)
                & (vv <= 115)
                & (br >= 10.0)
                & ((bb - gg) >= -20.0)
                & ((gg - rr) >= 8.0)
                & (log_br_map >= 0.25)
                & (min_vr <= np.minimum(2.15, vv_rf * 0.041))
                & (min_hr <= 1.65)
            )
            rel_twilight = np.zeros((h, w), dtype=bool)
            tw_comb_seed = tw_seed | tw_blue_seed
            if int(np.count_nonzero(tw_comb_seed)) >= (40 if half_scale else 120):
                tw_u8 = (tw_comb_seed | tw_ext | tw_blue_ext).astype(np.uint8) * 255
                tw_u8 = cv2.morphologyEx(
                    tw_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                )
                rel_twilight = _seeded_water_regions(tw_u8, tw_comb_seed, 30 if half_scale else 80)

            # Never enter twilight slate/blue mode during golden/deep-orange sunset (`ref_log_br <= -1.42
            # & ref_log_gr <= 0.22`, even when a dense forest pushes `REAL_dgr < 0.08` & `REAL_ngr >= 0.12`).
            is_sunset_ref = (ref_log_br <= -1.42) and (ref_log_gr <= 0.22)
            tw_seed_cnt = int(np.count_nonzero(tw_seed))
            tw_blue_cnt = int(np.count_nonzero(tw_blue_seed))
            min_tw_dom = 1600 if half_scale else 6400
            if (not is_sunset_ref) and (
                (day_grass_ratio < 0.08 and night_grass_ratio >= 0.05)
                or (
                    (is_twilight_dgr or is_cool_ev_scene)
                    and (tw_seed_cnt >= min_tw_dom or tw_blue_cnt >= (900 if half_scale else 3600))
                )
            ):
                tw_mode_active = True
                rel_cool_wf = (
                    (vv >= 72)
                    & (hh >= 78)
                    & (br >= 34.0)
                    & ((bb - gg) >= 8.0)
                    & (log_br_map >= 0.45)
                )
                rel_water = rel_twilight | rel_cool_wf
                static_water = static_water & ((vv >= 70) | (br >= 28.0))
                if int(np.count_nonzero(rel_water)) >= 80:
                    used_mode = "rel_chromaticity"
            else:
                # Warm golden-hour / 16:30-16:55 deep orange sunset olive water:
                # Physically distinguished from normal green afternoon grass (`log(G/R) ~ +0.30`) by
                # orange-shifted grass (`ref_log_br <= -1.42, ref_log_gr <= 0.22`) whenever EITHER
                # `day_grass_ratio >= 0.08` OR `pure_day_grass` (which captures peak orange sunset
                # grass where `H` drops to `28..35` and `day_green_grass` falls below 8%) is >= 4%.
                pure_dg_ratio = float(np.mean(pure_day_grass))
                is_dusk_grass = (day_grass_ratio < 0.08) or (ref_log_br <= -1.30)
                is_deep_sunset = (
                    ((day_grass_ratio >= 0.08) or (pure_dg_ratio >= 0.04))
                    and (ref_log_br <= -1.42)
                    and (ref_log_gr <= 0.22)
                )
                if is_deep_sunset:
                    rel_cool = (
                        (vv >= 74)
                        & (hh >= 58)
                        & (br >= 30.0)
                        & (log_br_map >= max(ref_log_br + 0.45, 0.28))
                        & (log_gr_map >= ref_log_gr + 0.34)
                    )
                else:
                    rel_cool = (
                        (vv >= 18)
                        & (hh >= 58)
                        & (log_br_map >= max(ref_log_br + 0.45, 0.28))
                        & (log_gr_map >= ref_log_gr + 0.34)
                        & ((br >= 25.0) | ((min_hr <= 1.85) & (min_vr <= 3.2)))
                    )
                if is_dusk_grass:
                    rel_warm_seed = (
                        (hh >= 37)
                        & (hh <= 60)
                        & (ss >= 80)
                        & (ss <= 174)
                        & (vv >= 28)
                        & (vv <= 128)
                        & (br >= -36.0)
                        & ((gg - rr) >= 5.0)
                        & ((bb - gg) >= -66.0)
                        & (log_br_map >= max(ref_log_br + 0.55, -0.78))
                        & (log_gr_map >= max(ref_log_gr + 0.02, 0.16))
                        & (std_vr <= np.minimum(3.8, vv_rf * 0.078))
                        & (std_hr <= 1.75)
                    )
                    rel_warm_ext = (
                        (hh >= 37)
                        & (hh <= 66)
                        & (ss >= 78)
                        & (vv >= 18)
                        & (vv <= 135)
                        & (br >= -38.0)
                        & ((gg - rr) >= 5.0)
                        & ((bb - gg) >= -68.0)
                        & (log_br_map >= max(ref_log_br + 0.45, -0.82))
                        & (log_gr_map >= max(ref_log_gr + 0.01, 0.15))
                        & (min_vr <= (np.minimum(4.6, vv_rf * 0.090) if is_deep_sunset else 3.0))
                        & (min_hr <= (2.60 if is_deep_sunset else 1.75))
                    )
                    if is_deep_sunset:
                        deep_olive_seed = (
                            (hh >= 31)
                            & (hh <= 46)
                            & (ss >= 85)
                            & (ss <= 174)
                            & (vv >= 30)
                            & (vv <= 122)
                            & (br >= -48.0)
                            & (br <= -10.0)
                            & ((gg - rr) >= 1.5)
                            & ((bb - gg) >= -66.0)
                            & (log_br_map >= max(ref_log_br + 0.56, -1.00))
                            & (log_br_map <= -0.26)
                            & (log_gr_map >= max(ref_log_gr - 0.04, 0.01))
                            & (log_gr_map <= 0.34)
                            & (std_vr <= 3.8)
                            & (std_hr <= 1.40)
                        )
                        deep_olive_ext = (
                            (hh >= 30)
                            & (hh <= 48)
                            & (ss >= 80)
                            & (ss <= 176)
                            & (vv >= 22)
                            & (vv <= 128)
                            & (br >= -50.0)
                            & (br <= -8.0)
                            & ((gg - rr) >= 1.0)
                            & ((bb - gg) >= -68.0)
                            & (log_br_map >= max(ref_log_br + 0.48, -1.04))
                            & (log_br_map <= -0.22)
                            & (log_gr_map >= max(ref_log_gr - 0.06, 0.00))
                            & (log_gr_map <= 0.36)
                            & (min_vr <= 3.6)
                            & (min_hr <= 1.55)
                        )
                        # Strip dark pine-shadow pixels from `static_water` before seeding/merging
                        static_water = static_water & ((vv >= 74) | (br >= 30.0))
                        # When a deep-orange sunset olive river pool dominates (`H 31..46`, >= 2x the
                        # cooler dusk `H >= 49` seed count), keep ONLY the olive water extension so
                        # the river NEVER bridges into adjacent darker blue-green `H >= 49` pine/fruit trees!
                        min_olive_px = 1500 if half_scale else 6000
                        olive_cnt = int(np.count_nonzero(deep_olive_seed))
                        cool_dusk_cnt = int(np.count_nonzero(rel_warm_seed & (hh >= 49)))
                        if olive_cnt >= min_olive_px and olive_cnt >= cool_dusk_cnt * 2:
                            rel_warm_seed = deep_olive_seed
                            rel_warm_ext = deep_olive_ext
                        else:
                            rel_warm_seed = rel_warm_seed | deep_olive_seed
                            rel_warm_ext = rel_warm_ext | deep_olive_ext
                    anchor_u8 = (rel_warm_seed | static_water).astype(np.uint8) * 255
                    if int(np.count_nonzero(rel_warm_seed)) >= 80 or (is_deep_sunset and int(np.count_nonzero(anchor_u8)) >= 80):
                        ext_u8 = (rel_warm_seed | rel_warm_ext | static_water).astype(np.uint8) * 255
                        ext_u8 = cv2.morphologyEx(ext_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                        rel_warm = _seeded_water_regions(ext_u8, anchor_u8, 60)
                    else:
                        rel_warm = rel_warm_seed
                else:
                    rel_warm = np.zeros((h, w), dtype=bool)
                rel_water = (rel_cool | rel_warm) if is_deep_sunset else (rel_cool | rel_warm | rel_twilight)
                if day_grass_ratio < 0.08 or int(np.count_nonzero(rel_water)) >= 80:
                    used_mode = "rel_chromaticity"
        elif tracker is not None and tracker.confirmed_frames >= 3:
            rel_water = (
                (vv >= 18)
                & (hh >= 58)
                & (log_br_map >= max(tracker.ema_log_br - 0.22, 0.28))
                & (log_gr_map >= tracker.ema_log_gr - 0.20)
            )
            used_mode = "ema_fallback"

    water = (static_water | rel_water).astype(np.uint8) * 255
    foam_min_v = 165 if day_grass_ratio >= 0.08 else 118
    # White waterfall foam becomes near-achromatic pinkish/warm white (`S <= 42`, arbitrary hue)
    # under deep orange sunset; exclude top HUD strip (`y < 0.095*h`) so bright white HUD icons
    # never bridge onto upper river pools, and gate by `w_dil` below.
    sunset_white_foam = (vv >= foam_min_v) & (ss <= 42)
    sunset_white_foam[: int(h * 0.095), :] = False
    foam = (
        ((vv >= foam_min_v) & (ss <= 118) & (hh >= 48) & (hh <= 125))
        | sunset_white_foam
    ).astype(np.uint8) * 255

    # Water-side texture-gated hysteresis growth for tree-shadowed pool halves:
    # Large tree shadows on river water drop H to 56..63 and B-R to -8..+5, overlapping single-pixel
    # foliage colors, while staying spatially flat (local std_V <= 10.5 vs leafy canopy edges 16..35)
    # and lying on the moat half of the screen (`water_side`). Growing connected components only
    # from `water` seeds recovers ~99% of tree-shaded pools with 0% leakage onto side trees.
    shaded_ext: np.ndarray | None = None
    if day_grass_ratio >= 0.08 and water_side in ("left", "right") and (not tw_mode_active) and (not is_cool_ev_scene):
        if day_std_v is not None:
            std_v = day_std_v
        else:
            vv_f = vv.astype(np.float32)
            k19 = 9 if half_scale else 19
            mu_v = cv2.blur(vv_f, (k19, k19))
            std_v = np.sqrt(np.maximum(0.0, cv2.blur(vv_f * vv_f, (k19, k19)) - mu_v * mu_v))
        ext_shaded = (
            (hh <= 116)
            & (ss >= 88)
            & (
                (
                    (hh >= 58)
                    & (vv >= 54)
                    & (ss >= 92)
                    & (br >= -3.0)
                    & ((gg - rr) >= 26.0)
                    & (std_v <= 5.5)
                )
                | (
                    (hh >= 70)
                    & (vv >= 45)
                    & (br >= 12.0)
                    & ((bb - gg) >= -26.0)
                    & ((gg - rr) >= 35.0)
                    & (std_v <= 10.5)
                )
                | (
                    (hh >= 53)
                    & (vv >= 70)
                    & (br >= -12.0)
                    & ((gg - rr) >= 34.0)
                    & (std_v <= 5.5)
                )
                | (
                    (hh >= 50)
                    & (vv >= 94)
                    & (br >= -20.0)
                    & ((gg - rr) >= 32.0)
                    & (std_v <= 6.2)
                )
                | (
                    (hh >= 54)
                    & (vv >= 98)
                    & (ss >= 95)
                    & (br >= -12.0)
                    & ((gg - rr) >= 43.0)
                    & (std_v <= 8.5)
                )
                | (
                    (hh >= 48)
                    & (hh <= 59)
                    & (ss >= 95)
                    & (ss <= 162)
                    & (vv >= 62)
                    & (vv <= 145)
                    & (br >= -26.0)
                    & ((gg - rr) >= 26.0)
                    & (std_v <= 4.0)
                )
                | (
                    (hh >= 48)
                    & (hh <= 69)
                    & (ss >= 78)
                    & (ss <= 155)
                    & (vv >= 38)
                    & (vv <= 92)
                    & (br >= -10.0)
                    & ((gg - rr) >= 14.0)
                    & (std_v <= 4.2)
                )
            )
        )
        # Keep lower/darker tree-shaded extension strictly on the water_side half so inland fruit trees
        # never bleed into water.
        if water_side == "right":
            ext_shaded[:, : int(w * 0.51)] = False
        else:
            ext_shaded[:, int(w * 0.49) :] = False

        # Upper-half (y < 0.48*h) river bends wrap across center X; recover only bright smooth emerald
        # water (`V >= 96`, `G-R >= 36`, `std <= 6.2`) or bright emerald (`G-R >= 43`, `std <= 8.5`).
        ext_sunlit_top = (
            (hh >= 51)
            & (hh <= 112)
            & (ss >= 92)
            & (vv >= 96)
            & (br >= -18.0)
            & (
                (((gg - rr) >= 36.0) & (std_v <= 6.2))
                | (((gg - rr) >= 43.0) & (std_v <= 8.5))
            )
        )
        ext_sunlit_top[int(h * 0.48) :, :] = False
        ext_bool = ext_shaded | ext_sunlit_top
        shaded_ext = ext_bool.astype(np.uint8) * 255

    # Mask fixed third-person player sprite at screen center so light-blue hair/outfits
    # never bridge water across the 1-tile grass walkway onto inland tree canopies.
    px0, px1 = int(round(w * 602 / 1280)), int(round(w * 678 / 1280))
    py0, py1 = int(round(h * 322 / 720)), int(round(h * 468 / 720))
    water[py0:py1, px0:px1] = 0
    foam[py0:py1, px0:px1] = 0
    if shaded_ext is not None:
        shaded_ext[py0:py1, px0:px1] = 0
    if night_seed_u8 is not None and night_ext_u8 is not None:
        night_seed_u8[py0:py1, px0:px1] = 0
        night_ext_u8[py0:py1, px0:px1] = 0
        if early_night_seed_u8 is not None and early_night_ext_u8 is not None:
            early_night_seed_u8[py0:py1, px0:px1] = 0
            early_night_ext_u8[py0:py1, px0:px1] = 0
        if night_shallow_u8 is not None:
            night_shallow_u8[py0:py1, px0:px1] = 0

    sw, sh = 320, 180
    w_small = (cv2.resize(water, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255
    if night_seed_u8 is not None and night_ext_u8 is not None:
        ns_sm = (cv2.resize(night_seed_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255
        ne_sm = (cv2.resize(night_ext_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255
        ne_sm = cv2.morphologyEx(
            ne_sm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        ne_sm = cv2.morphologyEx(
            ne_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        ss_sm = cv2.resize(ss.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        hh_sm_n = cv2.resize(hh.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        vv_sm_n = cv2.resize(vv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        std_sm = cv2.resize(std_nv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        std21_sm = cv2.resize(std21_nv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        br_sm = cv2.resize(mu_br_nv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        bg_sm = cv2.resize(bg_diff.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        min15_sm = cv2.resize(min15_nv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        n_nc, l_nc, st_nc, _ = cv2.connectedComponentsWithStats(ne_sm)
        night_grown = np.zeros_like(ne_sm)
        for lbl_nc in range(1, n_nc):
            nx, ny, nbw, nbh, narea = [int(v) for v in st_nc[lbl_nc]]
            if narea < 140:
                continue
            touches_border = (nx <= 3) or (ny <= 3) or (nx + nbw >= sw - 4) or (ny + nbh >= sh - 4)
            comp_nc = l_nc == lbl_nc
            seed_cnt = int(np.count_nonzero(ns_sm[comp_nc]))
            seed_frac = seed_cnt / float(max(1, narea))
            med_s = float(np.median(ss_sm[comp_nc]))
            med_h_n = float(np.median(hh_sm_n[comp_nc]))
            med_v_n = max(25.0, float(np.median(vv_sm_n[comp_nc])))
            med_std = float(np.median(std_sm[comp_nc]))
            med_br = float(np.median(br_sm[comp_nc]))
            med_min15 = float(np.median(min15_sm[comp_nc]))
            is_deep_night = (med_s >= 198.0) and (med_std <= 4.0)
            is_evening_pool = (
                (med_s >= 184.0)
                and (med_br >= 69.0)
                and (med_min15 >= 84.0)
                and (med_std <= 3.7)
            )
            if touches_border:
                valid_nc = (seed_cnt >= 55) and (seed_frac >= 0.48) and (is_deep_night or is_evening_pool)
            else:
                # Preserve upper/mid interior river pools split by waterfalls, divider bridges, or overhanging
                # trees, while rejecting dark-indigo floating conical pine canopies (`V <= 56`, `H >= 98.5`
                # or `std/V >= 0.045`).
                is_dark_pine_blob = (med_v_n <= 56.0) and (
                    (med_h_n >= 98.5) or ((med_std / med_v_n) >= 0.045)
                )
                valid_nc = (
                    (not is_dark_pine_blob)
                    and (narea >= 260)
                    and (ny < int(sh * 0.68))
                    and (seed_cnt >= 100)
                    and (seed_frac >= 0.48)
                    and (
                        ((med_s >= 200.0) and (med_std <= 3.8))
                        or ((med_s >= 186.0) and (med_br >= 72.0) and (med_min15 >= 86.0) and (med_std <= 3.5))
                    )
                )
            if valid_nc:
                night_grown[comp_nc] = 255
        if (
            early_night_seed_u8 is not None
            and early_night_ext_u8 is not None
            and int(np.count_nonzero(night_grown)) < int(sw * sh * 0.20)
        ):
            ens_sm = (cv2.resize(early_night_seed_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255
            ene_sm = (cv2.resize(early_night_ext_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255
            ene_sm = cv2.morphologyEx(
                ene_sm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            ene_sm = cv2.morphologyEx(
                ene_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            n_en, l_en, st_en, _ = cv2.connectedComponentsWithStats(ene_sm)
            for lbl_en in range(1, n_en):
                ex, ey, ebw, ebh, earea = [int(v) for v in st_en[lbl_en]]
                if earea < 140:
                    continue
                comp_en = l_en == lbl_en
                es_cnt = int(np.count_nonzero(ens_sm[comp_en]))
                if es_cnt < 55 or (es_cnt / float(max(1, earea))) < 0.42:
                    continue
                e_touches = (ex <= 3) or (ey <= 3) or (ex + ebw >= sw - 4) or (ey + ebh >= sh - 4)
                e_med_v = max(25.0, float(np.median(vv_sm_n[comp_en])))
                e_med_std = float(np.median(std_sm[comp_en]))
                e_med_std21 = float(np.median(std21_sm[comp_en]))
                e_med_h = float(np.median(hh_sm_n[comp_en]))
                if (
                    float(np.median(ss_sm[comp_en])) >= 181.0
                    and float(np.median(br_sm[comp_en])) >= 24.0
                    and float(np.median(bg_sm[comp_en])) >= 0.0
                    and e_med_std <= min(2.3, e_med_v * 0.032)
                    and e_med_std21 <= min(3.8, e_med_v * (0.056 if e_touches else 0.048))
                    and (e_touches or e_med_h <= 97.5)
                ):
                    night_grown[comp_en] = 255
        if night_shallow_u8 is not None and int(np.count_nonzero(night_grown)) >= 140:
            sh_sm = (cv2.resize(night_shallow_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 105).astype(np.uint8) * 255
            sh_sm = cv2.morphologyEx(
                sh_sm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            sh_sm = cv2.morphologyEx(
                sh_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            union_sh = cv2.bitwise_or(night_grown, sh_sm)
            n_u, l_u, _, _ = cv2.connectedComponentsWithStats(union_sh)
            for lbl_u in range(1, n_u):
                comp_u = l_u == lbl_u
                if int(np.count_nonzero(night_grown[comp_u])) >= 80:
                    night_grown[comp_u] = 255
        if used_mode == "static_night" and cv2.countNonZero(night_grown) >= 450:
            # At the bank the pool can fall below the shallow-water V floor.
            # Extend only through smooth teal shadow attached to a confirmed pool.
            shade = (
                (hh_sm_n >= 78) & (hh_sm_n <= 101) & (ss_sm >= 166)
                & (vv_sm_n >= 21) & (vv_sm_n <= 66) & (br_sm >= 16)
                & (bg_sm >= -13) & (std_sm <= np.minimum(2.5, vv_sm_n * 0.055))
                & (std21_sm <= np.minimum(4.1, vv_sm_n * 0.085))
            ).astype(np.uint8)
            shade[py0*sh//h:(py1*sh+h-1)//h, px0*sw//w:(px1*sw+w-1)//w] = 0
            shade = cv2.morphologyEx(shade, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # A small penumbra can separate the two flat regions. Require a
            # broad contact, and bound the extension to 128 screen pixels.
            edge = cv2.dilate(night_grown, np.ones((7, 7), np.uint8))
            shade[cv2.distanceTransform(255 - night_grown, cv2.DIST_L2, 3) > 32] = 0
            contact = (edge > 0) & (night_grown == 0)
            if water_side in ("left", "right"):
                # On the lower land side a smooth patch of canopy can sit
                # across a thin bank. Do not bridge that gap by dilation.
                cols = np.arange(sw)
                inland = cols < sw * 0.48 if water_side == "right" else cols >= sw * 0.52
                lower_land = (np.arange(sh)[:, None] >= sh * 0.54) & inland
                shade[lower_land & ((ss_sm < 190) | (bg_sm < -6) | (std21_sm > 3.2))] = 0
                contact[lower_land] = False
            night_grown[_seeded_water_regions(shade, contact, 18)] = 255
        w_small = cv2.bitwise_or(w_small, night_grown)
    if shaded_ext is not None:
        comb_u8 = cv2.bitwise_or(water, shaded_ext)
        c_small = (cv2.resize(comb_u8, (sw, sh), interpolation=cv2.INTER_AREA) >= 105).astype(np.uint8) * 255
        c_small = cv2.morphologyEx(
            c_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        w_small[_seeded_water_regions(c_small, w_small, 35)] = 255
    f_small = (cv2.resize(foam, (sw, sh), interpolation=cv2.INTER_AREA) >= 88).astype(np.uint8) * 255

    w_dil = cv2.dilate(w_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    wf_small = cv2.bitwise_or(w_small, cv2.bitwise_and(f_small, w_dil))
    wf_small = cv2.morphologyEx(
        wf_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    wf_small = cv2.morphologyEx(
        wf_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    img_s_f = small_bgr.astype(np.float32)
    if used_mode != "static_night":
        def _std7(channel: int) -> np.ndarray:
            plane = small_hsv[:, :, channel].astype(np.float32)
            mu = cv2.blur(plane, (7, 7))
            return np.sqrt(np.maximum(0.0, cv2.blur(plane * plane, (7, 7)) - mu * mu))

        std7_v_s, std7_h_s = _std7(2), _std7(0)
        if (
            water_side in ("left", "right") and not tw_mode_active and not is_cool_ev_scene
            and np.count_nonzero(pure_day_grass_pre) >= h * w * 0.04
        ):
            _recover_upper_pool(wf_small, small_hsv, img_s_f, water_side, std7_v_s, std7_h_s)
    else:
        std7_v_s = std7_h_s = None
    cool_day = day_grass_ratio >= 0.08 and not tw_mode_active and is_cool_river_day(small_hsv)
    if cool_day:
        _trim_cool_day_canopies(wf_small, small_hsv, img_s_f, std7_v_s)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(wf_small)
    on_side_area = 0
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        if area < 200:
            continue
        if water_side == "left" and x <= int(sw * 0.56):
            on_side_area += int(area)
        elif water_side == "right" and (x + bw) >= int(sw * 0.44):
            on_side_area += int(area)
    # Only drop small/lower opposite-side stray blobs when real river water exists on `water_side`;
    # NEVER erase large upper/outer river pools across a 1-tile divider bridge when facing the lake,
    # otherwise the missing pool turns the lake into fake land and drives the player straight into the water!
    enforce_side_gate = (water_side in ("left", "right")) and (on_side_area >= 450)
    top_edge_y = 19 if used_mode != "static_night" else 12
    any_grass_s = (
        (small_hsv[:, :, 0] <= 46)
        & (small_hsv[:, :, 1] >= 75)
        & ((img_s_f[:, :, 0] - img_s_f[:, :, 2]) <= -18.0)
        & (small_hsv[:, :, 2] >= 25)
    )
    foliage_or_grass_s = (
        (small_hsv[:, :, 0] >= 10)
        & (small_hsv[:, :, 0] <= 68)
        & (small_hsv[:, :, 1] >= 65)
        & (small_hsv[:, :, 2] >= 25)
        & ((img_s_f[:, :, 0] - img_s_f[:, :, 2]) <= 8.0)
    )
    foam_land_s = (small_hsv[:, :, 2] >= 165) & (small_hsv[:, :, 1] <= 118)
    foam_land_s[:22, :] = False
    cliff_foam_s = (
        ((small_hsv[:, :, 0] <= 24) & (small_hsv[:, :, 1] >= 45) & ((img_s_f[:, :, 2] - img_s_f[:, :, 0]) >= 18.0))
        | ((small_hsv[:, :, 2] >= 155) & (small_hsv[:, :, 1] <= 118))
    )
    grass_land_s = (
        (small_hsv[:, :, 0] >= 26)
        & (small_hsv[:, :, 0] <= 56)
        & (small_hsv[:, :, 1] >= 70)
        & (small_hsv[:, :, 2] >= 70)
    )
    dark_wall_s = small_hsv[:, :, 2] <= 75
    ring_k = np.ones((11, 11), np.uint8)
    dusk_ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    def _comp_touches_edge(cx_b: int, cy_b: int, cw_b: int, ch_b: int) -> bool:
        return (
            (int(cx_b) <= 4)
            or (int(cy_b) <= top_edge_y)
            or (int(cx_b + cw_b) >= sw - 5)
            or (int(cy_b + ch_b) >= sh - 5)
        )

    clean_small = np.zeros_like(wf_small)
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        if area < 180:
            continue
        touches_edge = _comp_touches_edge(int(x), int(y), int(bw), int(bh))
        # Night growth can join textured canopy lobes. A high bounding box alone
        # must not promote an isolated inland crown to a second pool.
        if used_mode == "static_night" and enforce_side_gate and night_seed_u8 is not None:
            # A crown touching the bottom edge can pass the border-pool test
            # and reach past the old 44% cutoff. Keep lateral and upper pools.
            lower_inland = x + bw <= sw // 2 if water_side == "right" else x >= sw // 2
            if lower_inland and y >= sh * 0.52 and x > 4 and x + bw < sw - 5:
                region = labels == lbl
                if np.mean(ns_sm[region] > 0) < 0.45 or np.median(std21_sm[region]) > 4.5:
                    continue
            inland = x > sw * 0.56 if water_side == "left" else x + bw < sw * 0.44
            if inland and y + bh > sh * 0.46:
                region = labels == lbl
                if (
                    np.median(ss_sm[region]) < 196
                    and np.median(bg_sm[region]) < 0
                    and np.median(std21_sm[region]) > 6.5
                ):
                    continue
        is_verified_upper_moat = (
            (int(area) >= 400)
            and (int(y) <= int(sh * 0.45))
            and ((used_mode == "static_night") or (touches_edge and (int(y) <= 22 or int(y + bh) <= int(sh * 0.68))))
        )
        if enforce_side_gate and is_verified_upper_moat and used_mode != "static_night" and std7_v_s is not None:
            far_inland_col = (
                (water_side == "left" and int(x) >= int(sw * 0.62) and int(y + bh) > int(sh * 0.46))
                or (water_side == "right" and int(x + bw) <= int(sw * 0.38) and int(y + bh) > int(sh * 0.46))
            )
            if far_inland_col:
                cpx_u = labels == lbl
                bg_u = float(np.median(img_s_f[:, :, 0][cpx_u] - img_s_f[:, :, 1][cpx_u]))
                fm_u = float(np.mean(foam_land_s[cpx_u]))
                v_u = std7_v_s[cpx_u]
                if bg_u <= -25.0 and fm_u <= 0.02 and (float(np.median(v_u)) >= 6.0 or float(np.mean(v_u <= 3.5)) <= 0.12):
                    is_verified_upper_moat = False
        if enforce_side_gate and not is_verified_upper_moat:
            if water_side == "left" and x > int(sw * 0.56):
                continue
            if water_side == "right" and (x + bw) < int(sw * 0.44):
                continue
        if used_mode != "static_night" and std7_v_s is not None and std7_h_s is not None:
            comp_m = (labels == lbl).astype(np.uint8)
            comp_px = comp_m > 0
            v_vals = std7_v_s[comp_px]
            p50_std = float(np.median(v_vals))
            flat_frac = float(np.mean(v_vals <= 3.5))
            msh = float(np.median(std7_h_s[comp_px]))
            foam_comp_s = float(np.mean(foam_land_s[comp_px]))
            # 0) Unlimited-size forest canopy killer: a dense grove of dusk/sunset fruit trees
            #    can exceed 8200-16000px (`snap_02/04`), yet ALWAYS has massive hue variance
            #    (`msh >= 2.25`, `p50_std >= 4.2`, `flat <= 0.22`, zero waterfall foam), whereas
            #    real river pools stay hue-uniform (`msh 0.85..1.85`) or contain bright foam.
            if used_mode == "rel_chromaticity" and foam_comp_s <= 0.015 and msh >= 2.25 and p50_std >= 4.2 and flat_frac <= 0.22:
                continue
        if used_mode != "static_night" and std7_v_s is not None and std7_h_s is not None and int(area) < 12000:
            ring_d = cv2.dilate(comp_m, dusk_ring_k) - comp_m
            ring_d[:18, :] = 0
            ring_d[:, :2] = 0
            ring_d[:, -2:] = 0
            ring_d[-2:, :] = 0
            rd_px = int(np.count_nonzero(ring_d))
            fg_ring_frac = float(np.mean(foliage_or_grass_s[ring_d > 0])) if rd_px > 0 else 0.0
            med_bg_s = float(np.median(img_s_f[:, :, 0][comp_px] - img_s_f[:, :, 1][comp_px]))
            med_v_s = float(np.median(small_hsv[:, :, 2][comp_px]))
            rel_std_s = p50_std / max(med_v_s, 35.0)
            foam_frac_s = float(np.mean(foam_land_s[comp_px | (ring_d > 0)]))
            if cool_day and foam_frac_s < 0.015 and bw < sw * 0.50 and bh < sh * 0.76:
                # A compact patch surrounded by lawn, including at the top
                # crop, is not an upper pool merely because it touches the HUD.
                lawn = float(np.mean(grass_land_s[ring_d > 0])) if rd_px else 0.0
                if not touches_edge and area <= sw * sh * 0.06 and rd_px and lawn >= 0.40:
                    # Smooth lawn shadows lack a retaining wall and submerged blue cores.
                    ring = ring_d > 0
                    turf = np.mean((grass_land_s | foliage_or_grass_s)[ring])
                    if turf >= 0.58 and np.mean(cliff_foam_s[ring]) < 0.08:
                        pool = small_hsv[y:y+bh, x:x+bw]
                        body = cv2.inRange(pool, (92, 60, 15), (123, 255, 105))
                        body[~comp_px[y:y+bh, x:x+bw]] = 0
                        if cv2.countNonZero(body) < 9:
                            continue
                if lawn >= 0.45 and (
                    p50_std >= 4.5 or flat_frac < 0.30 or area < 1200
                    or (lawn >= 0.72 and area < 2400 and fg_ring_frac >= 0.70)
                ):
                    continue
            # 1a) Daytime & dusk conical dark-teal pine/cypress tree clusters (any size < 12000,
            #     even when touching the top edge): textured green-dominant canopies (`B-G <= -20`,
            #     high absolute OR illuminant-invariant relative texture `rel_std >= 0.068`,
            #     `flat <= 0.06..0.09`, zero waterfall foam) never pass as river pools (`flat >= 0.12`).
            if med_bg_s <= -20.0 and foam_frac_s <= 0.025:
                if (
                    (fg_ring_frac >= 0.62 and p50_std >= 7.0 and flat_frac <= 0.06 and msh >= 1.30)
                    or (fg_ring_frac >= 0.65 and rel_std_s >= 0.068 and flat_frac <= 0.09 and msh >= 1.25)
                    or (med_bg_s <= -25.0 and p50_std >= 8.0 and flat_frac <= 0.035 and msh >= 1.40)
                    or (
                        (not touches_edge)
                        and int(area) < 2600
                        and p50_std >= 5.8
                        and flat_frac <= 0.07
                        and msh >= 1.25
                    )
                ):
                    continue
            # 1b) All daytime & dusk modes: reject leafy fruit-tree canopy sub-lobes / shrubs / UI specks
            #     surrounded by grass or dark-green tree foliage (`p50_std >= 7.2, flat <= 0.11, stdH >= 1.85`),
            #     without ever dropping calm/rippled split river pools (`p50_std 3.9..6.0, stdH 0.8..1.65`)
            #     or large edge-touching river pools.
            if int(area) < 2600 or ((not touches_edge) and int(area) < 4200):
                if (
                    (fg_ring_frac >= 0.62 and p50_std >= 7.2 and flat_frac <= 0.11 and msh >= 1.85)
                    or ((not touches_edge) and int(area) < 900 and p50_std >= 10.0 and msh >= 2.5)
                    or ((not touches_edge) and int(area) < 600 and fg_ring_frac >= 0.60 and msh >= 2.0)
                ):
                    continue
            # 2) Dusk/Sunset `rel_chromaticity` mode: reject full rounded inland fruit-tree canopies
            #    and rough interior tree cores surrounded by dusk grass/shadow with no cliff/foam wall.
            if used_mode == "rel_chromaticity" and int(area) < 8200:
                if (
                    int(area) < 2600
                    and foam_frac_s <= 0.02
                    and p50_std >= 5.6
                    and flat_frac <= 0.09
                ):
                    continue
                g_ring_frac = float(np.mean(any_grass_s[ring_d > 0])) if rd_px > 0 else 0.0
                if g_ring_frac >= 0.52:
                    c_ring_frac = float(np.mean(cliff_foam_s[ring_d > 0])) if rd_px > 0 else 0.0
                    msat = float(np.median(small_hsv[:, :, 1][comp_px]))
                    if (p50_std >= 4.7 and (flat_frac <= 0.30 or msh >= 1.45)) or (
                        c_ring_frac <= 0.14 and msat >= 186.0 and p50_std >= 3.4
                    ):
                        continue
        if (used_mode != "static_night") and (not touches_edge) and int(area) < 2000 and int(y) >= 38:
            comp_m = (labels == lbl).astype(np.uint8)
            ring_m = cv2.dilate(comp_m, ring_k) - comp_m
            r_px = int(np.count_nonzero(ring_m))
            if r_px > 0:
                ext_grass = float(np.mean(grass_land_s[ring_m > 0]))
                ext_dark = float(np.mean(dark_wall_s[ring_m > 0]))
                if ext_grass >= 0.62 and ext_dark <= 0.08:
                    continue
        clean_small[labels == lbl] = 255

    grass_br = _amber_grass_ratio(img_s_f)
    if grass_br is not None:
        _recover_amber_water(clean_small, small_hsv, img_s_f, grass_br)

    # Fill interior holes (fish shadows, gold rims, cast reticles, bobbers),
    # but NEVER fill bright green-grass islands or hollow square floor-rug centers!
    inv = cv2.bitwise_not(clean_small)
    nh, lh, sth, _ = cv2.connectedComponentsWithStats(inv)
    max_hole_area = 650 if used_mode != "static_night" else 2200
    grass_hole_s = (
        grass_land_s
        & (small_hsv[:, :, 1] >= 175)
        & ((img_s_f[:, :, 0] - img_s_f[:, :, 2]) <= -48.0)
        if used_mode == "rel_chromaticity"
        else grass_land_s
    )
    for lbl in range(1, nh):
        x, y, bw, bh, area = sth[lbl]
        if area <= max_hole_area and x > 0 and y > 0 and x + bw < sw and y + bh < sh:
            if used_mode != "static_night":
                hole_grass = float(np.mean(grass_hole_s[lh == lbl]))
                if hole_grass >= 0.30:
                    continue
            clean_small[lh == lbl] = 255

    # Whole-mask inland rug guard: if ZERO components touch any play-area border, total water
    # is small (<16%), and the isolated patch sits surrounded by sunlit green grass without dark
    # bank/cliff shadows, reject the fake rug/bush mask completely so patrol triggers lost-water recovery.
    if used_mode != "static_night" and int(np.count_nonzero(clean_small)) > 0:
        n2, l2, st2, _ = cv2.connectedComponentsWithStats(clean_small)
        any_edge = False
        tot_a = 0
        w_grass = 0.0
        w_dark = 0.0
        for lbl2 in range(1, n2):
            x2, y2, bw2, bh2, a2 = [int(v) for v in st2[lbl2]]
            if a2 < 80:
                continue
            tot_a += a2
            if _comp_touches_edge(x2, y2, bw2, bh2):
                any_edge = True
                break
            cm2 = (l2 == lbl2).astype(np.uint8)
            rm2 = cv2.dilate(cm2, ring_k) - cm2
            rp2 = int(np.count_nonzero(rm2))
            if rp2 > 0:
                w_grass += a2 * float(np.mean(grass_land_s[rm2 > 0]))
                w_dark += a2 * float(np.mean(dark_wall_s[rm2 > 0]))
        if (not any_edge) and 0 < tot_a < int(sw * sh * 0.16):
            if (w_grass / float(tot_a)) >= 0.42 and (w_dark / float(tot_a)) <= 0.12:
                clean_small.fill(0)

    # Apply after hole filling so a crown over a pool cannot be filled back in.
    if cool_day:
        _trim_foreground_dither(clean_small, bgr)
    # Only river patrol supplies this context. Search/escape probes and casts
    # may read it, but only the normal observation path below can cast votes.
    if not on_snow and session is not None and not aiming:
        # The legacy grass ratio includes warm olive water. Test the sheet
        # independently, including the very first camera sweep before select().
        snow_pool, ground_ratio = _snow_ground_pool(
            small_hsv, img_s_f, established=False, zoom=False, warm=True, light=light,
        )
        warm_ground_ratio = ground_ratio
        if snow_pool is not None:
            snow_name = light.name or "dusk_snow_ground"
        elif day_grass_ratio < .035:
            snow_pool, ground_ratio = _snow_ground_pool(
                small_hsv, img_s_f, established=False, zoom=False,
            )
    if light.occluded and (day_grass_ratio >= .035 or night_grass_ratio >= .075):
        # Positive grass overrides a hidden-bank probe, including on thaw.
        snow_pool = None
    if light.cool_bank is not None and not aiming and (current.warm_snow or session is not None):
        # A lawn is a positive veto for a new cool-snow route. Preserve the
        # original daytime snow detector whenever it sees its emerald pool.
        lawn = day_grass_ratio >= .035 or night_grass_ratio >= .075
        if not current.warm_snow and lawn and snow_name in DIM_SNOW_NAMES:
            snow_pool, ground_ratio = None, 0.
            warm_ground_ratio = 0.
        if (not current.warm_snow and snow_name in DIM_SNOW_NAMES and not lawn
                and (not light.blue_sheet or current.name == "day_snow_ground")
                and light.bank_v >= 163 and light.hue >= 68):
            day_pool, day_ground = _snow_ground_pool(
                small_hsv, img_s_f, established=on_snow, zoom=False,
            )
            if day_pool is not None and cv2.countNonZero(day_pool) >= .10*day_pool.size:
                snow_name, snow_pool, ground_ratio = "day_snow_ground", day_pool, day_ground
        if (not lawn and (snow_pool is None or (snow_name in DIM_SNOW_NAMES
                and cv2.countNonZero(snow_pool) < (.14 if light.blue_sheet else .08)*snow_pool.size))):
            recovered = _snow_shadow_pool(light, small_hsv, clean_small, established=current.warm_snow)
            if recovered is not None and (snow_pool is None or cv2.countNonZero(recovered) > cv2.countNonZero(snow_pool)):
                snow_pool = recovered
                light.recovered = cv2.countNonZero(recovered)
                warm_ground_ratio = ground_ratio = float(light.cool_bank.mean())
                snow_name = light.name or (current.name if current.dim_snow else "twilight_snow_ground")
    features = None
    if environment is not None:
        from tidekit.vision.env_optical_features import extract_optical_features, optical_log
        features = extract_optical_features(bgr)
        _observe_river_light(
            environment, small_hsv, img_s_f, clean_small,
            day=day_grass_ratio, night=night_grass_ratio, night_seed=night_seed_px / (h * w),
            amber=grass_br is not None or deep_sunset_pre or (need_rel_fallback and not tw_mode_active
                and used_mode == "rel_chromaticity" and night_grass_ratio < 0.05 and day_grass_ratio < 0.08),
            twilight=tw_mode_active, cool_day=cool_day,
        )
        environment.legacy = environment.observed
        environment.proposed = _river_light_bucket(features, environment.legacy) if features else None
        if (environment.env_mode == "active" and not aiming and current.name in ("unconfirmed", "night")
                and environment.legacy == "night" and environment.proposed == "night"
                and snow_pool is None and night_seed_px >= .035 * h * w):
            entry = _night_snow_entry(small_hsv, img_s_f, night_seed_u8, features,
                                      day_grass_ratio, night_grass_ratio)
            if entry is not None:
                snow_pool, ground_ratio, light, overlap_px = entry
                warm_ground_ratio = ground_ratio
                snow_name = "night_snow_ground"
                environment.evidence += f", blueSnowEntry=1, seedOverlap={overlap_px}"
        if snow_pool is not None:
            environment.proposed = snow_name
        elif (on_snow and current.dim_snow and day_grass_ratio < .035 and night_grass_ratio < .075
              and (light.occluded or (features and 73 <= features["waterH"] <= 117
                   and -20 <= features["bg"] <= 55 and features["warm"] < .04))):
            # During a yaw there may be no bank at all. Missing white pixels
            # are not evidence of a lawn. Only confirmed water changes phase.
            environment.proposed = current.name
        elif current.warm_snow and on_snow and warm_ground_ratio >= .018:
            # A partially occluded pool can provide a lighting vote, never a
            # navigation mask. A bank without calm water cannot change phase.
            environment.proposed = light.name or current.name
        elif (current.warm_snow and on_snow and day_grass_ratio < .035 and night_grass_ratio < .075
              and (light.cool_bank is not None or (features and features["snow"] >= .05))):
            # The shared classifier may alternate between day_snow and
            # twilight during occlusion. Wait for positive surface evidence.
            environment.proposed = current.name
        elif on_snow and ground_ratio >= .035 and features and features["p78"] >= 155:
            # Facing inland: a snow sheet without a visible pool cannot seed
            # water or a new profile. Keep the established bank during recovery.
            environment.proposed = current.name
        if environment.env_mode != "shadow":
            environment.observed = environment.proposed
        environment.evidence += (f", legacy={environment.legacy}, proposed={environment.proposed}, "
                                 f"env_mode={environment.env_mode}")
        if features:
            environment.evidence += ", " + optical_log(features)
        if warm_ground_ratio or on_snow or cv2.countNonZero(clean_small) < .08 * clean_small.size:
            tint_ratio = float(np.mean(_sunset_snow_tint(small_hsv[sh*2//5:], current.warm_snow)))
            if on_snow or warm_ground_ratio or tint_ratio >= .02:
                environment.evidence += f", warm_tint={tint_ratio:.3f}, warm_bank={warm_ground_ratio:.3f}"
        if ground_ratio or on_snow or light.cool_bank is not None:
            fraction = cv2.countNonZero(snow_pool) / snow_pool.size if snow_pool is not None else 0.
            environment.evidence += (f", snow_ground={ground_ratio:.3f}, green_pool={fraction:.3f}"
                                     f", raw_water={cv2.countNonZero(clean_small) / clean_small.size:.3f}")
            if warm_ground_ratio or current.warm_snow or light.cool_bank is not None:
                environment.evidence += light.describe()
            if snow_name != "day_snow_ground" and snow_pool is not None:
                pool_pixels = snow_hsv if on_snow else small_hsv
                pixels = pool_pixels[snow_pool > 0]
                environment.evidence += (f", poolH={np.median(pixels[:, 0]):.0f}"
                                         f", poolV={np.median(pixels[:, 2]):.0f}")
    # Initial acquisition runs before select(). Established profiles retain
    # their normal handover votes. Never learn waterfall colours from this view.
    snow_view = snow_pool is not None and (session is None or session.env_mode == "active")
    committing_snow = (environment is not None and environment.pending == snow_name
                       and environment.streak >= 3 and environment.observed == snow_name)
    if snow_view and (current is UNCONFIRMED or on_snow or committing_snow):
        if environment is not None:
            environment.patchy_night = False
        return cv2.resize(snow_pool, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    if on_snow and current.dim_snow and light.occluded and day_grass_ratio < .035 and night_grass_ratio < .075:
        return np.zeros((orig_h, orig_w), np.uint8)
    if on_snow and (ground_ratio >= .035 or (current.warm_snow and (warm_ground_ratio >= .018
                      or (light.cool_bank is not None and day_grass_ratio < .035 and night_grass_ratio < .075)))):
        # No verified pool in a snow view. A few unrelated legacy shadow
        # pixels must not steer recovery or contaminate the colour tracker.
        return np.zeros((orig_h, orig_w), np.uint8)
    if not snow_view and tracker is not None and int(np.count_nonzero(clean_small)) >= int(sw * sh * 0.08):
        w_obs = cv2.resize(clean_small, (w, h), interpolation=cv2.INTER_NEAREST)
        tracker.observe_water(bb, gg, rr, w_obs, mode=used_mode, step=4 if half_scale else 8)
    # Neither lighting votes nor the shared colour EMA may learn from repaired pixels.
    if tracker is not None and tracker.environment is not None:
        profile = tracker.environment.active
    recovery = profile.night_recovery
    if recovery is not None:
        raw_ratio = cv2.countNonZero(clean_small) / clean_small.size
        patchy = recovery.applies(
            day_grass_ratio, night_grass_ratio, night_seed_px / (h * w), raw_ratio,
        )
        if environment is not None:
            environment.patchy_night = patchy
        if patchy and raw_ratio < recovery.fill_below:
            _recover_night_pools(clean_small, small_bgr, f_small, bgr, water_side)
    elif environment is not None:
        environment.patchy_night = False
    if (
        profile.twilight_fill_below and profile.name == "twilight"
        and (environment is None or environment.observed in (None, "twilight") or environment.awaiting_night())
        and cv2.countNonZero(clean_small) < clean_small.size * profile.twilight_fill_below
    ):
        _recover_twilight_pools(clean_small, small_hsv, img_s_f, f_small, water_side, bgr)
    result = cv2.resize(clean_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    if profile.water_fill and profile.name in ("day_overcast", "day_rain", "dusk", "twilight"):
        if environment is None:
            from tidekit.vision.env_optical_features import extract_optical_features
            features = extract_optical_features(bgr)
        return _fill_river_water(bgr, result, profile.water_fill, features)
    return result


def is_river_water(bgr: np.ndarray, *, water_mask: np.ndarray | None = None) -> bool:
    """Return True when the frame shows emerald/teal freshwater river/pond (not coastal ocean or Bazaar canal).

    Used by fixed-spot `FishingAction` to auto-select `detect_river_fish` at freshwater spots
    without interfering with coastal deep-blue ocean (`B - G >= 14`) or Bazaar canal (`H ~ 100, R <= 22`).
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return False
    h, w = bgr.shape[:2]
    mask = segment_river_water(bgr) if water_mask is None else water_mask
    if int(np.count_nonzero(mask)) < int(h * w * 0.14):
        return False
    sub = mask[::4, ::4] > 0
    if int(np.count_nonzero(sub)) < 200:
        return False
    b_sub = bgr[::4, ::4, 0][sub].astype(np.float32)
    g_sub = bgr[::4, ::4, 1][sub].astype(np.float32)
    r_sub = bgr[::4, ::4, 2][sub].astype(np.float32)
    # Freshwater river/pond has emerald green dominance (G >= B - 4 and R >= 28),
    # disjoint from coastal ocean (B - G >= 14) and Galactic Bazaar royal-blue canal (R <= 22, B >> G).
    return float(np.median(g_sub - b_sub)) >= -4.0 and float(np.median(r_sub)) >= 26.0


def detect_river_water_side(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    tracker: RiverAdaptiveTracker | None = None,
) -> str | None:
    """Detect which side of the viewport (`"left"` or `"right"`) holds the river moat."""
    mask = segment_river_water(bgr, water_side=None, tracker=tracker) if water_mask is None else water_mask
    h, w = mask.shape[:2]
    band = mask[int(h * 0.14) : int(h * 0.86), :]
    mid = w // 2
    left_r = float(np.mean(band[:, :mid] > 0))
    right_r = float(np.mean(band[:, mid:] > 0))
    if max(left_r, right_r) < 0.10:
        return None
    if left_r >= right_r * 1.18:
        return "left"
    if right_r >= left_r * 1.18:
        return "right"
    # If facing nearly head-on into a pool at startup (both halves have water), check lower half near feet
    low = mask[int(h * 0.45) : int(h * 0.88), :]
    low_l = float(np.mean(low[:, :mid] > 0))
    low_r = float(np.mean(low[:, mid:] > 0))
    if max(low_l, low_r) >= 0.06 and abs(low_l - low_r) >= 0.03:
        return "left" if low_l > low_r else "right"
    return "left"


def segment_river_water_and_island(
    bgr: np.ndarray,
    *,
    water_side: str = "left",
    tracker: RiverAdaptiveTracker | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment `(water_mask, inner_island_mask)` at 1280x720 with all 8 1-tile divider bridges opened away."""
    h, w = bgr.shape[:2]
    water_full = segment_river_water(
        bgr, water_side=water_side, tracker=tracker,
        environment=tracker.environment if tracker is not None else None,
    )
    if water_side not in ("left", "right"):
        return water_full, np.zeros_like(water_full)

    # Run the isotropic bridge-root opening at 160x90 (`49x49` ellipse == `97x97` at 320x180, ~20x faster!)
    sw, sh = 160, 90
    clean_small = (cv2.resize(water_full, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
    raw_land_s = (clean_small == 0).astype(np.uint8) * 255

    # Pad ONLY the inland border & bottom border where land actually touches the viewport edge,
    # keeping top & water-side borders as moat (0). Then apply an isotropic 49x49 elliptical
    # opening at 160x90: every 1-tile divider bridge AND every 2-tile raised cliff block at a
    # bridge root vanishes 100% at ANY viewing angle (0..360 deg), while the central grass island
    # (>= 70 px wide at 160x90 everywhere) survives cleanly.
    pad = 33
    padded_land = np.zeros((sh + 2 * pad, sw + 2 * pad), dtype=np.uint8)
    padded_land[pad : pad + sh, pad : pad + sw] = raw_land_s
    padded_land[pad + sh :, :] = 255
    if water_side == "left":
        padded_land[:, pad + sw :] = 255
    else:
        padded_land[:, :pad] = 255

    for col in range(sw):
        if raw_land_s[sh - 1, col] == 0:
            padded_land[pad + sh :, pad + col] = 0

    if water_side == "left":
        for row in range(sh):
            if raw_land_s[row, sw - 1] == 0:
                padded_land[pad + row, pad + sw :] = 0
        for col in range(int(sw * 0.48), sw):
            if raw_land_s[0, col] > 0:
                padded_land[:pad, pad + col] = 255
        if raw_land_s[0, sw - 1] > 0:
            padded_land[:pad, pad + sw :] = 255
        if raw_land_s[sh - 1, sw - 1] > 0:
            padded_land[pad + sh :, pad + sw :] = 255
    else:
        for row in range(sh):
            if raw_land_s[row, 0] == 0:
                padded_land[pad + row, :pad] = 0
        for col in range(0, int(sw * 0.52)):
            if raw_land_s[0, col] > 0:
                padded_land[:pad, pad + col] = 255
        if raw_land_s[0, 0] > 0:
            padded_land[:pad, :pad] = 255
        if raw_land_s[sh - 1, 0] > 0:
            padded_land[pad + sh :, :pad] = 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
    opened_pad = cv2.morphologyEx(padded_land, cv2.MORPH_OPEN, k_open)
    island_s = opened_pad[pad : pad + sh, pad : pad + sw]

    # Select the connected island component containing / closest to player feet (80, 54)
    num_i, lbl_i, st_i, _ = cv2.connectedComponentsWithStats(island_s)
    px_s, py_s = 80.0, 54.0
    best_lbl = -1
    best_sc = -1e9
    for lbl in range(1, num_i):
        area = int(st_i[lbl, cv2.CC_STAT_AREA])
        if area < 125:
            continue
        comp = (lbl_i == lbl).astype(np.uint8)
        d = float(
            cv2.distanceTransform((comp == 0).astype(np.uint8) * 255, cv2.DIST_L2, 3)[
                int(py_s), int(px_s)
            ]
        )
        sc = area - d * 75.0
        if sc > best_sc:
            best_sc = sc
            best_lbl = lbl

    if best_lbl > 0:
        island_s = (lbl_i == best_lbl).astype(np.uint8) * 255
    else:
        island_s = np.zeros_like(island_s)

    island_full = cv2.resize(island_s, (w, h), interpolation=cv2.INTER_NEAREST)
    return water_full, island_full


def plan_river_ring_contour(
    island_full: np.ndarray,
    water_full: np.ndarray | None = None,
    *,
    water_side: str = "left",
    bank_offset_px: float = 52.0,
) -> RiverRingPlan | None:
    """Compute 2D pure-pursuit steering plan along the inner island perimeter contour."""
    if island_full is None or island_full.size == 0 or water_side not in ("left", "right"):
        return None

    h, w = island_full.shape[:2]
    sw, sh = 320, 180
    sx = w / float(sw)
    sy = h / float(sh)
    scale = 0.5 * (sx + sy)

    island_s = cv2.resize(island_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
    if int(np.count_nonzero(island_s)) < 500:
        return None

    # Replicate island boundary across screen edges so distanceTransform measures distance ONLY
    # to the real water/moat drop-off (`island_s == 0`) and never treats inland screen edges as water.
    pad = 24
    padded_isl = np.full((sh + 2 * pad, sw + 2 * pad), 255, dtype=np.uint8)
    padded_isl[pad : pad + sh, pad : pad + sw] = island_s
    padded_isl[:pad, pad : pad + sw] = np.where(island_s[0:1, :] > 0, 255, 0)
    padded_isl[pad + sh :, pad : pad + sw] = np.where(island_s[sh - 1 : sh, :] > 0, 255, 0)
    padded_isl[pad : pad + sh, :pad] = np.where(island_s[:, 0:1] > 0, 255, 0)
    padded_isl[pad : pad + sh, pad + sw :] = np.where(island_s[:, sw - 1 : sw] > 0, 255, 0)
    padded_isl[:pad, :pad] = 255 if island_s[0, 0] > 0 else 0
    padded_isl[:pad, pad + sw :] = 255 if island_s[0, sw - 1] > 0 else 0
    padded_isl[pad + sh :, :pad] = 255 if island_s[sh - 1, 0] > 0 else 0
    padded_isl[pad + sh :, pad + sw :] = 255 if island_s[sh - 1, sw - 1] > 0 else 0

    dist_pad = cv2.distanceTransform(padded_isl, cv2.DIST_L2, 5)
    dist_s = dist_pad[pad : pad + sh, pad : pad + sw]

    target_d = max(6.0, float(bank_offset_px) / scale)
    lane_region = (dist_s >= target_d).astype(np.uint8) * 255
    contours, _ = cv2.findContours(lane_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    px_s = RIVER_PLAYER_FEET[0] / sx
    py_s = RIVER_PLAYER_FEET[1] / sy
    best_chain: np.ndarray | None = None
    best_near_d = 1e9

    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 12:
            continue
        on_border = (pts[:, 0] <= 2) | (pts[:, 0] >= sw - 3) | (pts[:, 1] <= 2) | (pts[:, 1] >= sh - 3)
        if np.any(on_border):
            first_b = int(np.argmax(on_border))
            pts = np.roll(pts, -first_b, axis=0)
            on_border = np.roll(on_border, -first_b)
            valid_idx = np.where(~on_border)[0]
            if valid_idx.size < 8:
                continue
            splits = np.where(np.diff(valid_idx) > 1)[0] + 1
            runs = np.split(valid_idx, splits)
            chains = [pts[r] for r in runs if len(r) >= 8]
        else:
            chains = [pts]

        for ch in chains:
            dists = np.hypot(ch[:, 0] - px_s, ch[:, 1] - py_s)
            min_d = float(np.min(dists))
            if min_d < best_near_d:
                best_near_d = min_d
                best_chain = ch

    if best_chain is None:
        return None

    dists = np.hypot(best_chain[:, 0] - px_s, best_chain[:, 1] - py_s)
    near_idx = int(np.argmin(dists))
    n_pts = len(best_chain)

    # Multi-point normal vote across up to 5 samples around `near_idx` so a sharp corner vertex
    # or divider-bridge cusp never flips chain orientation 180 deg frame-to-frame.
    left_water_vote = 0.0
    valid_votes = 0
    for delta in (-8, -4, 0, 4, 8):
        p_idx = int(np.clip(near_idx + delta, 0, n_pts - 1))
        j0 = max(0, p_idx - 3)
        j1 = min(n_pts - 1, p_idx + 3)
        tan_k = best_chain[j1] - best_chain[j0]
        tn_k = float(math.hypot(tan_k[0], tan_k[1]))
        if tn_k < 1e-3:
            continue
        tx_k, ty_k = float(tan_k[0]) / tn_k, float(tan_k[1]) / tn_k
        cx_k, cy_k = float(best_chain[p_idx, 0]), float(best_chain[p_idx, 1])
        # Left normal of (tx, ty) in image coords (+x right, +y down) is (ty, -tx)
        lx = int(np.clip(round(cx_k + ty_k * 6.0), 0, sw - 1))
        ly = int(np.clip(round(cy_k - tx_k * 6.0), 0, sh - 1))
        rx = int(np.clip(round(cx_k - ty_k * 6.0), 0, sw - 1))
        ry = int(np.clip(round(cy_k + tx_k * 6.0), 0, sh - 1))
        left_water_vote += float(dist_s[ry, rx]) - float(dist_s[ly, lx])
        valid_votes += 1
    if valid_votes == 0:
        return None
    is_water_left = left_water_vote > 0.0
    if (water_side == "left") != is_water_left:
        best_chain = best_chain[::-1].copy()
        near_idx = (n_pts - 1) - near_idx

    def _march(arc_target_s: float) -> tuple[tuple[float, float], float, float]:
        acc = 0.0
        idx = near_idx
        while idx + 1 < n_pts and acc < arc_target_s:
            step = float(np.linalg.norm(best_chain[idx + 1] - best_chain[idx]))
            acc += step
            idx += 1
        pt_x = float(best_chain[idx, 0]) * sx
        pt_y = float(best_chain[idx, 1]) * sy
        dx = pt_x - RIVER_PLAYER_FEET[0]
        dy = pt_y - RIVER_PLAYER_FEET[1]
        bearing = math.degrees(math.atan2(dx, -dy))
        return (pt_x, pt_y), bearing, acc * scale

    target_xy, bearing_deg, arc_px = _march(38.0)
    preview_xy, preview_deg, _ = _march(78.0)
    nearest_xy = (float(best_chain[near_idx, 0]) * sx, float(best_chain[near_idx, 1]) * sy)
    dist_to_lane = float(best_near_d * scale)
    px_i_s = int(np.clip(px_s, 0, sw - 1))
    py_i_s = int(np.clip(py_s, 0, sh - 1))
    player_water_dist = float(dist_s[py_i_s, px_i_s] * scale)
    if water_full is not None and water_full.size > 0:
        wf_s = (cv2.resize(water_full, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        if np.any(wf_s):
            real_dist_s = cv2.distanceTransform((wf_s == 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
            # Use true physical distance to the actual river edge so isotropic (85x85) corner rounding
            # never inflates `player_water_dist_px` and triggers false inland-pull or tree-stall actions.
            player_water_dist = min(player_water_dist, float(real_dist_s[py_i_s, px_i_s] * scale))
    w_ratio = float(np.mean(water_full > 0)) if water_full is not None and water_full.size > 0 else 0.0
    corr_ratio = ahead_corridor_river_ratio(water_full)

    return RiverRingPlan(
        water_side=water_side,
        bearing_deg=bearing_deg,
        preview_bearing_deg=preview_deg,
        dist_to_lane_px=dist_to_lane,
        player_water_dist_px=player_water_dist,
        target_xy=target_xy,
        nearest_xy=nearest_xy,
        preview_xy=preview_xy,
        arc_ahead_px=arc_px,
        water_ratio=w_ratio,
        ahead_corridor_water_ratio=corr_ratio,
    )


def _detect_waterfall_wall_half(
    bgr: np.ndarray,
    water_mask: np.ndarray,
    *,
    hsv: np.ndarray | None = None,
    is_night_water: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast half-scale `(wall_h, ribbon_h)` uint8 masks of vertical waterfall cliff faces."""
    h, w = bgr.shape[:2]
    hw_d, hh_d = max(32, w // 2), max(32, h // 2)
    wm_h = (cv2.resize(water_mask, (hw_d, hh_d), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    if int(np.count_nonzero(wm_h)) < 200:
        empty = np.zeros((hh_d, hw_d), dtype=np.uint8)
        return empty, empty

    if hsv is not None and hsv.shape[:2] == (h, w):
        hsv_h = cv2.resize(hsv, (hw_d, hh_d), interpolation=cv2.INTER_NEAREST)
        bgr_h = None
    else:
        bgr_h = cv2.resize(bgr, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
        hsv_h = cv2.cvtColor(bgr_h, cv2.COLOR_BGR2HSV)

    hh_h = hsv_h[:, :, 0]
    ss_h = hsv_h[:, :, 1]
    vv_h = hsv_h[:, :, 2]
    if bgr_h is None and is_night_water is not False:
        bgr_h = cv2.resize(bgr, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
    if is_night_water is None:
        if bgr_h is None:
            bgr_h = cv2.resize(bgr, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
        sub_wm = wm_h > 0
        w_v = float(np.median(vv_h[sub_wm]))
        w_g = float(np.median(bgr_h[:, :, 1][sub_wm]))
        w_b = float(np.median(bgr_h[:, :, 0][sub_wm]))
        is_night_water = (w_v < 56.0) or ((w_b - w_g) >= -15.0)

    # Keep top `y=0..72` intact so waterfalls reaching the top viewport edge sever completely;
    # requiring `max(fbw, fbh) >= 48` at 1/2 scale (>=96px at 720p) excludes all top-bar HUD icons.
    # At night, glowing cyan waterfall foam reaches `S 118..205, H 90..114, B-R >= 42` right along `wm_h`.
    fm_bool = (vv_h >= (122 if is_night_water else 165)) & (ss_h <= 118) & (wm_h > 0)
    if is_night_water and bgr_h is not None:
        wm_dil_f = cv2.dilate(wm_h * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        br_h = bgr_h[:, :, 0].astype(np.int16) - bgr_h[:, :, 2].astype(np.int16)
        fm_night = (
            (vv_h >= 135)
            & (hh_h >= 90)
            & (hh_h <= 114)
            & (ss_h >= 50)
            & (ss_h <= 205)
            & (br_h >= 42)
            & wm_dil_f
        )
        fm_night[: int(round(hh_d * 68 / 720)), :] = False
        fm_night[
            int(round(hh_d * 320 / 720)) : int(round(hh_d * 470 / 720)),
            int(round(hw_d * 600 / 1280)) : int(round(hw_d * 680 / 1280)),
        ] = False
        fm_bool = fm_bool | fm_night
    fm_h = fm_bool.astype(np.uint8) * 255
    fm_c = cv2.morphologyEx(fm_h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    nf, lf, stf, _ = cv2.connectedComponentsWithStats(fm_c)
    ribbon_h = np.zeros_like(fm_h)
    for i in range(1, nf):
        _, _, fbw, fbh, fa = [int(v) for v in stf[i]]
        if fa >= 120 and max(fbw, fbh) >= 48:
            ribbon_h[lf == i] = 255
    if not np.any(ribbon_h):
        empty = np.zeros((hh_d, hw_d), dtype=np.uint8)
        return empty, empty

    rib_dil_h = cv2.dilate(ribbon_h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    dist_to_rib_h = None
    cut_h = ((wm_h > 0) & (~rib_dil_h)).astype(np.uint8)
    nc, lc, stc, _ = cv2.connectedComponentsWithStats(cut_h)
    wall_h = np.zeros((hh_d, hw_d), dtype=np.uint8)
    rib_touch_h = cv2.dilate(rib_dil_h.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    k3 = np.ones((3, 3), np.uint8)
    for i in range(1, nc):
        ca = int(stc[i, cv2.CC_STAT_AREA])
        if ca < 25 or ca > 13500:
            continue
        cm = lc == i
        touch_px = int(np.count_nonzero(cm & rib_touch_h))
        if touch_px < 25:
            continue
        if dist_to_rib_h is None:
            dist_to_rib_h = cv2.distanceTransform((~rib_dil_h).astype(np.uint8), cv2.DIST_L2, 5) * (w / float(hw_d))
        p90_dr = float(np.percentile(dist_to_rib_h[cm], 90))
        max_dr = float(dist_to_rib_h[cm].max())
        if p90_dr > 112.0 or max_dr > 155.0:
            continue
        bdr = cm & (cv2.erode(cm.astype(np.uint8) * 255, k3) == 0)
        bdr_px = max(1, int(np.count_nonzero(bdr)))
        if (float(np.count_nonzero(bdr & rib_touch_h)) / float(bdr_px)) >= 0.22:
            wall_h[cm] = 255
    return wall_h, ribbon_h


def detect_waterfall_wall_mask(
    bgr: np.ndarray,
    water_mask: np.ndarray,
    *,
    hsv: np.ndarray | None = None,
    is_night_water: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment vertical waterfall cliff faces severed from the open river pool by white foam ribbons."""
    if bgr is None or water_mask is None or bgr.size == 0 or water_mask.size == 0:
        empty = np.zeros((1, 1), dtype=bool)
        return empty, empty
    h, w = bgr.shape[:2]
    wall_h, ribbon_h = _detect_waterfall_wall_half(
        bgr, water_mask, hsv=hsv, is_night_water=is_night_water
    )
    if not np.any(wall_h):
        empty = np.zeros((h, w), dtype=bool)
        rib_full = (
            cv2.resize(ribbon_h, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if np.any(ribbon_h)
            else empty
        )
        return empty, rib_full
    wall_full = cv2.resize(wall_h, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    rib_full = cv2.resize(ribbon_h, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return wall_full, rib_full


def has_near_side_waterfall(
    bgr: np.ndarray,
    water_mask: np.ndarray,
    water_side: str | None,
    *,
    snow_ground: bool = False,
) -> bool:
    """Return True when walking on an elevated terrace right beside a near-side vertical waterfall wall."""
    if water_side not in ("left", "right") or bgr is None or water_mask is None or bgr.size == 0:
        return False
    if snow_ground:
        # Read from pool towards land. White snow beside *wet* blue tree
        # shade is common. A near waterfall also needs a sustained teal
        # face on the dry side of the foam, outside the open pool.
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        wet = cv2.resize(water_mask, (320, 180), interpolation=cv2.INTER_NEAREST) > 0
        if water_side == "right":
            small, wet = small[:, ::-1], wet[:, ::-1]
        hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        blue, green, red = cv2.split(small.astype(np.int16))
        spray = (hsv_s[:, :, 2] >= 165) & (hsv_s[:, :, 1] <= 65) & (green - red >= 4)
        face = (cv2.inRange(hsv_s, (72, 80, 40), (99, 255, 165)) > 0) & ~wet & (blue - red >= 12)
        face = cv2.erode(face.astype(np.uint8), np.ones((5, 3), np.uint8))
        over_pool = cv2.dilate(wet.astype(np.uint8), np.ones((3, 10), np.uint8), anchor=(9, 1))
        under_wall = cv2.dilate(face, np.ones((3, 12), np.uint8), anchor=(0, 1))
        ribbon = (spray & (over_pool > 0) & (under_wall > 0)).astype(np.uint8)
        ribbon[80:118, 149:171] = 0
        ribbon = cv2.morphologyEx(ribbon[20:140, 100:220], cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        stats = cv2.connectedComponentsWithStats(ribbon)[2][1:]
        return bool(np.any((stats[:, cv2.CC_STAT_HEIGHT] >= 24) & (stats[:, cv2.CC_STAT_AREA] >= 48)))
    wall_h, rib_h = _detect_waterfall_wall_half(bgr, water_mask)
    h, w = bgr.shape[:2]
    hh_d, hw_d = max(32, h // 2), max(32, w // 2)
    x0 = int(round(hw_d * 400 / 1280))
    x1 = int(round(hw_d * 880 / 1280))
    y0 = int(round(hh_d * 80 / 720))
    y1 = int(round(hh_d * 560 / 720))
    if np.any(wall_h) and np.any(rib_h):
        ys, xs = np.where(wall_h > 0)
        near_w = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        if int(np.count_nonzero(near_w)) >= 200:
            wall_x_med = float(np.median(xs[near_w]))
            rys, rxs = np.where(rib_h > 0)
            r_band = (rys >= y0) & (rys <= y1) & (np.abs(rxs - wall_x_med) <= int(round(hw_d * 140 / 1280)))
            if np.any(r_band):
                rib_x_med = float(np.median(rxs[r_band]))
                gap_px = 12.0 * (hw_d / 1280.0)
                if (wall_x_med < rib_x_med - gap_px) if water_side == "right" else (wall_x_med > rib_x_med + gap_px):
                    return True
    # Deep-sunset & nighttime fallback: when the thin vertical waterfall cliff darkens (`V ~ 55..65`)
    # or nighttime waterfall foam shifts glowing cyan-blue (`S 50..205, H 90..114, B-R >= 42`),
    # detect the long bright foam ribbon (>= 105px tall at 720p) directly flanking the river pool border
    # in the near-bank corridor (`x = 400..880`).
    wm_h = (cv2.resize(water_mask, (hw_d, hh_d), interpolation=cv2.INTER_NEAREST) > 0)
    if int(np.count_nonzero(wm_h)) < 400:
        return False
    bgr_h = cv2.resize(bgr, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
    hsv_h = cv2.cvtColor(bgr_h, cv2.COLOR_BGR2HSV)
    hh_h = hsv_h[:, :, 0]
    ss_h = hsv_h[:, :, 1]
    vv_h = hsv_h[:, :, 2]
    bb_h = bgr_h[:, :, 0].astype(np.int16)
    gg_h = bgr_h[:, :, 1].astype(np.int16)
    rr_h = bgr_h[:, :, 2].astype(np.int16)
    is_night_w = (float(np.median(vv_h[wm_h])) < 56.0) or (
        (float(np.median(bb_h[wm_h])) - float(np.median(gg_h[wm_h]))) >= -15.0
    )
    wm_dil = cv2.dilate(wm_h.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    fm_white = (vv_h >= 170) & (ss_h <= 48)
    fm_night_cyan = (
        is_night_w
        & (vv_h >= 135)
        & (hh_h >= 90)
        & (hh_h <= 114)
        & (ss_h >= 50)
        & (ss_h <= 205)
        & ((bb_h - rr_h) >= 42)
    )
    fm_near = (fm_white | fm_night_cyan).astype(np.uint8) * 255
    fm_near[: int(round(hh_d * 68 / 720)), :] = 0
    fm_near[
        int(round(hh_d * 320 / 720)) : int(round(hh_d * 470 / 720)),
        int(round(hw_d * 600 / 1280)) : int(round(hw_d * 680 / 1280)),
    ] = 0
    fm_near = cv2.morphologyEx(fm_near, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    nf, lf, stf, _ = cv2.connectedComponentsWithStats(fm_near)
    span_x = int(round(hw_d * 130 / 1280))
    for i in range(1, nf):
        fx, fy, fbw, fbh, fa = [int(v) for v in stf[i]]
        if fa < 160 or fbh < int(round(hh_d * 105 / 720)):
            continue
        cm = lf == i
        if int(np.count_nonzero(cm & wm_dil)) < 60:
            continue
        rys, rxs = np.where(cm)
        rx_med = int(round(float(np.median(rxs))))
        if not (x0 <= rx_med <= x1):
            continue
        ry_lo = max(0, int(rys.min()))
        ry_hi = min(hh_d, int(rys.max()) + 1)
        left_w = float(np.mean(wm_h[ry_lo:ry_hi, max(0, rx_med - span_x) : max(1, rx_med - 10)]))
        right_w = float(np.mean(wm_h[ry_lo:ry_hi, min(hw_d - 1, rx_med + 10) : min(hw_d, rx_med + span_x)]))
        if water_side == "left" and left_w >= 0.42 and right_w <= 0.22:
            return True
        if water_side == "right" and right_w >= 0.42 and left_w <= 0.22:
            return True
    return False


def _empty_cool_day_ai_box(
    box: tuple[int, int, int, int], calm: np.ndarray, green: np.ndarray, hue: np.ndarray,
) -> bool:
    """Veto a large box only when clear surrounding water gives a reliable baseline."""
    x, y, bw, bh = box
    h, w = calm.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 <= x0 or y1 <= y0 or np.count_nonzero(calm[y0:y1, x0:x1]) < 0.60 * bw * bh:
        return False
    left, top = max(0, x0 - 16), max(0, y0 - 16)
    roi = np.s_[top:min(h, y1+16), left:min(w, x1+16)]
    ring = calm[roi].copy()
    ring[y0-top:y1-top, x0-left:x1-left] = False
    if np.count_nonzero(ring) < 0.50 * bw * bh:
        return False
    bg = float(np.median(green[roi][ring]))
    if bg < 80 or not 55 <= np.median(hue[roi][ring]) <= 89:
        return False
    # Inspect the full box: a dark body itself may be absent from the water mask.
    g = green[y0:y1, x0:x1]
    blue = hue[y0:y1, x0:x1] >= 85
    dark = (g <= bg * 0.70) | (blue & (g <= bg - max(15.0, bg * 0.16)))
    core = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(core)
    return not np.any(stats[1:, cv2.CC_STAT_AREA] >= min(80, 0.015 * bw * bh))


def snow_pool_bodies(
    frame: np.ndarray, xy: tuple[float, float], radius: int = 120, *, warm: bool = False, dim: bool = False,
) -> list[FishShadow]:
    """Compact blue silhouettes on olive water, in the current camera only."""
    x, y = map(round, xy)
    pad = radius + 48
    x0, y0 = max(0, x-pad), max(0, y-pad)
    patch = frame[y0:y+pad+1, x0:x+pad+1]
    if not patch.size:
        return []
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    blue = (cv2.inRange(hsv, (74, 36, 10), (130, 255, 112)) if warm
            else cv2.inRange(hsv, (88, 55, 10), (124, 255, 112)))
    if dim:
        # In blue light a fixed blue mask joins the fish to the whole pool.
        # Measure green attenuation and a simultaneous B/G increase against
        # nearby water, excluding pale land and ripple highlights.
        reference = cv2.inRange(hsv, (16, 26, 18), (119, 255, 144))
        reference[river_snow_land(hsv, warm=True, dim=True) > 0] = 0
        valid = (reference > 0).astype(np.float32)
        b, g, _ = cv2.split(patch.astype(np.float32))
        weight, bg_b, bg_g = cv2.split(cv2.blur(cv2.merge((valid, b*valid, g*valid)), (51, 51)))
        avg_g = bg_g / np.maximum(weight, .01)
        core = ((weight >= .32) & (g <= avg_g - np.maximum(3., .105*avg_g))
                & (b*bg_g > 1.085*g*bg_b))
        blue = cv2.inRange(hsv, (55, 32, 8), (130, 255, 112))
        blue[~core] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(blue)
    bodies = []
    for i in range(1, count):
        bx, by, bw, bh, area = map(int, stats[i])
        if not (85 <= area <= 4100 and min(bw, bh) >= 7 and 15 <= max(bw, bh) <= 112
                and area >= .20*bw*bh and max(bw, bh) <= 5*min(bw, bh)):
            continue
        cx, cy = float(centres[i, 0]+x0), float(centres[i, 1]+y0)
        if math.hypot(cx-x, cy-y) > radius:
            continue
        roi = np.s_[max(0, by-14):by+bh+14, max(0, bx-14):bx+bw+14]
        # Require local water on the outside and a green-channel drop on
        # the same component. White ripple edges cannot provide this core.
        water = (cv2.inRange(hsv[roi], (26, 46, 38), (89, 255, 179)) if warm
                 else cv2.inRange(hsv[roi], (45, 55, 44), (89, 255, 193))) > 0
        if dim:
            water = reference[roi] > 0
        water[labels[roi] == i] = False
        if warm and not dim:
            water &= river_snow_land(hsv[roi], warm=True) == 0
        if np.mean(water) < .38:
            continue
        if warm:
            # The fish can lose absolute blue saturation at sunset. A darker
            # but same-colour patch of olive water is only a cast shadow.
            hue = hsv[roi][:, :, 0]
            pool_h = float(np.median(hue[water]))
            shift = (3 if pool_h >= 70 else 6) if dim else 7
            if np.median(hue[labels[roi] == i]) < pool_h + shift:
                continue
        green = patch[roi][:, :, 1]
        contrast = float(np.median(green[water]) - np.median(green[labels[roi] == i]))
        min_drop = max(4., min(18., .115*float(np.median(green[water])))) if dim else 18.
        if contrast < min_drop:
            continue
        bodies.append(FishShadow(
            cx=cx, cy=cy, area_px=area, peak_contrast=contrast,
            box=(bx+x0, by+y0, bw, bh), dist_to_player=math.dist((cx, cy), RIVER_PLAYER_FEET),
            source="river_cv",
        ))
    return sorted(bodies, key=lambda f: math.hypot(f.cx-x, f.cy-y))


def _cool_day_cv_body(
    fish: FishShadow, hsv: np.ndarray, water: np.ndarray, x_off: int, y_off: int,
    *, snow_ground: bool = False, warm_snow: bool = False, dim_snow: bool = False,
) -> bool:
    """Reject fruit and dark gaps between leaves, even inside a filled mask hole."""
    x, y = int(fish.cx) - x_off, int(fish.cy) - y_off
    window = np.s_[max(0, y-64):y+65:2, max(0, x-64):x+65:2]
    wet = water[window]
    if not water[y, x] or cv2.countNonZero(wet) < wet.size * 0.68:
        return False
    hue, sat, val = cv2.split(hsv[window])
    fruit = (hue >= 126) & (hue <= 174) & (sat >= 45) & (val <= 185)
    if np.count_nonzero(fruit) >= 24:
        return False
    bx, by, bw, bh = fish.box
    body = hsv[by-y_off:by-y_off+bh, bx-x_off:bx-x_off+bw]
    if warm_snow:
        # Match the local olive background, even under a tree. Keep the
        # original wet coverage, fruit rejection and required core fraction.
        if not body.size:
            return False
        hue0 = float(np.median(hue[wet > 0]))
        val0 = float(np.median(val[wet > 0]))
        if dim_snow:
            # Keep the original wet-window and fruit veto. In blue water
            # the green channel darkens more than V, which is often blue.
            if 69 <= hue0 <= 113:
                # With blue reflection V can stay constant when G drops.
                # Compare the same pixels against the local wet background,
                # requiring a concurrent hue and B/G shift, never V alone.
                surround = cv2.cvtColor(hsv[window], cv2.COLOR_HSV2BGR)
                sample = (wet > 0) & (val >= 18) & (val < 136) & (sat >= 58)
                if np.count_nonzero(sample) < 100:
                    return False
                g0 = float(np.median(surround[:, :, 1][sample]))
                b0 = float(np.median(surround[:, :, 0][sample]))
                b1, g1, _ = cv2.split(cv2.cvtColor(body, cv2.COLOR_HSV2BGR).astype(np.float32))
                core = ((body[:, :, 0] >= hue0 + 3) & (body[:, :, 0] <= 130)
                        & (body[:, :, 1] >= 40) & (body[:, :, 2] >= 8)
                        & (g1 <= g0 - max(3., .095*g0)) & (b1*g0 >= 1.075*b0*g1))
                return np.count_nonzero(core) >= max(12, fish.area_px * .16)
            cool = hue0 >= 76
            drop = max(3., min(13., val0 * (.06 if cool else .11)))
            core = cv2.inRange(body, (max(55, int(hue0 + (3 if cool else 6))), 32, 8),
                               (130, 255, min(110, int(val0 - drop))))
            return cv2.countNonZero(core) >= max(12, fish.area_px * .16)
        blue = cv2.inRange(body, (max(74, int(hue0 + 7)), 36, 8),
                           (130, 255, min(110, int(val0 - 13))))
        return cv2.countNonZero(blue) >= max(12, fish.area_px * .16)
    blue = cv2.inRange(body, (88, 45, 8), (124, 255, 105))
    if cv2.countNonZero(blue) < max(12, fish.area_px * 0.16):
        return False
    lawn = (hue >= 34) & (hue <= 58) & (sat >= 95)
    if snow_ground:
        # An olive pool can itself reach H=48..58. The blue core, wet
        # coverage and fruit veto above are still mandatory.
        lawn &= (wet == 0) | (hue < 46)
    return np.mean(lawn) < 0.22


def _add_snow_silhouettes(results, pixels, hsv, water_mask, calm, gg, dg, log_bg,
                          player_xy, max_y, x_off, y_off, *, shadow):
    """Measure compact silhouettes on their own four rims, in detector ROI coordinates."""
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if shadow:
        if np.count_nonzero(pixels) < 90:
            return
        margin, gap, far_margin = 14, 4, 14
        near, far = 110, 420
    else:
        margin, gap, far_margin = 12, 3, 13
        near, far = 100, 460
    body = cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if not shadow and cv2.countNonZero(body) < 85:
        return
    linked = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(linked)
    h, w = calm.shape
    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])
        short, long = min(bw, bh), max(bw, bh)
        if shadow:
            if (not 98 <= area <= 2450 or short < 8 or not 16 <= long <= 86
                    or long > 3.1*short or area < .42*bw*bh):
                continue
        elif (not 85 <= area <= 3400 or short < 7 or not 15 <= long <= 104
              or long > 3.5*short or area < .32*bw*bh):
            continue
        if min(x, y) < margin or min(w-x-bw, h-y-bh) < far_margin:
            continue
        cx, cy = float(centers[i, 0]+x_off), float(centers[i, 1]+y_off)
        dist = math.hypot(cx-player_xy[0], cy-player_xy[1])
        if not 155 <= cy <= min(max_y, 525) or not near <= dist <= far:
            continue
        if any(math.hypot(cx-f.cx, cy-f.cy) <= 58 for f in results):
            continue
        box = np.s_[y:y+bh, x:x+bw]
        core = (labels[box] == i) & (body[box] != 0)
        if np.count_nonzero(core) < (max(85, .70*area) if shadow else max(75, .60*area)):
            continue
        green = float(np.median(gg[box][core]))
        tone = float(np.median(hue[box][core]))
        rims = (np.s_[y-margin:y-gap, x:x+bw], np.s_[y+bh+gap:y+bh+margin, x:x+bw],
                np.s_[y:y+bh, x-margin:x-gap], np.s_[y:y+bh, x+bw+gap:x+bw+margin])
        if shadow:
            # A dark seam has one dark side. Require smooth teal on all four.
            patch = np.s_[y-14:y+bh+14, x-14:x+bw+14]
            if np.mean(calm[patch]) < .90 or np.mean(hue[patch] >= 125) > .01:
                continue
            ratio = float(np.median(log_bg[box][core]))
        for rim in rims:
            if shadow:
                water = (calm[rim] & (hue[rim] >= 81) & (hue[rim] <= 98) & (sat[rim] >= 155)
                         & (val[rim] >= 25) & (val[rim] <= 80))
                if (water.mean() < .70 or np.std(val[rim][water]) > 6.5
                        or np.median(gg[rim][water]) < green + 2.5
                        or np.median(hue[rim][water]) > tone - 2.
                        or np.median(log_bg[rim][water]) > ratio - .065):
                    break
            elif (np.mean(calm[rim]) < .62 or np.median(gg[rim][calm[rim]]) < green+3
                  or np.median(hue[rim][calm[rim]]) > tone-2):
                break
        else:
            peak = float(np.percentile(dg[box][core], 90))
            if shadow and not 3. <= peak < 24.:
                continue
            fish = FishShadow(cx=cx, cy=cy, box=(x+x_off, y+y_off, bw, bh), area_px=area,
                              peak_contrast=peak, dist_to_player=dist, source="river_cv")
            if shadow or _cool_day_cv_body(fish, hsv, water_mask, x_off, y_off, snow_ground=True,
                                           warm_snow=True, dim_snow=True):
                results.append(fish)


def _water_distances(wm_half, width):
    # Without a zero seed OpenCV returns FLT_MAX. There is no measured interior
    # in this case. Keep normal masks on the original float32 scaling path.
    if cv2.countNonZero(wm_half) == wm_half.size:
        return np.zeros(wm_half.shape, np.float32)
    return cv2.distanceTransform(wm_half, cv2.DIST_L2, 5) * (width / float(wm_half.shape[1]))


def detect_river_fish(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    water_side: str | None = None,
    tracker: RiverAdaptiveTracker | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_xy: tuple[float, float] | None = None,
    max_y: int = RIVER_FISH_MAX_Y,
    use_ai: bool = True,
    aiming: bool = False,
    watching_bite: bool = False,
    patrol_crop: bool = False,
) -> list[FishShadow]:
    """Detect ordinary river fish, compact minnow schools, and gold-rimmed high-quality river fish."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return []

    h, w = bgr.shape[:2]
    if water_mask is None:
        water_mask = segment_river_water(bgr, water_side=water_side, tracker=tracker, aiming=aiming)
    if int(np.count_nonzero(water_mask)) < 4000:
        return []

    hud = build_river_hud_mask(h, w)
    px_i, py_i = int(round(player_xy[0])), int(round(player_xy[1]))
    cv2.rectangle(
        hud,
        (max(0, px_i - 44), max(0, py_i - 105)),
        (min(w, px_i + 44), min(h, py_i + 55)),
        255,
        -1,
    )
    if exclude_xy is not None:
        cv2.ellipse(
            hud,
            (int(round(exclude_xy[0])), int(round(exclude_xy[1]))),
            (76, 52),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )

    results: list[FishShadow] = []

    # Precompute water lighting & local background so BOTH `ai_fish` (nighttime shadow rejection)
    # and OpenCV `river_gold` / `river_cv` branches share one fast vectorized pass.
    # Compute distanceTransform & foam dilation at 1/2 scale and smooth local background at 1/4 scale
    # (~5x faster CPU throughput with mathematically negligible <0.02 median error on sigma=18..20 blurs).
    hw_d, hh_d = max(32, w // 2), max(32, h // 2)
    wm_half = cv2.resize(water_mask, (hw_d, hh_d), interpolation=cv2.INTER_NEAREST)
    dist_water = cv2.resize(
        _water_distances(wm_half, w),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sub_wm = water_mask[::2, ::2] > 0
    water_v_med = float(np.median(hsv[::2, ::2, 2][sub_wm]))
    water_g_med = float(np.median(bgr[::2, ::2, 1][sub_wm]))
    water_b_med = float(np.median(bgr[::2, ::2, 0][sub_wm]))
    # Keep uncertain silhouettes as evidence of activity near a live float.
    env = tracker.environment if tracker is not None else None
    profile = env.active if env is not None else UNCONFIRMED
    if env is None and not watching_bite and is_cool_river_day(hsv[::4, ::4]):
        # Fixed-spot fishing retains the original per-frame test.
        profile = PROFILES["day_snow"]
    # Dark olive pools can satisfy the blue-night brightness test. In that
    # case use a LOCAL colour shift, not an absolute B > G requirement.
    amber_water = (
        water_v_med <= 110 and water_b_med < water_g_med
        and _amber_grass_ratio(bgr[::6, ::6]) is not None
    )
    snow_teal = False
    if profile.dim_snow:
        pool_hue = float(np.median(hsv[::2, ::2, 0][sub_wm]))
        # The shaded teal cluster straddles B-G=-15. It is not an amber
        # pool and must not toggle the detector on a one-level colour shift.
        snow_teal = 70 <= pool_hue <= 113 and water_v_med <= 112.
        if snow_teal:
            amber_water = False
        elif pool_hue < 55 and water_v_med < 56. and water_b_med < water_g_med - 15.:
            amber_water = True
    is_blue_night_water = (water_b_med - water_g_med) >= -15.0
    is_night_water = (water_v_med < 56.0) or is_blue_night_water or snow_teal
    dark_teal = snow_teal or (is_blue_night_water and not amber_water and water_v_med <= 100)

    wf_wall_mask, _ = detect_waterfall_wall_mask(
        bgr, water_mask, hsv=hsv, is_night_water=is_night_water
    )
    # On snow this broad white-strip heuristic erases fish beyond a dry
    # divider. The dedicated mask already separates pools at the foam.
    if not is_night_water and water_side in ("left", "right") and not profile.snow_ground:
        # A long, broad waterfall can exceed the component area limit of the
        # wall detector. Find its near edge independently of water segmentation.
        spray = cv2.inRange(hsv[::2, ::2], (0, 0, 180), (179, 96, 255))
        if water_side == "left":
            spray = spray[:, ::-1].copy()
        mid = spray.shape[1] // 2
        spray[:, :mid + 50] = 0
        spray = cv2.morphologyEx(spray, cv2.MORPH_OPEN, np.ones((9, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(spray)
        for label in range(1, count):
            x, y, bw, bh, area = stats[label]
            if bh < 60 or bh < bw or area < bh * 5:
                continue
            rows = labels[y:y+bh, x:x+bw] == label
            edge = x + np.argmax(rows, axis=1)
            for row in np.flatnonzero(rows.sum(axis=1) >= 5):
                yy, xx = 2 * (y + row), 2 * int(edge[row])
                if water_side == "right":
                    wf_wall_mask[yy:yy+2, xx:] = True
                else:
                    wf_wall_mask[yy:yy+2, :w-xx] = True
    wf_wall_dil = (
        cv2.dilate(
            wf_wall_mask.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        > 0
        if np.any(wf_wall_mask)
        else wf_wall_mask
    )
    water_mask_pool = np.where(wf_wall_mask, 0, water_mask) if np.any(wf_wall_mask) else water_mask

    # The CV branch dilates foam with a strictly larger kernel (11/15 vs 9).
    interior = (dist_water >= (7.0 if is_night_water else 18.0)) & (hud == 0) & (~wf_wall_dil)
    interior[: (72 if is_night_water else 84), :] = False
    interior[:, :24] = False
    interior[:, w - 24 :] = False
    if max_y < h:
        interior[max_y:, :] = False

    # Keep ONNX, HUD, waterfall and distance tests in screen coordinates. Restrict the
    # large float planes to all water plus the Gaussian support, on the same 4px grid.
    x_off = y_off = 0
    if (w, h) == (1280, 720):
        wx, wy, ww, wh = cv2.boundingRect(water_mask)
        x_off, y_off = max(0, wx - 88) // 4 * 4, max(0, wy - 88) // 4 * 4
        x_end, y_end = min(w, wx + ww + 91) // 4 * 4, min(h, wy + wh + 91) // 4 * 4
        roi = np.s_[y_off:y_end, x_off:x_end]
        water_mask, interior = water_mask[roi], interior[roi]
        hsv = hsv[roi]
        h, w = water_mask.shape
        hw_d, hh_d = w // 2, h // 2
    hh, ss, vv = cv2.split(hsv)
    bb, gg, rr = cv2.split(bgr[y_off : y_off + h, x_off : x_off + w])
    foam_mask = (vv >= (122 if is_night_water else 168)) & (ss <= 118)
    if is_night_water:
        # Cyan spray can sit just outside the segmented pool. Include it before
        # dilation so its dark inner edge cannot seed a shadow. Saturating B-R.
        cyan = cv2.inRange(hsv, (90, 119, 135), (114, 205, 255))
        cyan[cv2.subtract(bb, rr) < 42] = 0
        # Exclude isolated glints and reticle fragments from the foam extension.
        dense = cv2.morphologyEx(cyan, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        foam_mask |= (cyan != 0) & (cv2.dilate(dense, np.ones((9, 9), np.uint8)) != 0)
    calm = (water_mask > 0) & (~foam_mask) & (vv >= (18 if is_night_water else 24)) & (vv <= 180)
    has_calm_bg = int(np.count_nonzero(calm)) >= 2500
    bg_v = bg_g = bg_h = bg_lbg = dv = dg = dh = dg_rel = d_lbg = log_bg = None
    if has_calm_bg:
        calm_w = calm.astype(np.float32)
        # Fewer than 28 possible rim pixels cannot pass the gold branch.
        gold_min_v = 128 if is_night_water else 145
        gold_candidates = cv2.inRange(hsv, (18, 105, gold_min_v), (38, 255, 255))
        gold_candidates[~interior] = 0
        check_gold = cv2.countNonZero(gold_candidates) >= 28
        bb, gg = bb.astype(np.float32), gg.astype(np.float32)
        qw, qh = max(32, w // 4), max(32, h // 4)
        sig_q = (18.0 if is_night_water else 20.0) * (qw / float(w))
        calm_q = cv2.resize(calm_w, (qw, qh), interpolation=cv2.INTER_AREA)
        den_q = cv2.GaussianBlur(calm_q, (0, 0), sigmaX=sig_q, sigmaY=sig_q)
        den_safe_q = np.maximum(den_q, 1e-4)
        valid_q = den_q > 0.10
        sub_calm = calm[::2, ::2]
        med_g = float(np.median(gg[::2, ::2][sub_calm]))
        med_h = float(np.median(hh[::2, ::2][sub_calm]))

        def _smooth_bg(ch: np.ndarray, fallback_med: float) -> np.ndarray:
            ch_q = cv2.resize(ch * calm_w, (qw, qh), interpolation=cv2.INTER_AREA)
            bg_q = np.where(
                valid_q,
                cv2.GaussianBlur(ch_q, (0, 0), sigmaX=sig_q, sigmaY=sig_q) / den_safe_q,
                fallback_med,
            ).astype(np.float32)
            return cv2.resize(bg_q, (w, h), interpolation=cv2.INTER_LINEAR)

        if not is_night_water or check_gold:
            med_v = float(np.median(vv[::2, ::2][sub_calm]))
            bg_v = _smooth_bg(vv, med_v)
            dv = bg_v - vv
        bg_g = _smooth_bg(gg, med_g)
        bg_h = _smooth_bg(hh, med_h)
        dg = bg_g - gg
        dh = hh - bg_h
        log_bg = np.log(np.maximum(bb, 4.0) / np.maximum(gg, 4.0))
        med_lbg = float(np.median(log_bg[::2, ::2][sub_calm]))
        bg_lbg = _smooth_bg(log_bg, med_lbg)
        dg_rel = dg / np.maximum(bg_g, 18.0)
        d_lbg = log_bg - bg_lbg

    # 1. Primary ONNX YOLOv8n FishDetectorAI gated strictly to segmented river pools
    #    Under dark nighttime shadows, YOLOv8n can hallucinate large bank/tree/player shadows
    #    (area ~3700..11000 px) that lack the deep-indigo hue shift (`dh`) of real fish;
    #    verifying `p90_dh` / `ring_dh` eliminates shadow false positives while keeping real fish.
    if use_ai:
        fish_ai = get_fish_detector()
        if fish_ai is not None and fish_ai.ready:
            s_fish = tracker.branch_scale("ai_fish") if tracker is not None else 1.0
            s_gold = tracker.branch_scale("ai_gold") if tracker is not None else 1.0
            ai_hits = fish_ai.detect(
                bgr,
                conf_fish=max(0.18, min(0.42, profile.ai_confidence * s_fish)),
                conf_gold=max(0.22, min(0.52, 0.28 * s_gold)),
                min_y=72,
                max_y=max_y,
                hud_mask=hud,
                exclude_xy=exclude_xy,
                water_mask=water_mask_pool,
                max_water_dist_px=16.0,
                player_xy=player_xy,
            )
            for d in ai_hits:
                # The AI water-distance tolerance must not cross the foam line.
                if wf_wall_mask[min(hud.shape[0]-1, int(d.cy)), min(hud.shape[1]-1, int(d.cx))]:
                    continue
                if (
                    not watching_bite and not amber_water and not dark_teal and not d.is_gold
                    and profile.empty_box_min_px is not None and d.area_px >= profile.empty_box_min_px
                ):
                    bx, by, bw, bh = map(int, d.box)
                    if _empty_cool_day_ai_box((bx - x_off, by - y_off, bw, bh), calm, gg, hh):
                        continue
                if is_night_water and (not d.is_gold) and has_calm_bg and dh is not None and dg is not None:
                    bx, by, bw, bh = [int(v) for v in d.box]
                    bx -= x_off
                    by -= y_off
                    x0, y0 = max(0, bx), max(0, by)
                    x1, y1 = min(w, bx + bw), min(h, by + bh)
                    w_sub = (water_mask[y0:y1, x0:x1] > 0) & (~foam_mask[y0:y1, x0:x1])
                    if int(np.count_nonzero(w_sub)) >= 25:
                        p90_dh_ai = float(np.percentile(dh[y0:y1, x0:x1][w_sub], 90))
                        p90_dg_ai = float(np.percentile(dg[y0:y1, x0:x1][w_sub], 90))
                        # Measure 360-deg ring hue contrast around AI box
                        pad_a = 14
                        ry0, ry1 = max(0, y0 - pad_a), min(h, y1 + pad_a)
                        rx0, rx1 = max(0, x0 - pad_a), min(w, x1 + pad_a)
                        ring_a = (water_mask[ry0:ry1, rx0:rx1] > 0) & (~foam_mask[ry0:ry1, rx0:rx1])
                        ring_a[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = False
                        ring_dh_ai = (
                            float(
                                np.percentile(hh[y0:y1, x0:x1][w_sub], 85)
                                - np.percentile(hh[ry0:ry1, rx0:rx1][ring_a], 75)
                            )
                            if int(np.count_nonzero(ring_a)) >= 40
                            else p90_dh_ai
                        )
                        # Reject large dark bank/tree/player shadow hallucinations at night
                        min_drop = 10.0
                        if dark_teal and ring_dh_ai >= 4.0 and 0.4 <= bw / max(1, bh) <= 2.5:
                            min_drop = max(4.5, min(10.0, float(np.median(bg_g[y0:y1, x0:x1][w_sub])) * 0.14))
                        if d.area_px > 4200 and (ring_dh_ai < 3.0 or p90_dg_ai < min_drop):
                            continue
                        if dark_teal and d.area_px >= 2600 and ring_dh_ai < 4.0:
                            # A ripple and a shadow can supply separate hue and
                            # brightness peaks. Require both on the same body.
                            box = np.s_[y0:y1, x0:x1]
                            core = (dh[box] >= 3.0) & (dg_rel[box] >= 0.12) & (d_lbg[box] >= 0.10)
                            if np.count_nonzero(core & w_sub) < 0.07 * np.count_nonzero(w_sub):
                                continue
                        if d.confidence < 0.52 and p90_dh_ai < 2.6 and ring_dh_ai < 2.2:
                            continue
                results.append(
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

    # 2. Secondary OpenCV physical detector inside pool interior:
    #    - `river_gold`: warm glowing golden rim around a submerged fish silhouette;
    #    - `river_cv`: sharp dark-blue submerged silhouettes & tight minnow schools (e.g. 食蚊鱼/鳑鲏)
    #      while rejecting large smooth tree-canopy shadows cast onto the water.
    if has_calm_bg and dg is not None and dh is not None:

        foam_half = cv2.resize(foam_mask.astype(np.uint8) * 255, (hw_d, hh_d), interpolation=cv2.INTER_AREA) > 0
        foam_dil_cv = (
            cv2.resize(
                cv2.dilate(
                    foam_half.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11) if is_night_water else (15, 15)),
                ),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        interior_cv = interior & (~foam_dil_cv)

        # 2a. Gold-rimmed high-quality river fish branch (`river_gold`)
        #     Strictly inside `interior_cv`, within full 6m far-bank reach (125..490px), and must enclose
        #     a genuine dark fish body core while excluding crimson/red-orange uncastable X-reticles.
        if check_gold:
            assert bg_v is not None and dv is not None
            gy, gx = np.nonzero(gold_candidates)
            idx = (gy, gx)
            r, g, b = rr[idx], gg[idx], bb[idx]
            valid = (
                interior_cv[idx] & (vv[idx] >= bg_v[idx] + 20.0)
                & ((r - b) >= 58.0) & ((g - b) >= 42.0) & ((r - g) <= 38.0)
            )
            gold_candidates[idx] = valid.astype(np.uint8) * 255
        if check_gold and cv2.countNonZero(gold_candidates) >= 28:
            gold_rim = gold_candidates
            red_reticle_px_map = (
                ((hh <= 12.0) | (hh >= 168.0))
                & (ss >= 110.0)
                & (vv >= 110.0)
                & ((rr - gg) >= 45.0)
            )
            gold_blobs = cv2.morphologyEx(
                gold_rim, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            )
            ng, lg, stg, ceng = cv2.connectedComponentsWithStats(gold_blobs)
            for lbl in range(1, ng):
                bx, by, bw, bh, area = [int(v) for v in stg[lbl]]
                if area < 55 or area > 2200 or bw > 130 or bh > 120:
                    continue
                fcx, fcy = float(ceng[lbl, 0]) + x_off, float(ceng[lbl, 1]) + y_off
                dist = math.hypot(fcx - float(player_xy[0]), fcy - float(player_xy[1]))
                if dist < 125.0 or dist > 490.0:
                    continue
                # Verify a real dark fish silhouette sits inside/beside the golden rim and NOT a red-X reticle
                gy0, gy1 = max(0, by - 10), min(h, by + bh + 10)
                gx0, gx1 = max(0, bx - 10), min(w, bx + bw + 10)
                if int(np.count_nonzero(red_reticle_px_map[gy0:gy1, gx0:gx1])) >= 22:
                    continue
                if is_night_water and dg_rel is not None and d_lbg is not None:
                    core_mask = (dv[gy0:gy1, gx0:gx1] >= 14.0) | (
                        (dg_rel[gy0:gy1, gx0:gx1] >= 0.135) & (d_lbg[gy0:gy1, gx0:gx1] >= 0.08)
                    )
                else:
                    core_mask = dv[gy0:gy1, gx0:gx1] >= 18.0
                dark_core_px = int(np.count_nonzero(interior_cv[gy0:gy1, gx0:gx1] & core_mask))
                if dark_core_px < 35:
                    continue
                if any(f.is_gold and math.hypot(fcx - f.cx, fcy - f.cy) <= 58.0 for f in results):
                    continue
                # Replace any non-gold detection overlapping this gold fish
                results = [f for f in results if math.hypot(fcx - f.cx, fcy - f.cy) > 52.0 or f.is_gold]
                results.append(
                    FishShadow(
                        cx=round(fcx, 1),
                        cy=round(fcy, 1),
                        area_px=area,
                        peak_contrast=45.0,
                        box=(bx + x_off, by + y_off, bw, bh),
                        dist_to_player=dist,
                        is_gold=True,
                        source="river_gold",
                    )
                )

        # 2b. Submerged dark-blue silhouette & minnow-school branch (`river_cv`)
        #     Daytime emerald water uses `dv = bg_v - V` + 360-deg V-ring contrast;
        #     Nighttime blue-dominant water uses SHADOW-INVARIANT local relative green contrast
        #     `dg_rel = (bg_g - G) / bg_g` + illuminant-invariant chromaticity `d_lbg = log(B/G) - bg_lbg`
        #     + hue shift `dh`, detecting fish inside pitch-dark cliff/tree shadows, across shadow edges,
        #     and tight dark-shadow minnow schools while rejecting 100% of flat shadows via 360-deg ring checks.
        k_ring_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        k_ring_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        if is_night_water and dg_rel is not None and d_lbg is not None and log_bg is not None:
            sig_a = (dg_rel >= 0.135) & (dg >= 5.5) & (d_lbg >= 0.08) & (dh >= 1.6)
            sig_b = (d_lbg >= 0.16) & (dh >= 4.0) & (dg_rel >= 0.08)
            night_bg_gate = (
                ((bb - gg) >= 1.5)
                if is_blue_night_water
                else (((bb - gg) >= -8.0) & (d_lbg >= 0.14) & (dh >= 3.0))
            )
            if amber_water:
                night_bg_gate |= (d_lbg >= 0.18) & (dh >= 6) & (dg_rel >= 0.18)
            strong_core = (sig_a | sig_b) & night_bg_gate
            body = strong_core
            if dark_teal:
                # A 10% green drop can be only 3 levels in a night shadow.
                # Require a concurrent blue shift, not just a dark step edge.
                body = strong_core | (
                    (bg_g <= 54) & (vv <= 70) & (dg >= 2.5) & (dg_rel >= 0.095)
                    & (dh >= 2.4) & (d_lbg >= 0.095) & (bb >= gg + 1)
                )
            dark_fish_n = (interior_cv & body).astype(np.uint8) * 255
            school_mask_n = cv2.morphologyEx(
                dark_fish_n, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            )
            # Run 15x15 school-closing at 1/2 scale (7x7 ellipse) for ~4x faster CPU throughput
            sm_half_n = cv2.resize(school_mask_n, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
            sm_half_n = cv2.morphologyEx(
                (sm_half_n > 0).astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            school_mask_n = cv2.resize(sm_half_n, (w, h), interpolation=cv2.INTER_NEAREST)
            nf_n, lf_n, stf_n, cenf_n = cv2.connectedComponentsWithStats(school_mask_n)
            for lbl in range(1, nf_n):
                bx, by, bw, bh, area = [int(v) for v in stf_n[lbl]]
                if area < 55 or area > 4200 or bw > 185 or bh > 165:
                    continue
                aspect = max(bw, bh) / float(max(1, min(bw, bh)))
                if aspect > 4.5:
                    continue
                fcx, fcy = float(cenf_n[lbl, 0]) + x_off, float(cenf_n[lbl, 1]) + y_off
                dist = math.hypot(fcx - float(player_xy[0]), fcy - float(player_xy[1]))
                # In the aiming camera the player has shifted off centre;
                # the old feet radius can cover a fish in the middle of the pool.
                if dist > 505.0 or (dist < 88.0 and not (aiming and dark_teal)):
                    continue
                if any(math.hypot(fcx - r.cx, fcy - r.cy) <= 58.0 for r in results):
                    continue

                comp_roi = lf_n[by : by + bh, bx : bx + bw] == lbl
                raw_dark_px = int(np.count_nonzero(dark_fish_n[by : by + bh, bx : bx + bw][comp_roi]))
                if raw_dark_px < 40:
                    continue
                p90_dgr = float(np.percentile(dg_rel[by : by + bh, bx : bx + bw][comp_roi], 90))
                p90_lbg = float(np.percentile(d_lbg[by : by + bh, bx : bx + bw][comp_roi], 90))
                peak_dg = float(np.percentile(dg[by : by + bh, bx : bx + bw][comp_roi], 90))

                pad_r = 12
                ry0, ry1 = max(0, by - pad_r), min(h, by + bh + pad_r)
                rx0, rx1 = max(0, bx - pad_r), min(w, bx + bw + pad_r)
                comp_pad = (lf_n[ry0:ry1, rx0:rx1] == lbl).astype(np.uint8) * 255
                ring_mask = (
                    (cv2.dilate(comp_pad, k_ring_outer) > 0)
                    & (cv2.dilate(comp_pad, k_ring_inner) == 0)
                    & (water_mask[ry0:ry1, rx0:rx1] > 0)
                    & (~foam_mask[ry0:ry1, rx0:rx1])
                )
                if int(np.count_nonzero(ring_mask)) < 40:
                    continue
                gg_pad = gg[ry0:ry1, rx0:rx1]
                hh_pad = hh[ry0:ry1, rx0:rx1]
                lbg_pad = log_bg[ry0:ry1, rx0:rx1]
                ring_g25 = float(np.percentile(gg_pad[ring_mask], 25))
                comp_g25 = float(np.percentile(gg_pad[comp_pad > 0], 25))
                ring_dgr = (ring_g25 - comp_g25) / max(ring_g25, 18.0)
                ring_dh = float(np.percentile(hh_pad[comp_pad > 0], 75) - np.percentile(hh_pad[ring_mask], 75))
                ring_lbg = float(np.percentile(lbg_pad[comp_pad > 0], 75) - np.percentile(lbg_pad[ring_mask], 75))

                is_real_night_fish = (
                    (ring_dh >= 3.2 and (ring_dgr >= 0.10 or ring_lbg >= 0.10))
                    or (ring_dgr >= 0.14 and ring_lbg >= 0.07 and ring_dh >= 1.8 and p90_dgr >= 0.19)
                    or (ring_lbg >= 0.14 and ring_dh >= 2.8 and p90_lbg >= 0.22)
                )
                if dark_teal:
                    core_px = np.count_nonzero(strong_core[by:by+bh, bx:bx+bw] & comp_roi)
                    compact = (
                        aspect <= 3.0 and area >= 0.32 * bw * bh and raw_dark_px >= 0.48 * area
                        and ring_dh >= 2.5 and ring_lbg >= 0.09 and ring_dgr >= 0.08
                    )
                    if (core_px < 40 or dist < 88.0) and not compact:
                        continue
                    if raw_dark_px < 650 or raw_dark_px >= 2600:
                        # Weak blue corners and long shadow edges survive the
                        # school closing. Check their unclosed core and ring.
                        weak_core = core_px < 0.35 * raw_dark_px or raw_dark_px < 0.30 * bw * bh
                        if (weak_core or raw_dark_px < 100) and (ring_dh < 3.5 or ring_lbg < 0.12):
                            continue
                        if not compact and ring_dgr < 0.10 and ring_dh < 4.0:
                            continue
                    is_real_night_fish |= compact and ring_g25 <= 54 and p90_dgr >= 0.12
                if not is_real_night_fish:
                    continue
                if amber_water and (ring_lbg < 0.10 or ring_dgr < 0.12 or ring_dh < 4.0):
                    continue

                results.append(
                    FishShadow(
                        cx=round(fcx, 1),
                        cy=round(fcy, 1),
                        area_px=raw_dark_px,
                        peak_contrast=round(max(peak_dg, p90_dgr * 100.0), 1),
                        box=(bx + x_off, by + y_off, bw, bh),
                        dist_to_player=dist,
                        is_gold=False,
                        source="river_cv",
                    )
                )
        else:
            lin_fish = (dv >= 15.0) & ((dh >= 3.0) | (dv >= 26.0))
            # Inside daytime tree/bank shadows (V < 105), absolute dV compresses to ~10..15 while
            # relative green drop (`dg_rel`) + log(B/G) chromaticity shift (`d_lbg`) + hue (`dh`)
            # cleanly separate submerged fish silhouettes from flat shadow borders.
            if dg_rel is not None and d_lbg is not None and log_bg is not None:
                shad_fish = (
                    (vv < 105.0)
                    & (dg_rel >= 0.13)
                    & (d_lbg >= 0.12)
                    & (dh >= 3.2)
                    & ((bb - gg) >= -8.0)
                )
                if amber_water or profile.warm_snow:
                    shad_fish |= (vv < 90) & (dg_rel >= 0.18) & (d_lbg >= 0.18) & (dh >= 6)
            else:
                shad_fish = np.zeros((h, w), dtype=bool)
            dark_fish = (interior_cv & (lin_fish | shad_fish)).astype(np.uint8) * 255
            school_mask = cv2.morphologyEx(
                dark_fish, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            sm_half_d = cv2.resize(school_mask, (hw_d, hh_d), interpolation=cv2.INTER_AREA)
            sm_half_d = cv2.morphologyEx(
                (sm_half_d > 0).astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            school_mask = cv2.resize(sm_half_d, (w, h), interpolation=cv2.INTER_NEAREST)
            nf, lf, stf, cenf = cv2.connectedComponentsWithStats(school_mask)
            for lbl in range(1, nf):
                bx, by, bw, bh, area = [int(v) for v in stf[lbl]]
                if area < 70 or area > 5400 or bw > 145 or bh > 135:
                    continue
                aspect = max(bw, bh) / float(max(1, min(bw, bh)))
                if aspect > 4.0:
                    continue
                fcx, fcy = float(cenf[lbl, 0]) + x_off, float(cenf[lbl, 1]) + y_off
                dist = math.hypot(fcx - float(player_xy[0]), fcy - float(player_xy[1]))
                if dist < 130.0 or dist > 505.0:
                    continue
                if any(math.hypot(fcx - r.cx, fcy - r.cy) <= 58.0 for r in results):
                    continue

                comp_roi = lf[by : by + bh, bx : bx + bw] == lbl
                raw_dark_px = int(np.count_nonzero(dark_fish[by : by + bh, bx : bx + bw][comp_roi]))
                if raw_dark_px < 50:
                    continue
                dv_vals = dv[by : by + bh, bx : bx + bw][comp_roi]
                dh_vals = dh[by : by + bh, bx : bx + bw][comp_roi]
                peak_dv = float(np.percentile(dv_vals, 90))
                med_dh = float(np.median(dh_vals))
                peak_dh = float(np.percentile(dh_vals, 90))
                # Large blue-black silhouettes exceed the daytime school cap.
                # Only admit dense, distinctly bluer cores against green water.
                if area > 2800 and (
                    raw_dark_px < 0.55 * area or med_dh < 8.0 or peak_dv < 40.0
                    or np.median((bb[by:by+bh, bx:bx+bw] - gg[by:by+bh, bx:bx+bw])[comp_roi]) < 2
                ):
                    continue
                lin_ok = peak_dv >= 28.0 and (med_dh >= 2.8 or peak_dv >= 35.0)
                shad_cand_ok = False
                if (not lin_ok) and dg_rel is not None and d_lbg is not None:
                    p90_dgr_d = float(np.percentile(dg_rel[by : by + bh, bx : bx + bw][comp_roi], 90))
                    p90_lbg_d = float(np.percentile(d_lbg[by : by + bh, bx : bx + bw][comp_roi], 90))
                    shad_cand_ok = (peak_dh >= 5.0) and (p90_dgr_d >= 0.15) and (p90_lbg_d >= 0.16)
                if not (lin_ok or shad_cand_ok):
                    continue

                # Isolated-silhouette 360-deg perimeter contrast: rejects lobes of tree/player/bank shadows
                pad_r = 12
                ry0, ry1 = max(0, by - pad_r), min(h, by + bh + pad_r)
                rx0, rx1 = max(0, bx - pad_r), min(w, bx + bw + pad_r)
                comp_pad = (lf[ry0:ry1, rx0:rx1] == lbl).astype(np.uint8) * 255
                ring_mask = (
                    (cv2.dilate(comp_pad, k_ring_outer) > 0)
                    & (cv2.dilate(comp_pad, k_ring_inner) == 0)
                    & (water_mask[ry0:ry1, rx0:rx1] > 0)
                    & (~foam_mask[ry0:ry1, rx0:rx1])
                )
                if int(np.count_nonzero(ring_mask)) < 55:
                    continue
                vv_pad = vv[ry0:ry1, rx0:rx1]
                ring_p25 = float(np.percentile(vv_pad[ring_mask], 25))
                comp_p25 = float(np.percentile(vv_pad[comp_pad > 0], 25))
                ring_ok = (ring_p25 - comp_p25) >= 17.0
                if (not ring_ok) and comp_p25 < 102.0 and log_bg is not None:
                    gg_pad = gg[ry0:ry1, rx0:rx1]
                    hh_pad = hh[ry0:ry1, rx0:rx1]
                    lbg_pad = log_bg[ry0:ry1, rx0:rx1]
                    ring_g25 = float(np.percentile(gg_pad[ring_mask], 25))
                    comp_g25 = float(np.percentile(gg_pad[comp_pad > 0], 25))
                    ring_dgr_d = (ring_g25 - comp_g25) / max(ring_g25, 18.0)
                    ring_dh_d = float(np.percentile(hh_pad[comp_pad > 0], 75) - np.percentile(hh_pad[ring_mask], 75))
                    ring_lbg_d = float(np.percentile(lbg_pad[comp_pad > 0], 75) - np.percentile(lbg_pad[ring_mask], 75))
                    ring_ok = (ring_dh_d >= 4.5) and (ring_lbg_d >= 0.16) and (ring_dgr_d >= 0.12)
                if not ring_ok:
                    continue

                # Daylight bank shadows have one dark, same-colour continuation
                # and a bright opposite edge. Protect blue-black bodies in shade.
                warm_bank = 38 <= med_h <= 65 and med_v <= 148
                if area >= (260 if warm_bank else 360) and dist_water[int(fcy), int(fcx)] <= 135:
                    box = np.s_[by:by+bh, bx:bx+bw]
                    core = comp_roi & (dark_fish[box] > 0)
                    blue = core & (bb[box] >= gg[box] + 2) & (dh[box] >= 4)
                    if warm_bank:
                        # In amber light a submerged body may be bluer than its
                        # surroundings without exceeding the absolute green level.
                        blue |= core & (d_lbg[box] >= 0.18) & (dh[box] >= 6)
                    if np.count_nonzero(blue) < 0.18 * raw_dark_px:
                        core_v = float(np.median(vv[box][core]))
                        core_h = float(np.median(hh[box][core]))
                        ring_v = vv_pad[ring_mask].astype(np.float32)
                        ring_h = hh[ry0:ry1, rx0:rx1][ring_mask].astype(np.float32)
                        same = (np.abs(ring_v - core_v) <= 12) & (np.abs(ring_h - core_h) <= 5)
                        bright = ring_v >= core_v + (18 if warm_bank else 24)
                        if same.mean() >= 0.10 and bright.mean() >= 0.30:
                            ys, xs = np.nonzero(ring_mask)
                            separation = math.hypot(
                                (xs[same].mean() - xs[bright].mean()) / bw,
                                (ys[same].mean() - ys[bright].mean()) / bh,
                            )
                            if separation >= 0.55:
                                continue

                results.append(
                    FishShadow(
                        cx=round(fcx, 1),
                        cy=round(fcy, 1),
                        area_px=raw_dark_px,
                        peak_contrast=round(max(peak_dv, peak_dh), 1),
                        box=(bx + x_off, by + y_off, bw, bh),
                        dist_to_player=dist,
                        is_gold=False,
                        source="river_cv",
                    )
                )

    if env is not None and env.recovery and not watching_bite and not aiming:
        # A narrow shadow on the ground can pass the 12px local contrast ring.
        # Require water beyond the silhouette on at least three sides.
        def supported_pool(f: FishShadow) -> bool:
            if f.source != "river_cv" or f.is_gold:
                return True
            x, y = int(f.cx) - x_off, int(f.cy) - y_off
            if not (0 <= x < w and 0 <= y < h and water_mask[y, x]):
                return False
            patch = np.s_[max(0, y-68):y+69:3, max(0, x-68):x+69:3]
            wet = calm[patch]
            if wet.mean() < 0.56:
                return False
            edges = (wet[:10], wet[-10:], wet[:, :10], wet[:, -10:])
            return sum(edge.mean() >= 0.42 for edge in edges) >= 3

        results = [f for f in results if supported_pool(f)]
    if profile.cv_body_check and not watching_bite:
        results = [
            f for f in results
            if f.source != "river_cv" or _cool_day_cv_body(
                f, hsv, water_mask, x_off, y_off, snow_ground=profile.snow_ground,
                warm_snow=profile.warm_snow, dim_snow=profile.dim_snow,
            )
        ]
    elif profile.cv_rear_y is not None and not watching_bite and not aiming:
        # Check only suspect CV-only marks. Preserve near-bank and distant
        # fish with a compact blue body, plus all AI and gold candidates.
        results = [
            f for f in results
            if f.source != "river_cv" or f.is_gold
            or (f.cy < profile.cv_rear_y and
                (profile.cv_far_dx is None or abs(f.cx - player_xy[0]) < profile.cv_far_dx))
            or _cool_day_cv_body(f, hsv, water_mask, x_off, y_off)
        ]
    if (snow_teal and has_calm_bg and not watching_bite and not aiming
            and not any(155 <= f.cy <= 525 and 88 <= f.dist_to_player <= 455 for f in results)):
        # On the green side of teal a submerged fish can remain B<G. Use
        # the existing relative colour maps. Keep the night detector and
        # its absolute blue predicate intact for every original profile.
        weak = (interior_cv & calm & (bg_h >= 69) & (bg_h <= 111)
                & (dg >= 3.5) & (dg_rel >= .115) & (d_lbg >= .105) & (dh >= 3.5))
        _add_snow_silhouettes(results, weak, hsv, water_mask, calm, gg, dg, log_bg,
                              player_xy, max_y, x_off, y_off, shadow=False)
    # A long empty stretch merits a second scale, not a lower confidence
    # threshold. Use the same screen-space wall, HUD and pool masks as above.
    if (
        patrol_crop and profile.crop_after_s is not None and not watching_bite
        and not aiming and (profile.dim_snow or (not amber_water and not dark_teal))
        and use_ai and fish_ai is not None and fish_ai.ready and has_calm_bg
        and water_side in ("left", "right") and bgr.shape[:2] == (720, 1280)
        and not any(155 <= f.cy <= 525 and 88 <= f.dist_to_player <= 455 for f in results)
    ):
        left, top = (64 if water_side == "left" else 416), 100
        crop = np.s_[top:top+480, left:left+800]
        hits = fish_ai.detect(
            bgr[crop], conf_fish=profile.crop_confidence, conf_gold=0.55, min_y=55, max_y=425,
            hud_mask=hud[crop], water_mask=water_mask_pool[crop], max_water_dist_px=None,
            player_xy=(player_xy[0] - left, player_xy[1] - top),
        )
        for hit in hits:
            bx, by, bw, bh = hit.box
            cx, cy = hit.cx + left, hit.cy + top
            u, v = int(cx) - x_off, int(cy) - y_off
            body_x, body_y = bx + left - x_off, by + top - y_off
            if (
                hit.is_gold or not 120 <= hit.area_px <= 4200 or hit.dist_to_player > 455
                or bx < 3 or by < 3 or bx + bw >= 797 or by + bh >= 477
                or not (0 <= body_x <= w - bw and 0 <= body_y <= h - bh)
                or not (0 <= u < w and 0 <= v < h and interior_cv[v, u])
                or any(math.hypot(cx - f.cx, cy - f.cy) <= 58 for f in results)
            ):
                continue
            fish = FishShadow(
                cx=cx, cy=cy, box=(bx + left, by + top, bw, bh), area_px=hit.area_px,
                peak_contrast=round(hit.confidence * 100, 1), dist_to_player=hit.dist_to_player,
                source="ai_fish",
            )
            if _cool_day_cv_body(
                fish, hsv, water_mask, x_off, y_off, snow_ground=profile.snow_ground,
                warm_snow=profile.warm_snow, dim_snow=profile.dim_snow,
            ):
                results.append(fish)
    if (profile.name == "night_snow_ground" and env is not None and env.env_mode == "active"
            and snow_teal and has_calm_bg and not aiming and not watching_bite):
        # The green side of bridge shade can stay B <= G. Use relative colour
        # and keep this pass after both AI scales, even for mixed schools.
        shadow = (interior_cv & calm & (bg_h >= 81) & (bg_h <= 98) & (bg_g >= 23) & (bg_g <= 65)
                  & (vv <= 77) & (ss >= 112) & (hh <= 114)
                  & (dg >= 2.5) & (dg_rel >= .078) & (dh >= 2.1) & (d_lbg >= .072))
        _add_snow_silhouettes(results, shadow, hsv, water_mask, calm, gg, dg, log_bg,
                              player_xy, max_y, x_off, y_off, shadow=True)
    if aiming:
        # Use the full-screen wall mask and ROI-local foam in their own coordinates.
        def clear_drop(fish: FishShadow) -> bool:
            x, y = int(fish.cx), int(fish.cy)
            if fish.cy > max_y or np.any(wf_wall_mask[max(0, y-16):y+17, max(0, x-16):x+17]):
                return False
            x, y = x - x_off, y - y_off
            if not (0 <= x < w and 0 <= y < h):
                return False
            spray = foam_mask[max(0, y-24):y+25, max(0, x-24):x+25]
            return float(np.mean(spray)) < 0.16

        results = [f for f in results if clear_drop(f)]
    results.sort(key=lambda f: (f.dist_to_player, -f.peak_contrast))
    return results


def river_scene_motion(
    prev_bgr: np.ndarray | None,
    curr_bgr: np.ndarray | None,
) -> tuple[float, float, float]:
    """Measure ground-plane scrolling `(dx_px, dy_px, confidence)` behind player feet (1280x720).

    When walking forward (`W`), static grass/stone/bank textures scroll downward (`dy_px > 0`).
    Returns `(0.0, 0.0, 0.0)` if frames are invalid.
    """
    if (
        prev_bgr is None
        or curr_bgr is None
        or getattr(prev_bgr, "ndim", 0) != 3
        or getattr(curr_bgr, "ndim", 0) != 3
        or prev_bgr.shape[:2] != curr_bgr.shape[:2]
    ):
        return (0.0, 0.0, 0.0)

    h, w = prev_bgr.shape[:2]
    x0, x1 = int(round(w * 380 / 1280)), int(round(w * 900 / 1280))
    y0, y1 = int(round(h * 475 / 720)), int(round(h * 665 / 720))
    if x1 - x0 < 80 or y1 - y0 < 60:
        return (0.0, 0.0, 0.0)

    g_prev = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_curr = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((g_prev.shape[1], g_prev.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g_prev, g_curr, win)
    return (float(dx), float(dy), float(resp))
