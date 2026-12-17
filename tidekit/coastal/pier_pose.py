"""Registration-free Bird's-Eye SIFT 3-DOF visual pose localizer for wooden coastal piers.

Locks the player's metric 2D rigid pose `(x, y, yaw_deg)` in the unified wooden-pier
coordinate frame (`resource/data/coastal_pier_atlas.npz`), enabling closed-loop waypoint
bypass around both sides of the wooden pier (including umbrella-occluded approaches and
on-deck ramp exits) without relying on fragile screen-space bounding boxes.

Coordinate convention (Bird's-Eye ground units, ~70 px per meter):
- Origin `(0, 0)`: geometric center of the wooden ramp's inland tip.
- `+X`: seaward along the ramp centerline (onto the wooden ramp/dock); `-X`: inland sand.
- `+Y`: shoreline direction when `ocean_side == "right"` (`yaw_deg ≈ 0°`);
  `-Y`: shoreline direction when `ocean_side == "left"` (`yaw_deg ≈ ±180°`).
- `yaw_deg` in `[-180, 180]`: `0°` = facing `+Y`, `+90°` = facing `+X` (seaward),
  `±180°` = facing `-Y`, `-90°` = facing `-X` (inland).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading

import cv2
import numpy as np

from tidekit.core.runtime import RESOURCE


PIER_ATLAS_PATH = RESOURCE / "data" / "coastal_pier_atlas.npz"

# Verified wooden ramp / dock collision footprint in unified pier world coordinates:
# ramp spans roughly x in [0, +340], y in [-105, +135]; dock + umbrella extend seaward (x > +220).
_RAMP_DECK_X_MIN: float = -10.0
_RAMP_DECK_Y_MIN: float = -115.0
_RAMP_DECK_Y_MAX: float = 145.0

_LOCALIZER_LOCK = threading.Lock()
_CACHED_LOCALIZER: CoastalPierLocalizer | None = None
_LOCALIZER_INIT_DONE = False


@dataclass(frozen=True)
class PierPose:
    """Metric 2D rigid pose `(x, y, yaw_deg)` of the player in unified wooden-pier coordinates."""

    x: float
    y: float
    yaw_deg: float
    inliers: int
    keyframe: str
    scale: float = 1.0


@dataclass(frozen=True)
class PierVoAnchor:
    """Live same-lighting BEV SIFT anchor for frame-to-frame visual odometry bridging."""

    pose: PierPose
    pts: np.ndarray
    desc: np.ndarray
    hops: int = 0


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into `[-180, 180]`."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def pier_yaw_align_dx(
    ocean_side: str,
    yaw_deg: float,
    *,
    px_per_deg: float = 8.0,
    gain: float = 0.65,
    deadband_deg: float = 4.5,
    max_err_deg: float = 85.0,
    max_step_dx: int = 180,
) -> int:
    """Return bounded horizontal camera mouse delta `dx` to square the camera parallel to the pier.

    Target shore-parallel heading is `0°` (`+Y`) when `ocean_side == "right"` and `180°` (`-Y`)
    when `ocean_side == "left"`. Rejects implausible errors (`> max_err_deg`) and small jitter
    (`<= deadband_deg`) so pose alignment stays smooth and never jerks the camera.
    """
    target_yaw = 0.0 if ocean_side == "right" else 180.0
    err_deg = wrap_angle_deg(target_yaw - float(yaw_deg))
    if abs(err_deg) <= float(deadband_deg) or abs(err_deg) > float(max_err_deg):
        return 0
    raw_dx = int(round(err_deg * float(px_per_deg) * float(gain)))
    return max(-int(max_step_dx), min(int(max_step_dx), raw_dx))


def pier_world_delta_to_camera(
    dx_w: float,
    dy_w: float,
    yaw_deg: float,
) -> tuple[float, float]:
    """Project a pier-world displacement `(dx_w, dy_w)` into camera axes `(move_right, move_forward)`."""
    rad = math.radians(float(yaw_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    move_right = float(dx_w) * c - float(dy_w) * s
    move_forward = float(dx_w) * s + float(dy_w) * c
    return (move_right, move_forward)


def pier_world_delta_to_keys(
    dx_w: float,
    dy_w: float,
    yaw_deg: float,
    *,
    keep_forward: bool = False,
) -> tuple[str, ...]:
    """Quantize a pier-world vector `(dx_w, dy_w)` into 8-way camera-relative WASD key names.

    When `keep_forward=True` (normal sand bypass legs off the deck), widens the forward-diagonal
    sectors up to `+-82°` so mild camera yaw jitter never snaps diagonal `W+A`/`W+D` into pure
    sideways `A`/`D` marching straight inland.
    """
    mr, mf = pier_world_delta_to_camera(dx_w, dy_w, yaw_deg)
    if math.hypot(mr, mf) < 1e-3:
        return ()
    # Angle in degrees clockwise from camera-forward (`0` = forward, `+90` = right, `-90` = left).
    ang = math.degrees(math.atan2(mr, mf))
    diag_limit = 82.0 if keep_forward else 67.5
    if -22.5 <= ang <= 22.5:
        return ("forward",)
    if 22.5 < ang <= diag_limit:
        return ("forward", "right")
    if diag_limit < ang <= 112.5:
        return ("right",)
    if 112.5 < ang <= 157.5:
        return ("backward", "right")
    if -diag_limit <= ang < -22.5:
        return ("forward", "left")
    if -112.5 <= ang < -diag_limit:
        return ("left",)
    if -157.5 <= ang < -112.5:
        return ("backward", "left")
    return ("backward",)


def is_pose_on_pier_deck(pose: PierPose) -> bool:
    """Return True when the player's world pose lies on top of the raised wooden ramp/deck."""
    return (
        float(pose.x) >= _RAMP_DECK_X_MIN
        and _RAMP_DECK_Y_MIN <= float(pose.y) <= _RAMP_DECK_Y_MAX
    )


def plan_pier_bypass_waypoints(
    ocean_side: str,
    start_pose: PierPose,
) -> list[tuple[float, float]]:
    """Return ordered `(x, y)` pier-world waypoints to smoothly bypass the pier on open sand.

    All waypoints lie inside the verified atlas visibility zone (safe sand corridor `x = -52`
    cleanly clears both the legacy wooden ramp tip at `x = 0` and the upgraded pier's beveled
    inland trim at `x ≈ -20`, while keeping the entire ramp in view for continuous SIFT tracking):
    - `ocean_side == "right"`: travels in `+Y` (`WP1=(-52, -105) -> WP2=(-52, +115) -> WP3=(+185, +210)`).
    - `ocean_side == "left"`: travels in `-Y` (`WP1=(-52, +120) -> WP2=(-52, -110) -> WP3=(+210, -280)`).
    - If `start_pose` is already on the raised wooden ramp/deck, prepends a straight ramp-exit
      waypoint `(-50, 10)` so the player walks cleanly down the ramp centerline onto sand first.
    """
    wps: list[tuple[float, float]] = []
    if is_pose_on_pier_deck(start_pose):
        wps.append((-50.0, 10.0))

    if ocean_side == "right":
        # Patrol advances toward +Y (north). If already north of the ramp (`y >= 110`),
        # skip both inland bypass waypoints and return directly seaward to the shoreline.
        if start_pose.y < 110.0:
            if not (start_pose.y >= -95.0 and start_pose.x <= -28.0) and not is_pose_on_pier_deck(start_pose):
                wps.append((-52.0, -105.0))
            wps.append((-52.0, 115.0))
        wps.append((185.0, 245.0))
    else:
        # Patrol advances toward -Y (south). If already south of the ramp (`y <= -105`),
        # skip both inland bypass waypoints and return directly seaward to the shoreline.
        if start_pose.y > -105.0:
            if not (start_pose.y <= 110.0 and start_pose.x <= -28.0) and not is_pose_on_pier_deck(start_pose):
                wps.append((-52.0, 120.0))
            wps.append((-52.0, -110.0))
        wps.append((210.0, -280.0))
    return wps


class CoastalPierLocalizer:
    """Bird's-Eye IPM + CLAHE-SIFT 3-DOF visual pose estimator for wooden coastal piers."""

    def __init__(self, atlas_path: Path = PIER_ATLAS_PATH) -> None:
        self._atlas_path = Path(atlas_path)
        self._h_ipm: np.ndarray | None = None
        self._p_be: tuple[float, float] = (423.1, 355.7)
        self._bev_size: tuple[int, int] = (980, 540)
        self._keyframes: list[tuple[str, tuple[float, float, float], np.ndarray, np.ndarray]] = []
        self._sift = cv2.SIFT_create(nfeatures=950, contrastThreshold=0.015, edgeThreshold=14)
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._bf = cv2.BFMatcher(cv2.NORM_L2)
        self._lock = threading.Lock()
        self._load_atlas()

    def _load_atlas(self) -> None:
        if not self._atlas_path.is_file():
            return
        with np.load(str(self._atlas_path), allow_pickle=False) as data:
            self._h_ipm = np.asarray(data["h_ipm"], dtype=np.float32)
            p_be = np.asarray(data["p_be"], dtype=np.float32).reshape(-1)
            self._p_be = (float(p_be[0]), float(p_be[1]))
            if "bev_size" in data:
                bs = np.asarray(data["bev_size"], dtype=np.int32).reshape(-1)
                self._bev_size = (int(bs[0]), int(bs[1]))
            names = [str(n) for n in data["names"]]
            poses = np.asarray(data["poses"], dtype=np.float32)
            for idx, name in enumerate(names):
                pts = np.asarray(data[f"pts_{name}"], dtype=np.float32)
                desc = np.asarray(data[f"desc_{name}"], dtype=np.uint8).astype(np.float32)
                pose = (float(poses[idx, 0]), float(poses[idx, 1]), float(poses[idx, 2]))
                if len(pts) >= 10:
                    self._keyframes.append((name, pose, pts, desc))

    @property
    def ready(self) -> bool:
        return self._h_ipm is not None and bool(self._keyframes)

    @property
    def keyframe_count(self) -> int:
        return len(self._keyframes)

    def _extract_bev_features(
        self,
        bgr: np.ndarray,
        *,
        ocean_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        assert self._h_ipm is not None
        im = bgr if (bgr.shape[1] == 1280 and bgr.shape[0] == 720) else cv2.resize(bgr, (1280, 720))
        mask = np.full((720, 1280), 255, dtype=np.uint8)
        mask[:92, :180] = 0
        mask[:395, :255] = 0
        mask[:92, 830:] = 0
        mask[610:, :225] = 0
        mask[515:, 955:] = 0
        cv2.circle(mask, (640, 415), 78, 0, -1)
        if ocean_mask is not None and ocean_mask.size > 0:
            oc = (
                ocean_mask
                if ocean_mask.shape[:2] == (720, 1280)
                else cv2.resize(ocean_mask, (1280, 720), interpolation=cv2.INTER_NEAREST)
            )
            mask[oc > 0] = 0
        bev_w, bev_h = self._bev_size
        bev = cv2.warpPerspective(im, self._h_ipm, (bev_w, bev_h), flags=cv2.INTER_LINEAR)
        m_bev = cv2.warpPerspective(mask, self._h_ipm, (bev_w, bev_h), flags=cv2.INTER_NEAREST)
        m_bev = cv2.erode(m_bev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        gray = self._clahe.apply(cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY))
        kps, desc = self._sift.detectAndCompute(gray, m_bev)
        if not kps or desc is None:
            return (np.zeros((0, 2), dtype=np.float32), None)
        pts = np.float32([k.pt for k in kps])
        return (pts, np.asarray(desc, dtype=np.float32))

    def _match_keyframe(
        self,
        qpts: np.ndarray,
        qdesc: np.ndarray,
        kf: tuple[str, tuple[float, float, float], np.ndarray, np.ndarray],
        *,
        min_inliers: int,
    ) -> PierPose | None:
        name, (xk, yk, yawk), rpts, rdesc = kf
        matches = self._bf.knnMatch(qdesc, rdesc, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
        if len(good) < max(8, min_inliers):
            return None
        p1 = qpts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        p2 = rpts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        M, inl = cv2.estimateAffinePartial2D(
            p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.5, maxIters=500
        )
        if M is None or inl is None:
            return None
        n_in = int(np.sum(inl))
        sc = float(math.hypot(M[0, 0], M[0, 1]))
        req_inliers = max(min_inliers, 13) if sc < 0.75 else min_inliers
        if n_in < req_inliers or not (0.60 <= sc <= 1.40):
            return None

        qx0, qy0 = self._p_be
        rx0 = float(M[0, 0] * qx0 + M[0, 1] * qy0 + M[0, 2])
        ry0 = float(M[1, 0] * qx0 + M[1, 1] * qy0 + M[1, 2])
        rx1 = float(M[0, 0] * qx0 + M[0, 1] * (qy0 - 50.0) + M[0, 2])
        ry1 = float(M[1, 0] * qx0 + M[1, 1] * (qy0 - 50.0) + M[1, 2])

        du = rx0 - qx0
        dfwd = -(ry0 - qy0)
        rel_yaw = float(math.degrees(math.atan2(rx1 - rx0, -(ry1 - ry0))))
        rad = math.radians(yawk)
        wx = xk + du * math.cos(rad) + dfwd * math.sin(rad)
        wy = yk - du * math.sin(rad) + dfwd * math.cos(rad)
        wyaw = wrap_angle_deg(yawk + rel_yaw)
        if abs(wx) > 800.0 or abs(wy) > 900.0:
            return None
        return PierPose(x=wx, y=wy, yaw_deg=wyaw, inliers=n_in, keyframe=name, scale=sc)

    def _select_ordered_keyframes(
        self,
        *,
        hint_xy: tuple[float, float] | None,
        ocean_side: str | None,
    ) -> list[tuple[str, tuple[float, float, float], np.ndarray, np.ndarray]]:
        if ocean_side == "right":
            ordered = [k for k in self._keyframes if abs(k[1][2]) <= 100.0] or self._keyframes
        elif ocean_side == "left":
            ordered = [k for k in self._keyframes if abs(k[1][2]) >= 80.0] or self._keyframes
        else:
            ordered = self._keyframes
        if hint_xy is not None:
            hx, hy = float(hint_xy[0]), float(hint_xy[1])
            ordered = sorted(
                ordered,
                key=lambda k: (k[1][0] - hx) ** 2 + (k[1][1] - hy) ** 2,
            )
        return ordered

    def _match_live_vo_anchor(
        self,
        qpts: np.ndarray,
        qdesc: np.ndarray,
        anchor: PierVoAnchor,
        *,
        min_inliers: int = 12,
        max_step_px: float = 220.0,
        max_step_yaw_deg: float = 45.0,
    ) -> PierPose | None:
        """Estimate live relative 3-DOF pose against the same-lighting BEV VO anchor."""
        if len(qpts) < min_inliers or len(anchor.pts) < min_inliers:
            return None
        ap = anchor.pose
        cand = self._match_keyframe(
            qpts,
            qdesc,
            ("live_vo", (ap.x, ap.y, ap.yaw_deg), anchor.pts, anchor.desc),
            min_inliers=min_inliers,
        )
        if cand is None:
            return None
        # Same-session consecutive frames share identical camera scale; reject implausible warps/jumps.
        if not (0.82 <= cand.scale <= 1.22):
            return None
        if math.hypot(cand.x - ap.x, cand.y - ap.y) > max_step_px:
            return None
        if abs(wrap_angle_deg(cand.yaw_deg - ap.yaw_deg)) > max_step_yaw_deg:
            return None
        return cand

    def estimate_pose_tracked(
        self,
        bgr: np.ndarray,
        *,
        ocean_mask: np.ndarray | None = None,
        hint_xy: tuple[float, float] | None = None,
        ocean_side: str | None = None,
        vo_anchor: PierVoAnchor | None = None,
        min_inliers: int = 10,
        vo_min_inliers: int = 12,
        max_vo_hops: int = 10,
        vo_promote_dist_px: float = 65.0,
        vo_promote_yaw_deg: float = 15.0,
    ) -> tuple[PierPose | None, PierVoAnchor | None]:
        """Hybrid Atlas + same-lighting live BEV visual odometry 3-DOF pose estimation.

        1. First searches all same-hemisphere keyframes in the unified pier atlas (sorted by
           distance to `hint_xy` when available, with early exit once a strong `>= 22`-inlier
           lock is found) so legacy and upgraded piers never starve each other or require skin
           classification.
        2. Whenever the atlas hits, resets the live VO anchor to eliminate cumulative drift.
        3. Whenever the atlas misses (e.g., night/overcast/sunset mid-pier corridor not yet
           present in the static atlas), reuses the already-extracted BEV SIFT features to
           track smoothly against the same-lighting live anchor frame, promoting a new anchor
           only after moving `>= vo_promote_dist_px` or rotating `>= vo_promote_yaw_deg`.
        """
        if not self.ready or bgr is None or getattr(bgr, "size", 0) == 0:
            return (None, vo_anchor)
        with self._lock:
            qpts, qdesc = self._extract_bev_features(bgr, ocean_mask=ocean_mask)
            if qdesc is None or len(qpts) < min_inliers:
                return (None, vo_anchor)

            ordered = self._select_ordered_keyframes(
                hint_xy=hint_xy,
                ocean_side=ocean_side,
            )

            best: PierPose | None = None
            for idx, kf in enumerate(ordered):
                cand = self._match_keyframe(qpts, qdesc, kf, min_inliers=min_inliers)
                if cand is not None and (best is None or cand.inliers > best.inliers):
                    best = cand
                if hint_xy is not None and idx >= 4 and best is not None and best.inliers >= 22:
                    break

            if best is not None:
                next_anchor = (
                    PierVoAnchor(pose=best, pts=qpts, desc=qdesc, hops=0)
                    if len(qpts) >= 20
                    else vo_anchor
                )
                return (best, next_anchor)

            if vo_anchor is not None and vo_anchor.hops < max_vo_hops:
                vo_pose = self._match_live_vo_anchor(
                    qpts,
                    qdesc,
                    vo_anchor,
                    min_inliers=vo_min_inliers,
                )
                if vo_pose is not None:
                    moved = math.hypot(vo_pose.x - vo_anchor.pose.x, vo_pose.y - vo_anchor.pose.y)
                    dyaw = abs(wrap_angle_deg(vo_pose.yaw_deg - vo_anchor.pose.yaw_deg))
                    should_promote = (
                        len(qpts) >= 24
                        and (
                            moved >= vo_promote_dist_px
                            or dyaw >= vo_promote_yaw_deg
                            or (vo_pose.inliers < 15 and moved >= 25.0)
                        )
                    )
                    next_anchor = (
                        PierVoAnchor(pose=vo_pose, pts=qpts, desc=qdesc, hops=vo_anchor.hops + 1)
                        if should_promote
                        else vo_anchor
                    )
                    return (vo_pose, next_anchor)

            return (None, vo_anchor)

    def estimate_pose(
        self,
        bgr: np.ndarray,
        *,
        ocean_mask: np.ndarray | None = None,
        hint_xy: tuple[float, float] | None = None,
        ocean_side: str | None = None,
        min_inliers: int = 10,
    ) -> PierPose | None:
        """Estimate exact player world pose `(x, y, yaw_deg)` in unified wooden-pier coordinates."""
        pose, _ = self.estimate_pose_tracked(
            bgr,
            ocean_mask=ocean_mask,
            hint_xy=hint_xy,
            ocean_side=ocean_side,
            vo_anchor=None,
            min_inliers=min_inliers,
        )
        return pose


def get_coastal_pier_localizer() -> CoastalPierLocalizer | None:
    """Return process-wide cached `CoastalPierLocalizer` (None if atlas unavailable)."""
    global _CACHED_LOCALIZER, _LOCALIZER_INIT_DONE
    if _LOCALIZER_INIT_DONE:
        return _CACHED_LOCALIZER
    with _LOCALIZER_LOCK:
        if not _LOCALIZER_INIT_DONE:
            loc = CoastalPierLocalizer()
            _CACHED_LOCALIZER = loc if loc.ready else None
            _LOCALIZER_INIT_DONE = True
    return _CACHED_LOCALIZER


__all__ = [
    "PIER_ATLAS_PATH",
    "PierPose",
    "PierVoAnchor",
    "CoastalPierLocalizer",
    "get_coastal_pier_localizer",
    "is_pose_on_pier_deck",
    "pier_world_delta_to_camera",
    "pier_world_delta_to_keys",
    "pier_yaw_align_dx",
    "plan_pier_bypass_waypoints",
    "wrap_angle_deg",
]
