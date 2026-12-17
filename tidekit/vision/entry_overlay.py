"""Story skip and common login reward overlays only."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from tidekit.core.runtime import RESOURCE
SKIP_ROI = (1080, 10, 195, 75)
REWARD_TITLE_ROI = (545, 130, 195, 85)
REWARD_CONTINUE_ROI = (530, 620, 220, 80)
SKIP_ESC_CC_THRESHOLD = 0.78
SKIP_ESC_SQ_THRESHOLD = 0.80
SKIP_ICON_CC_THRESHOLD = 0.76
SKIP_ICON_CONTRAST_MIN = 40.0
SKIP_DX_MIN = 70
SKIP_DX_MAX = 122
SKIP_DY_MAX = 5
REWARD_CONTINUE_CC_THRESHOLD = 0.72
REWARD_TITLE_CC_THRESHOLD = 0.72
REWARD_TITLE_CHAR_CC_THRESHOLD = 0.80
REWARD_TITLE_GOLD_MIN_RATIO = 0.08


@dataclass(frozen=True)
class OverlayHit:
    kind: str  # "skip" | "reward" | "showcase"
    click_point: tuple[int, int]
    primary_score: float
    secondary_score: float
    box: tuple[int, int, int, int]


class EntryOverlay:
    """Recognize common skip and reward overlays during game entry."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "entry"):
        self._image_root = image_root
        self._esc_bgr: np.ndarray | None = None
        self._esc_mask3: np.ndarray | None = None
        self._icon_gray: np.ndarray | None = None
        self._icon_alpha: np.ndarray | None = None
        self._icon_fill_mask: np.ndarray | None = None
        self._icon_outline_mask: np.ndarray | None = None
        self._title_gray: np.ndarray | None = None
        self._title_char_slices: list[tuple[int, np.ndarray]] = []
        self._continue_gray: np.ndarray | None = None
        self._load_templates()

    def _load_image(self, filename: str, flags: int) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
        return np.ascontiguousarray(raw) if raw is not None else None

    def _load_templates(self) -> None:
        esc_raw = self._load_image("entry_skip_esc.png", cv2.IMREAD_UNCHANGED)
        if esc_raw is not None and esc_raw.ndim == 3 and esc_raw.shape[2] == 4:
            self._esc_bgr = np.ascontiguousarray(esc_raw[:, :, :3])
            alpha = np.ascontiguousarray(esc_raw[:, :, 3])
            self._esc_mask3 = np.ascontiguousarray(cv2.merge([alpha, alpha, alpha]))

        ico_raw = self._load_image("entry_skip_icon.png", cv2.IMREAD_UNCHANGED)
        if ico_raw is not None and ico_raw.ndim == 3 and ico_raw.shape[2] == 4:
            bgr = np.ascontiguousarray(ico_raw[:, :, :3])
            alpha = np.ascontiguousarray(ico_raw[:, :, 3])
            self._icon_gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            self._icon_alpha = alpha
            # Separate bright cream interior of ⏭ from its darker outline for contrast verification.
            fill = (alpha > 0) & (bgr[:, :, 2] > 180) & (bgr[:, :, 1] > 190) & (bgr[:, :, 0] > 160)
            outline = (alpha > 0) & (~fill)
            if int(fill.sum()) >= 30 and int(outline.sum()) >= 20:
                self._icon_fill_mask = fill
                self._icon_outline_mask = outline

        title_raw = self._load_image("entry_reward_title.png", cv2.IMREAD_COLOR)
        if title_raw is not None and title_raw.ndim == 3 and title_raw.shape[1] >= 60:
            self._title_gray = np.ascontiguousarray(cv2.cvtColor(title_raw, cv2.COLOR_BGR2GRAY))
            # Split the 3 clean characters ('得', '物', '品') so a sparkle over any 1 char still matches.
            w = self._title_gray.shape[1]
            c1 = w // 3
            c2 = (2 * w) // 3
            self._title_char_slices = [
                (0, np.ascontiguousarray(self._title_gray[:, 0 : min(w, c1 + 1)])),
                (max(0, c1 - 1), np.ascontiguousarray(self._title_gray[:, max(0, c1 - 1) : min(w, c2 + 1)])),
                (max(0, c2 - 1), np.ascontiguousarray(self._title_gray[:, max(0, c2 - 1) : w])),
            ]

        cont_raw = self._load_image("entry_reward_continue.png", cv2.IMREAD_COLOR)
        if cont_raw is not None and cont_raw.ndim == 3:
            self._continue_gray = np.ascontiguousarray(cv2.cvtColor(cont_raw, cv2.COLOR_BGR2GRAY))

    @property
    def skip_ready(self) -> bool:
        return (
            self._esc_bgr is not None
            and self._esc_mask3 is not None
            and self._icon_gray is not None
            and self._icon_alpha is not None
        )

    @property
    def reward_ready(self) -> bool:
        return self._title_gray is not None and self._continue_gray is not None

    @staticmethod
    def _safe_match_max(
        crop: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[float, int, int]:
        if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
            return (0.0, 0, 0)
        if mask is not None:
            res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        else:
            res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        return (float(max_val), int(max_loc[0]), int(max_loc[1]))

    def detect_skip(self, frame: np.ndarray | None) -> OverlayHit | None:
        """Detect top-right `[Esc] 跳过 ⏭` on the cooking cutscene."""
        if not self.skip_ready or frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = SKIP_ROI
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None

        crop_bgr = frame[ry : ry + rh, rx : rx + rw]
        esc_cc, ex, ey = self._safe_match_max(crop_bgr, self._esc_bgr, self._esc_mask3)
        if esc_cc < SKIP_ESC_CC_THRESHOLD:
            return None

        eh, ew = self._esc_bgr.shape[:2]
        esc_patch = crop_bgr[ey : ey + eh, ex : ex + ew]
        sq_res = cv2.matchTemplate(esc_patch, self._esc_bgr, cv2.TM_SQDIFF_NORMED, mask=self._esc_mask3)
        esc_sq = 1.0 - float(np.nan_to_num(sq_res[0, 0], nan=1.0, posinf=1.0, neginf=1.0))
        if esc_sq < SKIP_ESC_SQ_THRESHOLD:
            return None

        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        ico_cc, ix, iy = self._safe_match_max(crop_gray, self._icon_gray, self._icon_alpha)
        if ico_cc < SKIP_ICON_CC_THRESHOLD:
            return None

        dx = ix - ex
        dy = abs(iy - ey)
        if not (SKIP_DX_MIN <= dx <= SKIP_DX_MAX and dy <= SKIP_DY_MAX):
            return None

        ih, iw = self._icon_gray.shape[:2]
        ico_patch = crop_gray[iy : iy + ih, ix : ix + iw]
        if self._icon_fill_mask is not None and self._icon_outline_mask is not None:
            fill_mean = float(ico_patch[self._icon_fill_mask].mean())
            outline_mean = float(ico_patch[self._icon_outline_mask].mean())
            if (fill_mean - outline_mean) < SKIP_ICON_CONTRAST_MIN:
                return None

        abs_ex, abs_ey = rx + ex, ry + ey
        abs_ix, abs_iy = rx + ix, ry + iy
        # Click directly on `跳过` centered between `[Esc]` right edge and `⏭` left edge.
        click_x = (abs_ex + ew + abs_ix) // 2
        click_y = (abs_ey + eh // 2 + abs_iy + ih // 2) // 2
        box_y = min(abs_ey, abs_iy)
        box_h = max(abs_ey + eh, abs_iy + ih) - box_y
        box = (abs_ex, box_y, (abs_ix + iw) - abs_ex, box_h)
        return OverlayHit(
            kind="skip",
            click_point=(int(click_x), int(click_y)),
            primary_score=min(esc_cc, esc_sq),
            secondary_score=ico_cc,
            box=box,
        )

    @staticmethod
    def _has_gold_title_ink(title_bgr: np.ndarray) -> bool:
        if title_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(title_bgr, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 38)
            & (hsv[:, :, 1] >= 60)
            & (hsv[:, :, 2] >= 150)
        )
        return float(gold.mean()) >= REWARD_TITLE_GOLD_MIN_RATIO

    def _match_reward_title(self, crop_bgr: np.ndarray) -> tuple[float, tuple[int, int, int, int]] | None:
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        th, tw = self._title_gray.shape[:2]
        full_cc, fx, fy = self._safe_match_max(crop_gray, self._title_gray)
        if full_cc >= REWARD_TITLE_CC_THRESHOLD:
            patch = crop_bgr[fy : fy + th, fx : fx + tw]
            if self._has_gold_title_ink(patch):
                return (full_cc, (fx, fy, tw, th))

        # Sparkle fallback: if a bright sparkle overlaps 1 character of '得物品',
        # verify at least 2 of the 3 character slices match at their expected horizontal offsets.
        if len(self._title_char_slices) == 3:
            hits: list[tuple[int, float, int, int]] = []
            for offset_x, ch_tpl in self._title_char_slices:
                ch_cc, cx, cy = self._safe_match_max(crop_gray, ch_tpl)
                if ch_cc >= REWARD_TITLE_CHAR_CC_THRESHOLD:
                    hits.append((offset_x, ch_cc, cx, cy))
            for i in range(len(hits)):
                for j in range(i + 1, len(hits)):
                    off_i, sc_i, xi, yi = hits[i]
                    off_j, sc_j, xj, yj = hits[j]
                    expected_dx = off_j - off_i
                    if abs((xj - xi) - expected_dx) <= 3 and abs(yj - yi) <= 3:
                        est_x = max(0, min(crop_bgr.shape[1] - tw, xi - off_i))
                        est_y = max(0, min(crop_bgr.shape[0] - th, (yi + yj) // 2))
                        patch = crop_bgr[est_y : est_y + th, est_x : est_x + tw]
                        if self._has_gold_title_ink(patch):
                            return (min(sc_i, sc_j), (est_x, est_y, tw, th))
        return None

    def detect_reward_title(self, frame: np.ndarray | None) -> float | None:
        """Detect the golden `获得物品` banner alone (e.g., while `点击屏幕继续` is fading in)."""
        if self._title_gray is None or frame is None or frame.ndim != 3:
            return None
        tx0, ty0, tw, th = REWARD_TITLE_ROI
        if frame.shape[0] < ty0 + th or frame.shape[1] < tx0 + tw:
            return None
        title_match = self._match_reward_title(frame[ty0 : ty0 + th, tx0 : tx0 + tw])
        return title_match[0] if title_match is not None else None

    def detect_reward(self, frame: np.ndarray | None) -> OverlayHit | None:
        """Detect `获得物品` + `点击屏幕继续` cooking result screen."""
        if not self.reward_ready or frame is None or frame.ndim != 3:
            return None
        cx0, cy0, cw, ch = REWARD_CONTINUE_ROI
        tx0, ty0, tw, th = REWARD_TITLE_ROI
        if frame.shape[0] < max(cy0 + ch, ty0 + th) or frame.shape[1] < max(cx0 + cw, tx0 + tw):
            return None

        cont_gray = cv2.cvtColor(frame[cy0 : cy0 + ch, cx0 : cx0 + cw], cv2.COLOR_BGR2GRAY)
        cont_cc, lx, ly = self._safe_match_max(cont_gray, self._continue_gray)
        if cont_cc < REWARD_CONTINUE_CC_THRESHOLD:
            return None

        title_bgr = frame[ty0 : ty0 + th, tx0 : tx0 + tw]
        title_match = self._match_reward_title(title_bgr)
        if title_match is None:
            return None
        title_cc, _ = title_match

        tpl_h, tpl_w = self._continue_gray.shape[:2]
        abs_cx = cx0 + lx
        abs_cy = cy0 + ly
        click_x = abs_cx + tpl_w // 2
        click_y = abs_cy + tpl_h // 2
        return OverlayHit(
            kind="reward",
            click_point=(int(click_x), int(click_y)),
            primary_score=title_cc,
            secondary_score=cont_cc,
            box=(abs_cx, abs_cy, tpl_w, tpl_h),
        )
