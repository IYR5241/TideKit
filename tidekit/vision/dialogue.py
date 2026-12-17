"""Scaled dialogue detection for patrols and auto entry."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from tidekit.core.runtime import RESOURCE
from tidekit.core.game_view import scale_bottom_anchored_roi
BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
QUOTE_ROI = (890, 512, 52, 42)
CHOICE_ROI = (820, 60, 420, 430)
ARROW_ROI = (615, 682, 50, 36)
DOTS_ROI = (605, 662, 70, 33)
MIN_BUBBLE_CREAM_RATIO = 0.62
MIN_BUBBLE_TEXT_RATIO = 0.003
QUOTE_SQ_THRESHOLD = 0.95
QUOTE_CC_THRESHOLD = 0.88
ARROW_SQ_THRESHOLD = 0.91
ARROW_CC_THRESHOLD = 0.72
DOTS_SQ_THRESHOLD = 0.91
DOTS_CC_THRESHOLD = 0.75
INTERACT_F_ROI = (830, 340, 50, 180)
INTERACT_F_CC_THRESHOLD = 0.84
INTERACT_F_SQ_THRESHOLD = 0.86


@dataclass(frozen=True)
class DialogueHit:
    kind: str  # "choice" | "teardrop" | "typing" | "waiting"
    template: str
    sq_score: float
    cc_score: float
    box: tuple[int, int, int, int] | None = None
    choice_count: int = 0
    choice_boxes: tuple[tuple[int, int, int, int], ...] = ()


class DialogueDetector:
    """Fast (~1ms) background-invariant detector for 《星布谷地》 dialogue states."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "dialogue",
        *,
        vertical_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._vertical_scale_fn = vertical_scale_fn
        self._quote_template: tuple[str, np.ndarray, np.ndarray] | None = None
        self._arrow_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._dots_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._interact_f_template: np.ndarray | None = None
        self._scaled_interact_f: dict[float, np.ndarray] = {}
        self._scaled_templates: dict[
            float,
            tuple[
                tuple[str, np.ndarray, np.ndarray] | None,
                list[tuple[str, np.ndarray, np.ndarray]],
                list[tuple[str, np.ndarray, np.ndarray]],
            ],
        ] = {}
        self._load_templates()

    def _load_one(self, filename: str) -> tuple[str, np.ndarray, np.ndarray] | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        if raw.shape[2] == 4:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
        else:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return (filename, bgr, alpha)

    def _load_templates(self) -> None:
        self._quote_template = self._load_one("bubble_quote.png")
        for name in ("continue_cream.png", "continue_gold.png"):
            item = self._load_one(name)
            if item is not None:
                self._arrow_templates.append(item)
        item = self._load_one("continue_dots.png")
        if item is not None:
            self._dots_templates.append(item)
        f_path = self._image_root.parent / "exploration" / "interact_f.png"
        if f_path.is_file():
            raw = cv2.imdecode(np.fromfile(str(f_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None and raw.ndim == 3:
                self._interact_f_template = np.ascontiguousarray(raw)

    def _resolve_vertical_scale(self, vertical_scale: float | None) -> float:
        if vertical_scale is None:
            scale_fn = getattr(self, "_vertical_scale_fn", None)
            vertical_scale = scale_fn() if callable(scale_fn) else 1.0
        v = max(0.5, min(1.5, float(vertical_scale)))
        return 1.0 if abs(v - 1.0) < 1e-4 else round(v, 4)

    @staticmethod
    def _scale_template_vertical(
        item: tuple[str, np.ndarray, np.ndarray],
        vertical_scale: float,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        name, bgr, alpha = item
        if abs(vertical_scale - 1.0) < 1e-6:
            return item
        th, tw = bgr.shape[:2]
        sh = max(2, int(round(th * vertical_scale)))
        if sh == th:
            return item
        interp = cv2.INTER_AREA if sh < th else cv2.INTER_LINEAR
        # Premultiply BGR by alpha before vertical resizing so unmasked transparent border
        # pixels cannot bleed into edge weights of subtle watermarks like `bubble_quote.png`.
        af = (alpha.astype(np.float32) / 255.0)[:, :, None]
        premul = cv2.resize(bgr.astype(np.float32) * af, (tw, sh), interpolation=interp)
        ra_f = cv2.resize(af[:, :, 0], (tw, sh), interpolation=interp)
        safe_a = np.where(ra_f > 1e-4, ra_f, 1.0)[:, :, None]
        sbgr = np.clip(np.round(premul / safe_a), 0, 255).astype(np.uint8)
        salpha = np.where(ra_f >= 0.75, 255, 0).astype(np.uint8)
        if not np.any(salpha):
            salpha = np.where(ra_f >= 0.5, 255, 0).astype(np.uint8)
        return (name, np.ascontiguousarray(sbgr), np.ascontiguousarray(salpha))

    def _templates_for_scale(
        self,
        vertical_scale: float,
    ) -> tuple[
        tuple[str, np.ndarray, np.ndarray] | None,
        list[tuple[str, np.ndarray, np.ndarray]],
        list[tuple[str, np.ndarray, np.ndarray]],
    ]:
        if abs(vertical_scale - 1.0) < 1e-6:
            return (self._quote_template, self._arrow_templates, self._dots_templates)
        cache = getattr(self, "_scaled_templates", None)
        if cache is None:
            cache = {}
            self._scaled_templates = cache
        cached = cache.get(vertical_scale)
        if cached is not None:
            return cached
        quote = (
            self._scale_template_vertical(self._quote_template, vertical_scale)
            if self._quote_template is not None
            else None
        )
        arrows = [self._scale_template_vertical(item, vertical_scale) for item in self._arrow_templates]
        dots = [self._scale_template_vertical(item, vertical_scale) for item in self._dots_templates]
        scaled = (quote, arrows, dots)
        if len(cache) >= 8:
            cache.clear()
        cache[vertical_scale] = scaled
        return scaled

    @property
    def ready(self) -> bool:
        return bool(self._quote_template or self._arrow_templates or self._dots_templates)

    @staticmethod
    def _match_masked(crop: np.ndarray, bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
        if crop.shape[0] < bgr.shape[0] or crop.shape[1] < bgr.shape[1]:
            return (0.0, 0.0)
        sq_res = cv2.matchTemplate(crop, bgr, cv2.TM_SQDIFF_NORMED, mask=alpha)
        sq_score = 1.0 - float(cv2.minMaxLoc(sq_res)[0])
        cc_res = cv2.matchTemplate(crop, bgr, cv2.TM_CCOEFF_NORMED, mask=alpha)
        cc_res = np.nan_to_num(cc_res, nan=0.0, posinf=0.0, neginf=0.0)
        cc_score = float(cv2.minMaxLoc(cc_res)[1])
        return (sq_score, cc_score)

    def _match_bubble_quote(
        self,
        frame: np.ndarray,
        *,
        vertical_scale: float = 1.0,
    ) -> tuple[float, float] | None:
        quote_tpl, _, _ = self._templates_for_scale(vertical_scale)
        if quote_tpl is None:
            return None
        qx, qy, qw, qh = scale_bottom_anchored_roi(QUOTE_ROI, vertical_scale, pad_y=4)
        crop = frame[qy : qy + qh, qx : qx + qw]
        _, bgr, alpha = quote_tpl
        sq, cc = self._match_masked(crop, bgr, alpha)
        if sq >= QUOTE_SQ_THRESHOLD and cc >= QUOTE_CC_THRESHOLD:
            return (sq, cc)
        return None

    @staticmethod
    def _has_cream_bubble_body(frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
        x, y, w, h = scale_bottom_anchored_roi(BUBBLE_INTERIOR_ROI, vertical_scale)
        box = frame[y : y + h, x : x + w]
        b = box[:, :, 0].astype(np.int16)
        g = box[:, :, 1].astype(np.int16)
        r = box[:, :, 2].astype(np.int16)
        # Warm cream background (median BGR ~ [212, 234, 236]).
        cream = (
            (b >= 190) & (b <= 238)
            & (g >= 215) & (g <= 252)
            & (r >= 220) & (r <= 254)
            & (r >= b + 10)
        )
        if float(cream.mean()) < MIN_BUBBLE_CREAM_RATIO:
            return False
        # Accept any colored narration/dialogue text (dark brown, warm light brown,
        # green, cyan, gold) by measuring non-cream ink pixels inside the bubble.
        ink = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236)) > 35
        return float(ink.mean()) >= MIN_BUBBLE_TEXT_RATIO

    @staticmethod
    def _extract_pill_boxes(
        mask: np.ndarray,
        *,
        min_h: int,
        max_h: int,
        min_row_px: int = 32,
    ) -> list[tuple[int, int, int, int]]:
        """Extract capsule bounding boxes from a flat UI-color mask, splitting thin 3D-scenery bridges."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes: list[tuple[int, int, int, int]] = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w < 85:
                continue
            if min_h <= h <= max_h and area / float(w * h) >= 0.50:
                boxes.append((int(x), int(y), int(w), int(h)))
                continue
            if h > max_h or area / float(w * h) < 0.50:
                # Shaded 3D scenery (e.g. dark wall shadows behind shop options) can produce a
                # narrow vertical iso-contour ribbon bridging stacked pills or merging a pill into
                # the background. Prune narrow bridge rows inside this component and re-segment.
                comp = labels[y : y + h, x : x + w] == i
                thin_rows = comp.sum(axis=1) < min_row_px
                if not np.any(thin_rows):
                    continue
                pruned = comp.astype(np.uint8)
                pruned[thin_rows, :] = 0
                sub_count, _, sub_stats, _ = cv2.connectedComponentsWithStats(pruned)
                for j in range(1, sub_count):
                    sx, sy, sw, sh, sarea = sub_stats[j]
                    if sw >= 85 and min_h <= sh <= max_h and sarea / float(sw * sh) >= 0.50:
                        boxes.append((int(x + sx), int(y + sy), int(sw), int(sh)))
        return boxes

    @classmethod
    def _find_choice_pills(
        cls,
        frame: np.ndarray,
        *,
        vertical_scale: float = 1.0,
    ) -> list[tuple[int, int, int, int]]:
        """Detect right-side dialogue choice capsules (golden quest pills & charcoal normal pills).

        Golden quest pills (solid BGR ~ [106, 211, 244] with dark text) are prioritized
        ahead of charcoal normal pills (solid BGR ~ [42, 46, 53] with white text).
        """
        cx, cy, cw, ch = CHOICE_ROI
        roi = frame[cy : cy + ch, cx : cx + cw]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        min_h = max(20, int(round(30 * vertical_scale)))
        max_h = max(min_h + 10, int(round(96 * vertical_scale)))
        found: list[tuple[int, int, int, int, int]] = []

        # 1. Golden quest / task completion pills (e.g. "家具做好了！", "关于友邻服饰。").
        # Tight tolerance (±4 around flat UI fill [106, 211, 244]) keeps the capsule cleanly
        # separated from shaded yellow 3D scenery (like cottage doors) behind it.
        gold = ((np.abs(b - 106) <= 4) & (np.abs(g - 211) <= 4) & (np.abs(r - 244) <= 4)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(gold, min_h=min_h, max_h=max_h):
            patch = roi[y : y + h, x : x + w]
            dark = (patch[:, :, 0] < 120) & (patch[:, :, 1] < 120) & (patch[:, :, 2] < 130)
            if float(dark.mean()) >= 0.015:
                found.append((0, int(x + cx), int(y + cy), int(w), int(h)))

        # 2. Standard charcoal choice pills (1-line and 2-line).
        # Tight tolerance (±5 around flat UI fill [42, 46, 53]) plus thin-bridge pruning keeps
        # stacked choice pills cleanly separated from dark shaded 3D interiors (e.g. Glen's shop).
        charcoal = ((np.abs(b - 42) <= 5) & (np.abs(g - 46) <= 5) & (np.abs(r - 53) <= 5)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(charcoal, min_h=min_h, max_h=max_h):
            patch = roi[y : y + h, x : x + w]
            white = (patch[:, :, 0] > 190) & (patch[:, :, 1] > 190) & (patch[:, :, 2] > 190)
            if float(white.mean()) >= 0.015:
                found.append((1, int(x + cx), int(y + cy), int(w), int(h)))

        found.sort(key=lambda item: (item[0], item[2]))
        return [(x, y, w, h) for _, x, y, w, h in found]

    def _has_waiting_dots(self, frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
        """Detect the 3-dot waiting wave (`○ ○ ○`) that cannot be sped up with F.

        Uses both animation-invariant blob geometry (3 aligned dots inside the
        blank bottom-center strip of the bubble) and the `continue_dots.png` template.
        """
        bx, by, bw, bh = scale_bottom_anchored_roi((610, 666, 62, 22), vertical_scale, pad_y=3)
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0].astype(np.int16)
        g = crop[:, :, 1].astype(np.int16)
        r = crop[:, :, 2].astype(np.int16)
        diff = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236))
        min_dh = max(5, int(round(8 * vertical_scale)))
        max_dh = max(min_dh + 4, int(round(18 * vertical_scale)))
        min_area = max(24, int(round(50 * vertical_scale)))
        count, _, stats, _ = cv2.connectedComponentsWithStats((diff > 25).astype(np.uint8))
        dots = [
            (stats[i][0], stats[i][1], stats[i][2], stats[i][3])
            for i in range(1, count)
            if 8 <= stats[i][2] <= 18 and min_dh <= stats[i][3] <= max_dh and stats[i][4] >= min_area
        ]
        if len(dots) >= 3:
            ys = [d[1] for d in dots]
            if max(ys) - min(ys) <= 4:
                return True

        dx, dy, dw, dh = scale_bottom_anchored_roi(DOTS_ROI, vertical_scale, pad_y=4)
        dots_crop = frame[dy : dy + dh, dx : dx + dw]
        _, _, dots_templates = self._templates_for_scale(vertical_scale)
        for _, bgr, alpha in dots_templates:
            sq, cc = self._match_masked(dots_crop, bgr, alpha)
            if sq >= DOTS_SQ_THRESHOLD and cc >= DOTS_CC_THRESHOLD:
                return True
        return False

    def _interact_f_for_scale(self, vertical_scale: float) -> np.ndarray | None:
        tpl = getattr(self, "_interact_f_template", None)
        if tpl is None:
            return None
        if abs(vertical_scale - 1.0) < 1e-6:
            return tpl
        cache = getattr(self, "_scaled_interact_f", None)
        if cache is None:
            cache = {}
            self._scaled_interact_f = cache
        cached = cache.get(vertical_scale)
        if cached is not None:
            return cached
        th, tw = tpl.shape[:2]
        sh = max(2, int(round(th * vertical_scale)))
        if sh == th:
            return tpl
        interp = cv2.INTER_AREA if sh < th else cv2.INTER_LINEAR
        scaled = np.ascontiguousarray(cv2.resize(tpl, (tw, sh), interpolation=interp))
        if len(cache) >= 8:
            cache.clear()
        cache[vertical_scale] = scaled
        return scaled

    def _has_interact_f_prompt(self, frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
        """Return True when the overworld `[F]` interact prompt is already visible on screen.

        During the closing transition of a neighbor dialogue, the farewell bubble can linger
        for a few frames after overworld `[F] <NeighborName>` reappears inside `CHOICE_ROI`.
        Because world interact prompts never coexist with an active dialogue, suppressing
        detection prevents clicking `[F] <NeighborName>` as a fake choice pill or pressing `F`
        on the fading bubble and immediately re-entering the conversation.
        """
        tpl = self._interact_f_for_scale(vertical_scale)
        if tpl is None:
            return False
        fx, fy, fw, fh = INTERACT_F_ROI
        crop = frame[fy : fy + fh, fx : fx + fw]
        sq, cc, _, _ = _match_bgr(crop, tpl)
        return cc >= INTERACT_F_CC_THRESHOLD and sq >= INTERACT_F_SQ_THRESHOLD

    def detect(
        self,
        frame: np.ndarray | None,
        *,
        include_waiting: bool = False,
        vertical_scale: float | None = None,
    ) -> DialogueHit | None:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        v_scale = self._resolve_vertical_scale(vertical_scale)
        if not self._has_cream_bubble_body(frame, vertical_scale=v_scale):
            return None
        quote_scores = self._match_bubble_quote(frame, vertical_scale=v_scale)
        if self._quote_template is not None and quote_scores is None:
            return None
        if self._has_interact_f_prompt(frame, vertical_scale=v_scale):
            return None
        # Return choice pills first so Exploration can click or pause per user setting.
        pills = self._find_choice_pills(frame, vertical_scale=v_scale)
        if pills:
            return DialogueHit(
                "choice",
                f"choice_{len(pills)}",
                1.0,
                1.0,
                box=pills[0],
                choice_count=len(pills),
                choice_boxes=tuple(pills),
            )
        # Pause cleanly on the 3-dot waiting indicator (`○ ○ ○`).
        if self._has_waiting_dots(frame, vertical_scale=v_scale):
            if include_waiting:
                return DialogueHit("waiting", "continue_dots.png", 1.0, 1.0)
            return None

        ax, ay, aw, ah = scale_bottom_anchored_roi(ARROW_ROI, v_scale, pad_y=4)
        arrow_crop = frame[ay : ay + ah, ax : ax + aw]
        _, arrow_templates, _ = self._templates_for_scale(v_scale)
        best_arrow: DialogueHit | None = None
        for name, bgr, alpha in arrow_templates:
            sq, cc = self._match_masked(arrow_crop, bgr, alpha)
            if sq >= ARROW_SQ_THRESHOLD and cc >= ARROW_CC_THRESHOLD:
                hit = DialogueHit("teardrop", name, sq, cc)
                if best_arrow is None or (hit.cc_score, hit.sq_score) > (best_arrow.cc_score, best_arrow.sq_score):
                    best_arrow = hit
        if best_arrow is not None:
            return best_arrow

        # Confirmed dialogue bubble with text, no choice pills, and no 3-dot wait:
        # press advance key to speed up text reveal.
        if quote_scores is not None:
            return DialogueHit("typing", "bubble_quote.png", quote_scores[0], quote_scores[1])
        return None


def _match_bgr(crop: np.ndarray, tpl: np.ndarray) -> tuple[float, float, int, int]:
    if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
        return (0.0, 0.0, 0, 0)
    cc_map = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
    lx, ly = int(cc_loc[0]), int(cc_loc[1])
    patch = crop[ly : ly + tpl.shape[0], lx : lx + tpl.shape[1]]
    sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
    return (1.0 - sq_val, float(cc_val), lx, ly)
