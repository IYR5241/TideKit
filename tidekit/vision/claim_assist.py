"""HUD footprint badge recognition, collection and safe return to gameplay."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time as wall_time
import cv2
import numpy as np
from tidekit.core.runtime import RESOURCE
FOOTPRINTS_HEADER_ROI = (30, 15, 260, 75)
FOOTPRINTS_HEADER_KEYWORDS = ("足迹手册", "络米足迹", "常驻")
FOOTPRINTS_TOP_TABS_ROI = (25, 10, 425, 68)
FOOTPRINTS_DAILY_TAB_BADGE_ROI = (260, 0, 220, 68)
FOOTPRINTS_DAILY_HINT_ROI = (20, 175, 920, 115)
FOOTPRINTS_DAILY_ANIM_ROI = (40, 180, 1180, 460)
FOOTPRINTS_DAILY_REWARD_ROI = (860, 400, 400, 240)
FOOTPRINTS_HUD_ENTRY_ROI = (900, 0, 380, 100)
FOOTPRINTS_HUD_BADGE_ROI = (880, 0, 400, 44)
FOOTPRINTS_HUD_BADGE_THRESHOLD = 0.68
FOOTPRINTS_HUD_ENTRY_KEYWORDS = ("络米足迹", "足迹", "足跡", "Footprints", "Loomi")
FOOTPRINTS_HUD_FORBID_KEYWORDS = ("街市导览", "导览", "活动中心", "活动", "星海唤舟", "星湾", "星球建设", "背包")
FOOTPRINTS_HUD_MAIN_KEYWORDS = ("星湾", "络米足迹", "背包", "街市导览", "Footprints", "Backpack")
FOOTPRINTS_HUD_CLOSE_X_FALLBACK = (1222, 40)
FOOTPRINTS_SIDEBAR_ROI = (40, 68, 105, 632)
FOOTPRINTS_CARDS_ROI = (140, 100, 1030, 610)
FOOTPRINTS_JUMP_UP_ROI = (1135, 145, 115, 105)
FOOTPRINTS_JUMP_UP_PT = (1191, 191)
FOOTPRINTS_JUMP_DOWN_ROI = (1135, 590, 115, 115)
FOOTPRINTS_JUMP_DOWN_PT = (1191, 650)
FOOTPRINTS_SCROLL_PT = (640, 380)
FOOTPRINTS_SCROLL_WHEEL_DELTA = -120
FOOTPRINTS_SCROLL_WHEEL_STEPS = 4
FOOTPRINTS_SCROLL_START = (640, 540)
FOOTPRINTS_SCROLL_END = (640, 240)
FOOTPRINTS_SCROLL_DURATION_MS = 160
FOOTPRINTS_SCROLL_END_HOLD_MS = 300
FOOTPRINTS_SCROLL_POST_DELAY = 0.25
REWARD_POPUP_PROMPT_KEYWORDS = ("点击屏幕继续", "点击空白处继续", "点击任意位置继续", "点击继续")
REWARD_POPUP_TITLE_KEYWORDS = ("获得物品", "恭喜获得")
REWARD_POPUP_PROMPT_ROI = (420, 560, 440, 150)
REWARD_POPUP_TITLE_ROI = (480, 110, 320, 95)
_ORANGE_BADGE_LOWER = np.array([2, 130, 160], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)
_ORANGE_JUMP_LOWER = np.array([3, 150, 180], dtype=np.uint8)
_ORANGE_JUMP_UPPER = np.array([16, 255, 255], dtype=np.uint8)


def find_gift_badges_roi(
    frame: np.ndarray | None,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float = 0.76,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Detect deduplicated orange gift badges inside `roi`."""
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    # Fast half-res orange pre-filter: a 20x20 gift badge has ~203 orange px (~50 at 0.5x).
    half = crop[::2, ::2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    if int(cv2.countNonZero(cv2.inRange(hsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER))) < 14:
        return []
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    if ys.size == 0:
        return []
    raw_hits = sorted(
        ((float(res[y, x]), rx + int(x) + tw // 2, ry + int(y) + th // 2) for y, x in zip(ys, xs)),
        reverse=True,
    )
    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    if prioritize_sub_x is not None:
        deduped.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def has_orange_jump_btn(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> bool:
    """Detect the floating orange gift jump arrow on the right edge of 足迹手册."""
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _ORANGE_JUMP_LOWER, _ORANGE_JUMP_UPPER)
    return int(cv2.countNonZero(mask)) >= 220


def frame_changed(prev: np.ndarray | None, curr: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


class CollectionAssistVision:
    """Cached zero-OCR pre-screen for 足迹手册."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "ui"):
        self._image_root = image_root
        self._badge_tpl = self._load_bgr("gift_badge.png")

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._badge_tpl is not None

    @property
    def badge_template(self) -> np.ndarray | None:
        return self._badge_tpl


def has_reward_popup(runtime, frame: np.ndarray | None, *, include_title: bool = True) -> bool:
    """Detect modal reward overlays strictly in centered prompt/title zones."""
    if frame is None:
        return False
    if runtime.find_text(REWARD_POPUP_PROMPT_KEYWORDS, roi=REWARD_POPUP_PROMPT_ROI, frame=frame) is not None:
        return True
    if include_title and runtime.find_text(REWARD_POPUP_TITLE_KEYWORDS, roi=REWARD_POPUP_TITLE_ROI, frame=frame) is not None:
        return True
    return False


def dismiss_reward_popup(
    runtime,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss reward overlays until the underlying screen anchor reappears."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame, include_title=False):
            clk(640, 675, 0.55)
            dismissed = True
            continue
        if runtime.find_text(screen_anchor, roi=anchor_roi, frame=frame) is not None:
            return dismissed
        clk(640, 675, 0.55)
        dismissed = True
    return dismissed


def wait_daily_orbit_badge(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    max_wait: float = 4.5,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[np.ndarray | None, list[tuple[int, int]]]:
    """Wait for unread-distance and orbit fill animations on 「每日」 to settle and yield the reward badge."""
    cap = capture_fn or runtime.capture
    slp = sleep_fn or (lambda s: (runtime.sleep(s), True)[1])
    now = now_fn or wall_time.monotonic
    stopped = is_stopped or (lambda: runtime.stopped)

    deadline = now() + max_wait
    prev_frame: np.ndarray | None = None
    quiet_polls = 0
    frame = cap()
    while not stopped() and frame is not None:
        badges = find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if badges:
            return (frame, badges)
        tab_has_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        animating = prev_frame is None or frame_changed(prev_frame, frame, FOOTPRINTS_DAILY_ANIM_ROI)
        if tab_has_badge or animating:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 2:
                return (frame, [])
        if now() >= deadline:
            if tab_has_badge:
                runtime.log("「每日」页签显示待领角标，但未在等待时间内检测到右侧奖励气泡角标。", detail=True)
            return (frame, [])
        prev_frame = frame
        if slp(0.35) is False:
            return (frame, [])
        frame = cap()
    return (frame, [])


def claim_footprints_daily_orbit(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    only_if_badged: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Switch to 「每日」 tab (when unlocked) and claim all ready orbit reward bubbles."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    frame = cap()
    if frame is None:
        return 0
    daily_tab = runtime.find_text("每日", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
    if daily_tab is None:
        return 0

    on_daily = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if only_if_badged and not on_daily:
        has_tab_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        if not has_tab_badge:
            return 0

    if not on_daily:
        x, y, w, h = daily_tab.box
        clk(x + w // 2, y + h // 2, 0.75)

    claimed_daily = 0
    stall_count = 0
    for round_idx in range(15):
        if stopped():
            break
        wait_sec = 4.8 if round_idx == 0 else 2.4
        frame, badges = wait_daily_orbit_badge(
            runtime,
            badge_tpl,
            max_wait=wait_sec,
            capture_fn=cap,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )
        if frame is None or not badges:
            break
        bx, by = badges[0]
        click_x = max(860, bx - 44)
        click_y = min(680, by + 36)
        clk(click_x, click_y, 0.8)
        dismissed = dismiss_reward_popup(
            runtime,
            FOOTPRINTS_HEADER_KEYWORDS,
            FOOTPRINTS_HEADER_ROI,
            capture_fn=cap,
            click_fn=clk,
            is_stopped=stopped,
        )
        after_frame = cap()
        if after_frame is None:
            break
        after_badges = find_gift_badges_roi(after_frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if dismissed or not after_badges or frame_changed(frame, after_frame, FOOTPRINTS_DAILY_REWARD_ROI):
            claimed_daily += 1
            stall_count = 0
        else:
            stall_count += 1
            if stall_count >= 2:
                break
    return claimed_daily


def claim_footprints_current_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """Claim permanent milestones and daily orbit rewards on an already-open 足迹手册 page.

    In `resident_mode=True`:
    - If the user is on 「每日」, claims daily orbit rewards first without forcing a switch away
      unless permanent badges also exist.
    - Stops immediately if the user leaves 足迹手册.
    - Never closes the page when done.
    """
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed_perm = 0
    claimed_daily = 0

    frame = cap()
    if frame is None:
        return (0, 0)
    on_daily_initially = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if on_daily_initially:
        if resident_mode:
            claimed_daily += claim_footprints_daily_orbit(
                runtime,
                badge_tpl,
                only_if_badged=False,
                capture_fn=cap,
                click_fn=clk,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                is_stopped=stopped,
            )
            return (claimed_perm, claimed_daily)
        perm_tab = runtime.find_text("常驻", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
        if perm_tab is not None:
            x, y, w, h = perm_tab.box
            clk(x + w // 2, y + h // 2, 0.7)

    consecutive_jumps = 0
    scroll_steps = 0
    just_scrolled = False
    last_jump_frame: np.ndarray | None = None
    last_scroll_frame: np.ndarray | None = None
    tried_badges: list[tuple[int, int]] = []

    for _ in range(max_rounds):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if resident_mode and runtime.find_text(
            FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame
        ) is None:
            if has_reward_popup(runtime, frame):
                dismiss_reward_popup(
                    runtime,
                    FOOTPRINTS_HEADER_KEYWORDS,
                    FOOTPRINTS_HEADER_ROI,
                    capture_fn=cap,
                    click_fn=clk,
                    is_stopped=stopped,
                )
                continue
            break

        # 1. Claim all visible golden 领取 cards first.
        hit = runtime.find_text("领取", roi=FOOTPRINTS_CARDS_ROI, frame=frame, exact=True)
        if hit is not None:
            x, y, w, h = hit.box
            clk(x + w // 2, y + h // 2, 0.75)
            dismiss_reward_popup(
                runtime,
                FOOTPRINTS_HEADER_KEYWORDS,
                FOOTPRINTS_HEADER_ROI,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
            claimed_perm += 1
            consecutive_jumps = 0
            scroll_steps = 0
            just_scrolled = False
            last_jump_frame = None
            last_scroll_frame = None
            tried_badges.clear()
            continue

        # 2. Primary navigation: click right-side floating orange gift jump button (up or down).
        has_up = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI)
        has_down = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_DOWN_ROI)
        jump_stalled = last_jump_frame is not None and not frame_changed(
            last_jump_frame, frame, FOOTPRINTS_CARDS_ROI
        )
        if (has_up or has_down) and consecutive_jumps < 5 and not jump_stalled:
            if just_scrolled and has_up:
                pt = FOOTPRINTS_JUMP_UP_PT
            elif has_down:
                pt = FOOTPRINTS_JUMP_DOWN_PT
            else:
                pt = FOOTPRINTS_JUMP_UP_PT
            last_jump_frame = frame
            clk(pt[0], pt[1], 0.75)
            consecutive_jumps += 1
            just_scrolled = False
            scroll_steps = 0
            last_scroll_frame = None
            continue

        badges = find_gift_badges_roi(
            frame, badge_tpl, FOOTPRINTS_SIDEBAR_ROI, threshold=0.78, prioritize_sub_x=102
        )
        if not badges and not (has_up or has_down):
            break

        # 3. Prefer instant zero-inertia mouse wheel scroll over the cards viewport;
        #    fall back to fast ease-out drag + end-hold only if wheel scroll is unavailable.
        can_scroll = scroll_steps < 5 and frame_changed(last_scroll_frame, frame, FOOTPRINTS_CARDS_ROI)
        if can_scroll:
            last_scroll_frame = frame
            scrolled = False
            if scr is not None:
                scrolled = bool(
                    scr(
                        FOOTPRINTS_SCROLL_PT[0],
                        FOOTPRINTS_SCROLL_PT[1],
                        FOOTPRINTS_SCROLL_WHEEL_DELTA,
                        FOOTPRINTS_SCROLL_WHEEL_STEPS,
                        FOOTPRINTS_SCROLL_POST_DELAY,
                    )
                )
            if not scrolled:
                swp(
                    FOOTPRINTS_SCROLL_START[0],
                    FOOTPRINTS_SCROLL_START[1],
                    FOOTPRINTS_SCROLL_END[0],
                    FOOTPRINTS_SCROLL_END[1],
                    FOOTPRINTS_SCROLL_DURATION_MS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            scroll_steps += 1
            just_scrolled = True
            last_jump_frame = None
            continue

        # 4. Fallback: switch to the next sidebar category/sub-category carrying an orange gift badge.
        next_badge: tuple[int, int] | None = None
        for cand in badges:
            if all(abs(cand[0] - tb[0]) > 14 or abs(cand[1] - tb[1]) > 14 for tb in tried_badges):
                next_badge = cand
                break
        if next_badge is None:
            break

        bx, by = next_badge
        tried_badges.append((bx, by))
        consecutive_jumps = 0
        scroll_steps = 0
        just_scrolled = False
        last_jump_frame = None
        last_scroll_frame = None
        target_x = max(30, bx - 32)
        target_y = min(690, by + 20)
        clk(target_x, target_y, 0.75)

    if not stopped():
        claimed_daily += claim_footprints_daily_orbit(
            runtime,
            badge_tpl,
            only_if_badged=resident_mode,
            capture_fn=cap,
            click_fn=clk,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )

    return (claimed_perm, claimed_daily)


@dataclass
class HudFootprintsClaimState:
    """Mutable per-session state & anti-loop cooldown for HUD-triggered Footprints auto-claim."""

    cooldown_until: float = 0.0
    attempts: int = 0
    total_claimed_perm: int = 0
    total_claimed_daily: int = 0

    @property
    def total_claimed(self) -> int:
        return self.total_claimed_perm + self.total_claimed_daily


@dataclass(frozen=True)
class HudFootprintsClaimResult:
    """Outcome of a single `maybe_claim_hud_footprints` check/execution."""

    triggered: bool = False
    claimed_perm: int = 0
    claimed_daily: int = 0
    returned_to_hud: bool = True
    reason: str = ""

    @property
    def total_claimed(self) -> int:
        return self.claimed_perm + self.claimed_daily


def _right_anchored_roi(frame: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Anchor a 1280x720 right-edge ROI to the live frame's right edge (supports 16:9 / 16:10 / 21:9)."""
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = roi
    right_margin = max(0, 1280 - (rx + rw))
    nx = max(0, fw - right_margin - rw)
    nw = min(rw, fw - nx)
    nh = min(rh, max(0, fh - ry))
    return (nx, ry, nw, nh)


def find_hud_footprints_badge(
    runtime,
    frame: np.ndarray | None,
    badge_tpl: np.ndarray | None,
    *,
    threshold: float = FOOTPRINTS_HUD_BADGE_THRESHOLD,
) -> tuple[int, int] | None:
    """Detect a claimable orange gift badge specifically on the top-right 「络米足迹」 HUD button.

    Two-stage detection:
    1. Zero-OCR fast path: scan only the narrow top-right HUD badge strip (`y=0..44`) for
       `gift_badge.png`. Returns `None` in <1ms with zero OCR whenever no gift badge is shown.
    2. Label verification: only when a gift badge is found, OCR the tight label region directly
       beneath that badge to confirm it belongs to 「络米足迹」 (works regardless of whether
       「星球建设」 shifted the slot left, and strictly rejects 「活动中心」 or Bazaar 「街市导览」).

    Returns the safe button click center `(cx, cy)` when confirmed, else `None`.
    """
    if frame is None or badge_tpl is None or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 90 or fw < 420:
        return None
    badge_roi = _right_anchored_roi(frame, FOOTPRINTS_HUD_BADGE_ROI)
    badges = find_gift_badges_roi(frame, badge_tpl, badge_roi, threshold=threshold)
    if not badges:
        return None

    for bx, by in badges:
        lx = max(0, bx - 60)
        ly = max(0, by + 24)
        lw = min(76, fw - lx)
        lh = min(44, fh - ly)
        if lw < 24 or lh < 16:
            continue
        hit = runtime.find_text(FOOTPRINTS_HUD_ENTRY_KEYWORDS, roi=(lx, ly, lw, lh), frame=frame)
        if hit is None:
            continue
        matched_text = str(getattr(hit, "text", "") or "")
        if any(bad in matched_text for bad in FOOTPRINTS_HUD_FORBID_KEYWORDS):
            continue
        click_x = max(20, min(fw - 20, bx - 24))
        click_y = max(20, min(fh - 20, by + 22))
        return (click_x, click_y)
    return None


def _is_footprints_main_hud(runtime, frame: np.ndarray | None) -> bool:
    if frame is None or frame.ndim != 3:
        return False
    if runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None:
        return False
    hud_roi = _right_anchored_roi(frame, FOOTPRINTS_HUD_ENTRY_ROI)
    return runtime.find_text(FOOTPRINTS_HUD_MAIN_KEYWORDS, roi=hud_roi, frame=frame) is not None


def _close_footprints_to_main_hud(runtime) -> bool:
    """Close 足迹手册 (and any trailing reward popup) and confirm return to main HUD."""
    for attempt in range(5):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if frame is None:
            return False
        if has_reward_popup(runtime, frame):
            runtime.click(640, 675, post_delay=0.55)
            continue
        if _is_footprints_main_hud(runtime, frame):
            return True
        if attempt < 3:
            runtime.press_key(27, post_delay=0.65)
        else:
            fh, fw = frame.shape[:2]
            cx = max(20, fw - (1280 - FOOTPRINTS_HUD_CLOSE_X_FALLBACK[0]))
            runtime.click(cx, FOOTPRINTS_HUD_CLOSE_X_FALLBACK[1], post_delay=0.7)
    return _is_footprints_main_hud(runtime, runtime.capture())


def maybe_claim_hud_footprints(
    runtime,
    frame: np.ndarray | None,
    vision: CollectionAssistVision | None,
    state: HudFootprintsClaimState,
    *,
    adapter=None,
    now_fn: Callable[[], float] = wall_time.monotonic,
    after_claim_cooldown_s: float = 25.0,
    zero_claim_cooldown_s: float = 300.0,
    open_fail_cooldown_s: float = 180.0,
) -> HudFootprintsClaimResult:
    """Check the top-right HUD for a claimable 「络米足迹」 badge and claim rewards at a safe idle boundary.

    Designed for auto-fishing idle checkpoints (after finishing a catch and dismissing popups):
    - Zero OCR cost when no gift badge is present in the top-right HUD.
    - Respects anti-loop cooldowns after claiming, 0-claim checks, or failed opens.
    - Reuses `claim_footprints_current_page` (permanent milestones + daily orbit rewards) and
      closes cleanly back to the main HUD before returning.
    """
    if runtime.stopped or vision is None or not vision.ready or frame is None:
        return HudFootprintsClaimResult(triggered=False, reason="not_ready")

    now = float(now_fn())
    if now < state.cooldown_until:
        return HudFootprintsClaimResult(triggered=False, reason="cooldown")

    entry_pt = find_hud_footprints_badge(runtime, frame, vision.badge_template)
    if entry_pt is None:
        return HudFootprintsClaimResult(triggered=False, reason="no_badge")

    if adapter is not None:
        try:
            adapter.release()
        except Exception:
            pass

    state.attempts += 1
    opened = False
    use_bg = bool(getattr(runtime, "_use_background_input", lambda: False)())
    if not use_bg:
        runtime.press_key(ord("L"), post_delay=0.9)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0)
            is not None
        )
    if not opened and not runtime.stopped:
        runtime.click(entry_pt[0], entry_pt[1], post_delay=1.0)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
            is not None
        )

    if not opened:
        returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False
        state.cooldown_until = float(now_fn()) + open_fail_cooldown_s
        runtime.log("检测到右上角「络米足迹」角标但未能打开界面，已跳过并暂缓检测。", detail=True)
        return HudFootprintsClaimResult(
            triggered=True,
            returned_to_hud=returned,
            reason="open_failed",
        )

    claimed_perm, claimed_daily = claim_footprints_current_page(
        runtime,
        vision.badge_template,
        resident_mode=False,
    )
    returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False

    total = claimed_perm + claimed_daily
    state.total_claimed_perm += claimed_perm
    state.total_claimed_daily += claimed_daily

    if total > 0:
        state.cooldown_until = float(now_fn()) + after_claim_cooldown_s
        if claimed_daily > 0:
            runtime.log(
                f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项（常驻 {claimed_perm}，每日 {claimed_daily}），继续钓鱼。"
            )
        else:
            runtime.log(f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项奖励，继续钓鱼。")
        return HudFootprintsClaimResult(
            triggered=True,
            claimed_perm=claimed_perm,
            claimed_daily=claimed_daily,
            returned_to_hud=returned,
            reason="claimed",
        )

    state.cooldown_until = float(now_fn()) + zero_claim_cooldown_s
    runtime.log("打开「络米足迹」后未检测到可领奖励，5 分钟内暂停重复检测。", detail=True)
    return HudFootprintsClaimResult(
        triggered=True,
        claimed_perm=0,
        claimed_daily=0,
        returned_to_hud=returned,
        reason="nothing_claimed",
    )
