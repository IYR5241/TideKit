"""Smart game-entry helper for 《星布谷地》(Petit Planet) running inside Child Session.

Handles the full daily first-login flow from title screen into the unblocked 3D world:
1. Title screen (`• 开始游戏 •` -> `• 进入游戏 •`) with OCR + fallback coordinates.
2. Hot-update / confirmation / reconnect dialogs (never clicks login/password/SMS/purchase/quit).
3. Daily first-login summary cutscene & dialogue (`每日小结`剧情):
   - Detects top-right `[Esc] 跳过 ⏭` / OCR `跳过` (and skip confirmation dialogs).
   - Uses TideKit's own `DialogueDetector` (`bubble_quote.png`, `continue_cream.png`,
     `continue_gold.png`, `continue_dots.png`, dialogue choice pills) + OCR to advance dialogue
     continuously even during animated scenes.
4. Monthly Pass / Season Pass daily claim screens (`月卡` / `季卡` / `每日福利` / `获得物品`):
   - Uses local zero-dependency PaddleOCR (`ort_ctypes` + `resource/model/ocr/{det,rec}.onnx`)
     + `EntryOverlay.detect_reward` + `resource/image/ui/close_x.png`.
   - Strictly forbids clicking purchase/top-up/renew/quit buttons (`购买`/`续费`/`充值`/`支付`/`退出游戏`).
5. New-season / feature forced spotlight tutorials (e.g. `沐雪季开启了，按 F1 打开沐雪季`):
   - Rejects dimmed spotlight overlays as NOT playable HUD.
   - Parses `按 <KEY> 打开...`, presses the required key once, then dismisses the opened panel via `close_x` / `Esc`.
6. Confirms bright, unblocked playable 3D world HUD (`is_idle_hud` + non-dimmed HUD brightness)
   for 2 consecutive frames before returning `RESULT|ENTERED_GAME|clicks=...`.

Prints machine-readable status lines to stdout for `SessionAgent` / `MainForm`:
  PROGRESS|CLICK=1
  PROGRESS|STAGE=DAILY_STORY
  PROGRESS|STAGE=CLAIM_PASS
  PROGRESS|STAGE=TUTORIAL_GUIDE
  RESULT|ALREADY_IN_GAME
  RESULT|ENTERED_GAME|clicks=N
  RESULT|TIMEOUT|clicks=N
  RESULT|CANCELLED
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

# Resolve suite root & import shared vision/ORT modules
SCRIPT_DIR = Path(__file__).resolve().parent
MAA_ROOT = SCRIPT_DIR.parent
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from tidekit.vision.entry_overlay import EntryOverlay
from tidekit.vision.dialogue import DialogueDetector
from tidekit.vision.fishing_vision import (
    BLOCKING_DISMISS_ALT_POINTS,
    BLOCKING_DISMISS_POINT,
    BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS,
    BLOCKING_OVERLAY_FORBID_KEYWORDS,
    BLOCKING_OVERLAY_PROMPT_KEYWORDS,
    BLOCKING_OVERLAY_TITLE_KEYWORDS,
    FRIEND_SUMMARY_CLOSE_POINT,
    FRIEND_SUMMARY_KEYWORDS,
    FishingVision,
    is_idle_hud,
)
from tidekit.vision.ort_ctypes import create_ort_session

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
SW_RESTORE = 9

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_KEYUP = 0x0002

VK_MAP: dict[str, int] = {
    "TAB": 0x09,
    "RETURN": 0x0D,
    "ENTER": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "SPACE": 0x20,
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
}
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    VK_MAP[_ch] = ord(_ch)

# Normalized 1280x720 ROIs
TITLE_BTN_ROI = (420, 520, 440, 145)
TOP_RIGHT_SKIP_ROI = (930, 0, 350, 125)
TOP_TUTORIAL_ROI = (220, 0, 840, 165)
CENTER_DIALOG_ROI = (260, 140, 760, 430)
BOTTOM_PROMPT_ROI = (220, 495, 840, 220)
TOP_RIGHT_HUD_ROI = (750, 0, 530, 95)
TAB_HUD_ROI = (1165, 520, 110, 130)
CLOSE_X_SEARCH_ROI = (820, 0, 460, 260)

START_KEYWORDS = ("开始游戏",)
ENTER_KEYWORDS = ("进入游戏", "点击进入")
LOGIN_MODAL_KEYWORDS = ("验证码", "密码登录", "扫码登录", "手机登录", "账号登录")
UPDATE_KEYWORDS = ("发现新版本", "资源更新", "需要更新", "下载更新", "更新资源", "重新启动", "重启游戏", "需要重启")
SAFE_CONFIRM_KEYWORDS = ("确认", "确定", "立即更新", "开始下载", "重启", "知道了", "我知道了", "收下", "好的")
SKIP_TEXT_KEYWORDS = ("跳过剧情", "长按跳过", "跳过")
DAILY_STORY_KEYWORDS = (
    "每日小结",
    "今日小结",
    "昨日小结",
    "星日小结",
    "每日播报",
    "昨日收获",
    "新的一天",
    "今日天气",
    "星屿日报",
    "岛屿小结",
)
PASS_CLAIM_BUTTON_KEYWORDS = (
    "一键领取",
    "全部领取",
    "领取今日奖励",
    "领取每日福利",
    "领取奖励",
    "点击领取",
    "立即领取",
    "领取",
)
PASS_SCREEN_KEYWORDS = (
    *BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS,
    *BLOCKING_OVERLAY_TITLE_KEYWORDS,
    "季卡",
    "月卡",
    "星海祝福",
    "星海纪行",
    "沐雪季",
    "赛季奖励",
    "每日签到",
    "签到奖励",
    "登录奖励",
    "今日福利",
    "福利领取",
)
CONTINUE_DISMISS_KEYWORDS = (
    *BLOCKING_OVERLAY_PROMPT_KEYWORDS,
    "点击空白处关闭",
    "点击任意处关闭",
    "点击任意位置关闭",
    "点击屏幕关闭",
    "点击关闭",
    "点击任意处",
    "点击空白处",
    "点击屏幕继续",
    "点击继续",
    "下一步",
)
FORBIDDEN_CLICK_KEYWORDS = (
    *BLOCKING_OVERLAY_FORBID_KEYWORDS,
    "立即购买",
    "立即充值",
    "解锁高级",
    "立即前往",
    "前往商城",
    "¥",
    "￥",
)

_TUTORIAL_KEY_RE = re.compile(
    r"按\s*[\[\(【「]?\s*(F1[0-2]|F[1-9]|Tab|Esc|Space|[A-Z])\s*[\]\)】」]?\s*(?:键)?\s*(?:打开|查看|进入|开启|使用|切换)",
    re.IGNORECASE,
)


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


@dataclass(frozen=True)
class OcrHit:
    text: str
    box: tuple[int, int, int, int]  # (x, y, w, h) in 1280x720
    score: float

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


@dataclass(frozen=True)
class ActionDecision:
    stage: str
    action: str  # "ready", "wait", "click", "key", "hold_key", "key_then_esc", "need_login"
    point: tuple[int, int] | None = None
    key: str | None = None
    reason: str = ""
    cooldown_s: float = 1.0
    is_title_click: int = 0  # 1 = start, 2 = enter


class LocalPaddleOcr:
    """Zero-dependency local PaddleOCR via TideKit's bundled `onnxruntime_maa.dll`."""

    def __init__(self, ocr_dir: Path) -> None:
        self._det = None
        self._rec = None
        self._keys: list[str] = []
        self.ready = False
        try:
            det_p = ocr_dir / "det.onnx"
            rec_p = ocr_dir / "rec.onnx"
            keys_p = ocr_dir / "keys.txt"
            if det_p.is_file() and rec_p.is_file() and keys_p.is_file():
                self._det = create_ort_session(det_p.read_bytes(), intra_op_threads=2)
                self._rec = create_ort_session(rec_p.read_bytes(), intra_op_threads=2)
                self._keys = keys_p.read_text(encoding="utf-8").splitlines()
                self.ready = self._det is not None and self._rec is not None and len(self._keys) > 100
        except Exception:
            self.ready = False

    def close(self) -> None:
        for s in (self._det, self._rec):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        self._det = None
        self._rec = None
        self.ready = False

    def ocr(self, bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> list[OcrHit]:
        if not self.ready or self._det is None or self._rec is None or bgr is None:
            return []
        fh, fw = bgr.shape[:2]
        if roi is not None:
            x0 = max(0, min(fw - 1, roi[0]))
            y0 = max(0, min(fh - 1, roi[1]))
            x1 = max(x0 + 1, min(fw, roi[0] + roi[2]))
            y1 = max(y0 + 1, min(fh, roi[1] + roi[3]))
            crop = bgr[y0:y1, x0:x1]
        else:
            x0, y0 = 0, 0
            crop = bgr
        h, w = crop.shape[:2]
        if h < 12 or w < 12:
            return []

        nh = max(32, ((h + 31) // 32) * 32)
        nw = max(32, ((w + 31) // 32) * 32)
        pad = np.zeros((nh, nw, 3), dtype=np.uint8)
        pad[:h, :w] = crop
        inp = pad.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = (inp[:, :, ::-1] - mean) / std
        inp = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, :, :, :])

        prob = self._det.run(inp)[0, 0, :h, :w]
        mask = (prob > 0.30).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        hits: list[OcrHit] = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 8:
                continue
            pad_x = max(4, int(bh * 0.40))
            pad_y = max(3, int(bh * 0.30))
            cx1 = max(0, bx - pad_x)
            cy1 = max(0, by - pad_y)
            cx2 = min(w, bx + bw + pad_x)
            cy2 = min(h, by + bh + pad_y)
            box_img = crop[cy1:cy2, cx1:cx2]
            if box_img.size == 0:
                continue

            rec_h = 48
            rec_w = max(16, min(640, int(round(box_img.shape[1] * (rec_h / float(box_img.shape[0]))))))
            rs = cv2.resize(box_img, (rec_w, rec_h), interpolation=cv2.INTER_LINEAR)
            rinp = (rs.astype(np.float32) / 255.0 - 0.5) / 0.5
            rinp = np.ascontiguousarray(rinp.transpose(2, 0, 1)[None, :, :, :])
            logits = self._rec.run(rinp)[0]
            idxs = np.argmax(logits, axis=1)
            probs = np.max(logits, axis=1)

            chars: list[str] = []
            scores: list[float] = []
            prev = -1
            nkeys = len(self._keys)
            for idx_c, sc in zip(idxs, probs):
                ic = int(idx_c)
                if ic != 0 and ic != prev:
                    ki = ic - 1
                    if 0 <= ki < nkeys:
                        chars.append(self._keys[ki])
                        scores.append(float(sc))
                prev = ic
            text = "".join(chars).strip()
            if text and scores:
                avg_sc = sum(scores) / len(scores)
                if avg_sc >= 0.55:
                    hits.append(OcrHit(text=text, box=(x0 + cx1, y0 + cy1, cx2 - cx1, cy2 - cy1), score=avg_sc))
        return hits


class EntryVisionContext:
    """Bundles FishingVision, DialogueDetector, EntryOverlay, close_x template, and LocalPaddleOcr."""

    def __init__(self, maa_root: Path | None = None, enable_ocr: bool = True) -> None:
        root = maa_root or MAA_ROOT
        self.fishing = FishingVision(root / "resource" / "image" / "fishing")
        self.dialogue = DialogueDetector(root / "resource" / "image" / "dialogue")
        self.overlay = EntryOverlay(root / "resource" / "image" / "entry")
        self.ocr = LocalPaddleOcr(root / "resource" / "model" / "ocr") if enable_ocr else None
        self._close_x: np.ndarray | None = None
        close_path = root / "resource" / "image" / "ui" / "close_x.png"
        if close_path.is_file():
            raw = cv2.imdecode(np.fromfile(str(close_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None and raw.ndim == 3:
                self._close_x = np.ascontiguousarray(raw)

    def close(self) -> None:
        if self.ocr is not None:
            self.ocr.close()

    def find_close_x(self, frame: np.ndarray, roi: tuple[int, int, int, int] = CLOSE_X_SEARCH_ROI) -> tuple[int, int] | None:
        if self._close_x is None or frame is None or frame.ndim != 3:
            return None
        x0, y0, rw, rh = roi
        fh, fw = frame.shape[:2]
        if y0 + rh > fh or x0 + rw > fw:
            return None
        crop = frame[y0 : y0 + rh, x0 : x0 + rw]
        th, tw = self._close_x.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return None
        res = cv2.matchTemplate(crop, self._close_x, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) >= 0.80:
            return (x0 + int(max_loc[0]) + tw // 2, y0 + int(max_loc[1]) + th // 2)
        return None


def _log(msg: str) -> None:
    try:
        log_dir = MAA_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with (log_dir / "auto_enter_game.log").open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _set_dpi_aware() -> None:
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def find_game_hwnd() -> int:
    found: list[int] = []
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @cb_type
    def _enum(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(128)
        title = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 128)
        user32.GetWindowTextW(hwnd, title, 256)
        c = cls.value
        t = title.value.strip()
        if c in ("UnityWndClass", "UnrealWindow") and t in ("星布谷地", "Petit Planet"):
            rc = RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(rc)):
                if (rc.right - rc.left) >= 640 and (rc.bottom - rc.top) >= 360:
                    found.append(int(hwnd))
                    return False
        return True

    user32.EnumWindows(_enum, 0)
    return found[0] if found else 0


def dismiss_shell_popup_menus() -> None:
    """Close any stray Windows Explorer right-click menu (#32768) that could cover the title button."""
    menus: list[int] = []
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @cb_type
    def _enum(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            cls = ctypes.create_unicode_buffer(32)
            user32.GetClassNameW(hwnd, cls, 32)
            if cls.value == "#32768":
                menus.append(int(hwnd))
        return True

    user32.EnumWindows(_enum, 0)
    for mh in menus:
        try:
            user32.PostMessageW(mh, 0x001F, 0, 0)  # WM_CANCELMODE
            user32.PostMessageW(mh, 0x0010, 0, 0)  # WM_CLOSE
        except Exception:
            pass


def focus_hwnd(hwnd: int) -> None:
    if not hwnd or not user32.IsWindow(hwnd):
        return
    dismiss_shell_popup_menus()
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    tgt_tid = user32.GetWindowThreadProcessId(hwnd, None)
    att_fg = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
    att_tgt = bool(tgt_tid and tgt_tid != cur_tid and tgt_tid != fg_tid and user32.AttachThreadInput(cur_tid, tgt_tid, True))
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if att_tgt:
            user32.AttachThreadInput(cur_tid, tgt_tid, False)
        if att_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def get_client_screen_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rc = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    w = rc.right - rc.left
    h = rc.bottom - rc.top
    if w < 640 or h < 360:
        return None
    pt = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y), int(w), int(h))


def capture_client_bgr(hwnd: int) -> np.ndarray | None:
    rect = get_client_screen_rect(hwnd)
    if rect is None:
        return None
    sx, sy, cw, ch = rect

    hdc_screen = user32.GetDC(0)
    if not hdc_screen:
        return None
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, cw, ch)
    old = gdi32.SelectObject(hdc_mem, hbmp)
    try:
        ok = gdi32.BitBlt(hdc_mem, 0, 0, cw, ch, hdc_screen, sx, sy, SRCCOPY)
        if not ok:
            return None
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = cw
        bmi.bmiHeader.biHeight = -ch
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        buf = (ctypes.c_ubyte * (cw * ch * 4))()
        lines = gdi32.GetDIBits(hdc_mem, hbmp, 0, ch, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        if lines <= 0:
            return None
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((ch, cw, 4))
        bgr = np.ascontiguousarray(arr[:, :, :3])
    finally:
        gdi32.SelectObject(hdc_mem, old)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)

    if cw != 1280 or ch != 720:
        bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    return bgr


def click_game_xy(hwnd: int, x1280: int, y720: int) -> bool:
    focus_hwnd(hwnd)
    time.sleep(0.10)
    rect = get_client_screen_rect(hwnd)
    if rect is None:
        return False
    sx, sy, cw, ch = rect
    tx = sx + int(round(cw * (x1280 / 1280.0)))
    ty = sy + int(round(ch * (y720 / 720.0)))
    user32.SetCursorPos(tx, ty)
    time.sleep(0.06)

    down = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(dwFlags=MOUSEEVENTF_LEFTDOWN))
    up = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(dwFlags=MOUSEEVENTF_LEFTUP))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(0.05)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
    return True


def press_game_key(hwnd: int, key_name: str, hold_s: float = 0.06) -> bool:
    vk = VK_MAP.get(key_name.strip().upper())
    if not vk:
        return False
    focus_hwnd(hwnd)
    time.sleep(0.08)
    scan = user32.MapVirtualKeyW(vk, 0)
    down = INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=0))
    up = INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=KEYEVENTF_KEYUP))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(max(0.04, hold_s))
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
    return True


def is_splash_or_solid(bgr: np.ndarray) -> bool:
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    if mean_v < 10.0 or mean_v > 246.0:
        return True
    if std_v < 8.0:
        return True
    return False


def frame_diff_mean(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 999.0
    sa = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    sb = cv2.resize(b, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.mean(np.abs(sa - sb)))


def _is_dimmed_spotlight_overlay(frame: np.ndarray) -> bool:
    """Detect forced tutorial spotlight overlays where the 3D world & Tab HUD are darkened (<85 V p95)
    while one top-right button/banner is brightly illuminated (>=140 V p95)."""
    tx, ty, tw, th = TAB_HUD_ROI
    rx, ry, rw, rh = TOP_RIGHT_HUD_ROI
    tab_v = cv2.cvtColor(frame[ty : ty + th, tx : tx + tw], cv2.COLOR_BGR2HSV)[:, :, 2]
    tr_v = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)[:, :, 2]
    full_small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    full_v = cv2.cvtColor(full_small, cv2.COLOR_BGR2HSV)[:, :, 2]
    return (
        float(np.percentile(tab_v, 95)) < 95.0
        and float(np.percentile(full_v, 95)) < 85.0
        and float(np.percentile(tr_v, 95)) >= 135.0
    )


def _is_forbidden_hit(text: str) -> bool:
    return any(k in text for k in FORBIDDEN_CLICK_KEYWORDS)


def _find_first_hit(hits: list[OcrHit], keywords: tuple[str, ...], *, skip_forbidden: bool = True) -> OcrHit | None:
    for kw in keywords:
        for h in hits:
            if skip_forbidden and _is_forbidden_hit(h.text):
                continue
            if kw in h.text:
                return h
    return None


def is_playable_world_ready(ctx: EntryVisionContext, frame: np.ndarray) -> bool:
    """Return True strictly when the bright, unblocked playable 3D HUD is active."""
    if frame is None or frame.ndim != 3:
        return False
    if _is_dimmed_spotlight_overlay(frame):
        return False
    if not is_idle_hud(ctx.fishing, frame):
        return False
    # Reject if a dialogue bubble or reward overlay is still active on top of the HUD
    if ctx.dialogue.detect(frame, include_waiting=True) is not None:
        return False
    if ctx.overlay.detect_reward_title(frame) is not None:
        return False
    # Ensure bottom-right Tab HUD isn't darkened by a dim modal veil
    tx, ty, tw, th = TAB_HUD_ROI
    tab_v = cv2.cvtColor(frame[ty : ty + th, tx : tx + tw], cv2.COLOR_BGR2HSV)[:, :, 2]
    if float(np.percentile(tab_v, 95)) < 95.0:
        return False
    return True


def classify_frame(
    frame: np.ndarray,
    ctx: EntryVisionContext,
    *,
    entered_past_title: bool,
    dismiss_toggle: int = 0,
    tutorial_presses: int = 0,
) -> ActionDecision:
    """Inspect a normalized 1280x720 frame and decide the exact next safe action."""
    if frame is None:
        return ActionDecision(stage="LOADING", action="wait", reason="no_frame", cooldown_s=0.5)

    # 1. Playable 3D world HUD ready! (Check before splash filter so calm sea/sky scenes never stall)
    if is_playable_world_ready(ctx, frame):
        return ActionDecision(stage="READY", action="ready", reason="idle_hud_verified")

    # 2. Fast template detections (zero OCR cost):
    # 2a. Top-right `[Esc] 跳过 ⏭` on daily summary / cutscene (works even on dark fade-in backgrounds!)
    skip_hit = ctx.overlay.detect_skip(frame)
    if skip_hit is not None:
        return ActionDecision(
            stage="DAILY_STORY",
            action="click",
            point=skip_hit.click_point,
            reason="template_skip_cutscene",
            cooldown_s=1.0,
        )

    if is_splash_or_solid(frame):
        return ActionDecision(stage="LOADING", action="wait", reason="splash_or_solid", cooldown_s=0.5)

    # 2b. `获得物品` + `点击屏幕继续` reward screen (monthly/season pass or daily reward)
    rew_hit = ctx.overlay.detect_reward(frame)
    if rew_hit is not None:
        return ActionDecision(
            stage="CLAIM_PASS",
            action="click",
            point=rew_hit.click_point,
            reason="template_reward_continue",
            cooldown_s=1.0,
        )
    if ctx.overlay.detect_reward_title(frame) is not None:
        return ActionDecision(
            stage="CLAIM_PASS",
            action="click",
            point=BLOCKING_DISMISS_POINT,
            reason="template_reward_title",
            cooldown_s=1.0,
        )

    # 2c. Dialogue bubble (`每日小结`剧情 / NPC morning cutscene)
    dlg_hit = ctx.dialogue.detect(frame, include_waiting=True)
    if dlg_hit is not None:
        if dlg_hit.kind == "choice" and dlg_hit.box is not None:
            bx, by, bw, bh = dlg_hit.box
            return ActionDecision(
                stage="DAILY_STORY",
                action="click",
                point=(bx + bw // 2, by + bh // 2),
                reason="dialogue_choice",
                cooldown_s=0.8,
            )
        if dlg_hit.kind == "waiting":
            return ActionDecision(stage="DAILY_STORY", action="wait", reason="dialogue_waiting_dots", cooldown_s=0.45)
        # Advance dialogue quickly with F (or click bottom bubble)
        return ActionDecision(
            stage="DAILY_STORY",
            action="key",
            key="F",
            reason=f"dialogue_{dlg_hit.kind}",
            cooldown_s=0.45,
        )

    # 3. Local PaddleOCR detections (targeted ROIs for speed & accuracy)
    if ctx.ocr is not None and ctx.ocr.ready:
        # 3a. Title screen buttons (`• 开始游戏 •` / `• 进入游戏 •`)
        if not entered_past_title:
            title_hits = ctx.ocr.ocr(frame, roi=TITLE_BTN_ROI)
            h_start = _find_first_hit(title_hits, START_KEYWORDS)
            if h_start is not None:
                return ActionDecision(
                    stage="TITLE_START",
                    action="click",
                    point=h_start.center,
                    reason=f"ocr_start:{h_start.text}",
                    cooldown_s=2.5,
                    is_title_click=1,
                )
            h_enter = _find_first_hit(title_hits, ENTER_KEYWORDS)
            if h_enter is not None:
                return ActionDecision(
                    stage="TITLE_ENTER",
                    action="click",
                    point=h_enter.center,
                    reason=f"ocr_enter:{h_enter.text}",
                    cooldown_s=2.8,
                    is_title_click=2,
                )

        # 3b. Top-right OCR `跳过` / `跳过剧情` / `长按跳过` (catches cutscenes whose Skip style differs from overlay)
        tr_skip_hits = ctx.ocr.ocr(frame, roi=TOP_RIGHT_SKIP_ROI)
        h_skip = _find_first_hit(tr_skip_hits, SKIP_TEXT_KEYWORDS)
        if h_skip is not None:
            if "长按" in h_skip.text:
                return ActionDecision(
                    stage="DAILY_STORY",
                    action="hold_key",
                    key="SPACE",
                    reason=f"ocr_hold_skip:{h_skip.text}",
                    cooldown_s=1.2,
                )
            return ActionDecision(
                stage="DAILY_STORY",
                action="click",
                point=h_skip.center,
                reason=f"ocr_skip:{h_skip.text}",
                cooldown_s=1.0,
            )

        # 3c. Forced new-season / feature tutorial spotlight overlay (e.g. `沐雪季开启了，按F1打开沐雪季...`)
        top_hits = ctx.ocr.ocr(frame, roi=TOP_TUTORIAL_ROI)
        top_joined = " ".join(h.text for h in top_hits)
        m_tut = _TUTORIAL_KEY_RE.search(top_joined)
        if m_tut is not None and tutorial_presses < 3:
            key_str = m_tut.group(1).upper()
            return ActionDecision(
                stage="TUTORIAL_GUIDE",
                action="key_then_esc",
                key=key_str,
                reason=f"ocr_tutorial_spotlight:{top_joined[:40]}",
                cooldown_s=2.0,
            )

        # 3d. Bottom prompt ROI: monthly/season pass claim, continue/dismiss, or daily summary dialogue prompt
        bottom_hits = ctx.ocr.ocr(frame, roi=BOTTOM_PROMPT_ROI)
        h_claim = _find_first_hit(bottom_hits, PASS_CLAIM_BUTTON_KEYWORDS)
        if h_claim is not None:
            return ActionDecision(
                stage="CLAIM_PASS",
                action="click",
                point=h_claim.center,
                reason=f"ocr_bottom_claim:{h_claim.text}",
                cooldown_s=1.1,
            )
        h_cont = _find_first_hit(bottom_hits, CONTINUE_DISMISS_KEYWORDS)
        if h_cont is not None:
            pt = BLOCKING_DISMISS_ALT_POINTS[dismiss_toggle % len(BLOCKING_DISMISS_ALT_POINTS)]
            return ActionDecision(
                stage="CLAIM_PASS",
                action="click",
                point=pt,
                reason=f"ocr_bottom_continue:{h_cont.text}",
                cooldown_s=1.0,
            )

        # 3e. Center dialog ROI: login guard, update confirm, skip confirm, daily summary, monthly/season pass
        center_hits = ctx.ocr.ocr(frame, roi=CENTER_DIALOG_ROI)
        center_joined = " ".join(h.text for h in center_hits)

        if any(k in center_joined for k in LOGIN_MODAL_KEYWORDS):
            return ActionDecision(stage="NEED_LOGIN", action="need_login", reason=f"login_modal:{center_joined[:32]}", cooldown_s=2.0)

        if any(k in center_joined for k in FRIEND_SUMMARY_KEYWORDS):
            cx = ctx.find_close_x(frame) or FRIEND_SUMMARY_CLOSE_POINT
            return ActionDecision(stage="CLAIM_PASS", action="click", point=cx, reason="ocr_friend_summary_close", cooldown_s=1.1)

        # Update / skip-confirmation modal with safe confirm button
        if any(k in center_joined for k in UPDATE_KEYWORDS) or ("跳过" in center_joined):
            h_ok = _find_first_hit(center_hits, SAFE_CONFIRM_KEYWORDS)
            if h_ok is not None:
                return ActionDecision(
                    stage="UPDATE_DIALOG" if any(k in center_joined for k in UPDATE_KEYWORDS) else "DAILY_STORY",
                    action="click",
                    point=h_ok.center,
                    reason=f"ocr_confirm:{h_ok.text}",
                    cooldown_s=1.4,
                )

        # Monthly pass / Season pass / Daily benefit screen in center
        h_center_claim = _find_first_hit(center_hits, PASS_CLAIM_BUTTON_KEYWORDS)
        if h_center_claim is not None:
            return ActionDecision(
                stage="CLAIM_PASS",
                action="click",
                point=h_center_claim.center,
                reason=f"ocr_center_claim:{h_center_claim.text}",
                cooldown_s=1.1,
            )

        if any(k in center_joined for k in PASS_SCREEN_KEYWORDS):
            # If the screen mentions purchase/recharge/renew without a safe claim button, ONLY close via X/Esc!
            has_forbid = any(k in center_joined for k in FORBIDDEN_CLICK_KEYWORDS)
            if has_forbid:
                cx = ctx.find_close_x(frame)
                if cx is not None:
                    return ActionDecision(stage="CLAIM_PASS", action="click", point=cx, reason="ocr_pass_shop_close_x", cooldown_s=1.1)
                return ActionDecision(stage="CLAIM_PASS", action="key", key="ESC", reason="ocr_pass_shop_esc", cooldown_s=1.1)
            pt = BLOCKING_DISMISS_ALT_POINTS[dismiss_toggle % len(BLOCKING_DISMISS_ALT_POINTS)]
            return ActionDecision(
                stage="CLAIM_PASS",
                action="click",
                point=pt,
                reason=f"ocr_pass_screen:{center_joined[:32]}",
                cooldown_s=1.1,
            )

        # Daily summary / story text in center or bottom
        if any(k in center_joined for k in DAILY_STORY_KEYWORDS) or any(k in h.text for h in bottom_hits for k in DAILY_STORY_KEYWORDS):
            h_btn = _find_first_hit(center_hits + bottom_hits, SAFE_CONFIRM_KEYWORDS + ("继续", "下一步", "跳过"))
            if h_btn is not None:
                return ActionDecision(
                    stage="DAILY_STORY",
                    action="click",
                    point=h_btn.center,
                    reason=f"ocr_daily_story_btn:{h_btn.text}",
                    cooldown_s=0.9,
                )
            return ActionDecision(
                stage="DAILY_STORY",
                action="click",
                point=(640, 620),
                reason="ocr_daily_story_advance",
                cooldown_s=0.75,
            )

        # Safe dismiss if a generic modal with explicit 确定/确认/知道了 appears after title (never if forbidden!)
        if entered_past_title and not any(k in center_joined for k in FORBIDDEN_CLICK_KEYWORDS):
            h_ok = _find_first_hit(center_hits + bottom_hits, ("知道了", "我知道了", "收下"))
            if h_ok is not None:
                return ActionDecision(
                    stage="CLAIM_PASS",
                    action="click",
                    point=h_ok.center,
                    reason=f"ocr_generic_ack:{h_ok.text}",
                    cooldown_s=1.0,
                )

    # 4. Close-X template match on any full-screen/modal post-title panel (e.g. season pass showcase / opened F1 panel)
    if entered_past_title:
        cx = ctx.find_close_x(frame)
        if cx is not None:
            return ActionDecision(
                stage="CLAIM_PASS",
                action="click",
                point=cx,
                reason="template_close_x",
                cooldown_s=1.1,
            )

    return ActionDecision(stage="WAITING", action="wait", reason="no_match_yet", cooldown_s=0.65)


def run_auto_enter(timeout_s: float = 210.0, cancel_file: str | None = None) -> str:
    _set_dpi_aware()
    ctx = EntryVisionContext(MAA_ROOT, enable_ocr=True)
    cancel_path = Path(cancel_file) if cancel_file else None

    def _cancelled() -> bool:
        return cancel_path is not None and cancel_path.exists()

    _log(f"=== 开始自动进入《星布谷地》(timeout={timeout_s}s, ocr_ready={ctx.ocr.ready if ctx.ocr else False}) ===")
    try:
        deadline = time.monotonic() + timeout_s

        # 1. Wait for game window to appear
        hwnd = 0
        while time.monotonic() < deadline:
            if _cancelled():
                return "RESULT|CANCELLED"
            hwnd = find_game_hwnd()
            if hwnd:
                break
            time.sleep(0.5)
        if not hwnd:
            _log("未找到游戏窗口，退出。")
            return "RESULT|NO_WINDOW"

        focus_hwnd(hwnd)
        time.sleep(0.5)

        # 2. Check if ALREADY inside unblocked playable 3D world
        idle_streak = 0
        for _ in range(3):
            if _cancelled():
                return "RESULT|CANCELLED"
            fr = capture_client_bgr(hwnd)
            if fr is not None and is_playable_world_ready(ctx, fr):
                idle_streak += 1
            else:
                idle_streak = 0
            time.sleep(0.35)
        if idle_streak >= 2:
            _log("已在游戏主界面（HUD 就绪），直接返回 ALREADY_IN_GAME。")
            return "RESULT|ALREADY_IN_GAME"

        # 3. Wait past initial black/white Unity splash screen until actual scene renders
        scene_ready_since: float | None = None
        while time.monotonic() < deadline:
            if _cancelled():
                return "RESULT|CANCELLED"
            hwnd = find_game_hwnd() or hwnd
            focus_hwnd(hwnd)
            fr = capture_client_bgr(hwnd)
            if fr is not None:
                if is_playable_world_ready(ctx, fr):
                    return "RESULT|ALREADY_IN_GAME"
                if not is_splash_or_solid(fr):
                    if scene_ready_since is None:
                        scene_ready_since = time.monotonic()
                    elif (time.monotonic() - scene_ready_since) >= 1.8:
                        break
                else:
                    scene_ready_since = None
            time.sleep(0.5)

        # 4. Main smart progression state machine
        clicks = 0
        fallback_clicks = 0
        max_fallback_clicks = 18
        entered_past_title = False
        dismiss_toggle = 0
        tutorial_presses = 0
        last_action_at = 0.0
        last_stage_reported = ""
        prev_frame: np.ndarray | None = None
        stable_since: float | None = None
        non_splash_since: float | None = None
        idle_confirm = 0

        while time.monotonic() < deadline:
            if _cancelled():
                _log("收到取消信号，终止自动进游戏。")
                return "RESULT|CANCELLED"

            hwnd = find_game_hwnd() or hwnd
            if not hwnd or not user32.IsWindow(hwnd):
                _log("游戏窗口已关闭。")
                return "RESULT|NO_WINDOW"

            focus_hwnd(hwnd)
            fr = capture_client_bgr(hwnd)
            now = time.monotonic()
            if fr is None:
                time.sleep(0.5)
                continue

            dec = classify_frame(
                fr,
                ctx,
                entered_past_title=entered_past_title,
                dismiss_toggle=dismiss_toggle,
                tutorial_presses=tutorial_presses,
            )

            if dec.action == "ready":
                idle_confirm += 1
                if idle_confirm >= 2:
                    time.sleep(1.0)
                    # Final re-verify in case a daily popup popped up 1s after landing in 3D world!
                    fr_check = capture_client_bgr(hwnd)
                    if fr_check is not None and not is_playable_world_ready(ctx, fr_check):
                        _log("进入主页 1 秒后检测到延迟弹出的每日弹窗/剧情，继续处理...")
                        idle_confirm = 0
                        entered_past_title = True
                        continue
                    _log(f"成功进入可操作游戏主页！总点击/交互={clicks}")
                    return f"RESULT|ENTERED_GAME|clicks={clicks}"
                time.sleep(0.45)
                continue
            idle_confirm = 0

            if dec.stage not in ("WAITING", "LOADING", "READY") and dec.stage != last_stage_reported:
                last_stage_reported = dec.stage
                if dec.stage in ("DAILY_STORY", "CLAIM_PASS", "TUTORIAL_GUIDE", "UPDATE_DIALOG", "NEED_LOGIN"):
                    print(f"PROGRESS|STAGE={dec.stage}", flush=True)

            if dec.action == "need_login":
                _log(f"等待手动登录：{dec.reason}")
                time.sleep(2.0)
                continue

            if dec.action in ("click", "key", "hold_key", "key_then_esc"):
                if (now - last_action_at) >= max(0.35, dec.cooldown_s * 0.5):
                    _log(f"执行动作: stage={dec.stage} action={dec.action} pt={dec.point} key={dec.key} reason={dec.reason}")
                    if dec.action == "click" and dec.point is not None:
                        if click_game_xy(hwnd, dec.point[0], dec.point[1]):
                            clicks += 1
                            dismiss_toggle += 1
                            last_action_at = time.monotonic()
                            stable_since = None
                            if dec.is_title_click == 1:
                                print("PROGRESS|CLICK=1", flush=True)
                            elif dec.is_title_click == 2:
                                entered_past_title = True
                                print("PROGRESS|CLICK=2", flush=True)
                            elif dec.stage in ("DAILY_STORY", "CLAIM_PASS"):
                                entered_past_title = True
                    elif dec.action == "key" and dec.key:
                        if press_game_key(hwnd, dec.key, hold_s=0.06):
                            clicks += 1
                            last_action_at = time.monotonic()
                            stable_since = None
                            entered_past_title = True
                    elif dec.action == "hold_key" and dec.key:
                        if press_game_key(hwnd, dec.key, hold_s=1.25):
                            clicks += 1
                            last_action_at = time.monotonic()
                            stable_since = None
                            entered_past_title = True
                    elif dec.action == "key_then_esc" and dec.key:
                        tutorial_presses += 1
                        if press_game_key(hwnd, dec.key, hold_s=0.08):
                            clicks += 1
                            entered_past_title = True
                            time.sleep(1.5)
                            # Close the tutorial-opened panel cleanly so we return to 3D world
                            fr_after = capture_client_bgr(hwnd)
                            cx = ctx.find_close_x(fr_after) if fr_after is not None else None
                            if cx is not None:
                                click_game_xy(hwnd, cx[0], cx[1])
                            else:
                                press_game_key(hwnd, "ESC", hold_s=0.06)
                            last_action_at = time.monotonic()
                            stable_since = None
                    time.sleep(dec.cooldown_s)
                    continue

            # 5. Gentle fallback when OCR/templates found no specific match on a stable non-splash screen
            if not is_splash_or_solid(fr):
                if non_splash_since is None:
                    non_splash_since = now
                diff = frame_diff_mean(prev_frame, fr)
                if diff < 3.5:
                    if stable_since is None:
                        stable_since = now
                else:
                    stable_since = None
                prev_frame = fr

                # Fallback A: If OCR couldn't load or title text was partially occluded / animated background
                title_stable_ready = (stable_since is not None and (now - stable_since) >= 3.0)
                title_anim_ready = (clicks == 0 and non_splash_since is not None and (now - non_splash_since) >= 22.0)
                if not entered_past_title and fallback_clicks < 2 and (now - last_action_at) >= 5.0 and (title_stable_ready or title_anim_ready):
                    fallback_clicks += 1
                    clicks += 1
                    _log(f"标题页兜底点击 #{fallback_clicks} -> (640, 590)")
                    click_game_xy(hwnd, 640, 590)
                    last_action_at = time.monotonic()
                    stable_since = None
                    print(f"PROGRESS|CLICK={clicks}", flush=True)
                    if fallback_clicks >= 2:
                        entered_past_title = True
                    time.sleep(1.8)
                    continue

                # Fallback B: After title, if stuck on an unrecognized static daily popup / story card for >= 4.5s
                if (
                    entered_past_title
                    and fallback_clicks < max_fallback_clicks
                    and (now - last_action_at) >= 5.5
                    and stable_since is not None
                    and (now - stable_since) >= 4.0
                ):
                    fallback_clicks += 1
                    clicks += 1
                    if fallback_clicks % 4 == 0:
                        _log(f"后置未知静止界面兜底 #{fallback_clicks} -> 按 Esc")
                        press_game_key(hwnd, "ESC", hold_s=0.06)
                    else:
                        pt = BLOCKING_DISMISS_ALT_POINTS[dismiss_toggle % len(BLOCKING_DISMISS_ALT_POINTS)]
                        dismiss_toggle += 1
                        _log(f"后置未知静止界面兜底 #{fallback_clicks} -> 点击安全点 {pt}")
                        click_game_xy(hwnd, pt[0], pt[1])
                    last_action_at = time.monotonic()
                    stable_since = None
                    print(f"PROGRESS|CLICK={clicks}", flush=True)
                    time.sleep(1.5)
                    continue
            else:
                stable_since = None
                prev_frame = fr

            time.sleep(0.55)

        _log(f"自动进入游戏超时（clicks={clicks}, fallback={fallback_clicks}）。")
        return f"RESULT|TIMEOUT|clicks={clicks}"
    finally:
        ctx.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=210.0)
    parser.add_argument("--cancel-file", type=str, default=None)
    args = parser.parse_args()
    result = run_auto_enter(timeout_s=args.timeout, cancel_file=args.cancel_file)
    print(result, flush=True)
    return 0 if ("ENTERED_GAME" in result or "ALREADY_IN_GAME" in result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
