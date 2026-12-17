"""Local optical measurements only. No samples are saved or sent."""
from __future__ import annotations
import ctypes
import ctypes.wintypes
import os
import cv2
import numpy as np


def _scene_lighting_metrics(bgr: np.ndarray) -> tuple[str, float, float]:
    """Return `(lighting_bucket, mean_v, warm_diff)` from central non-HUD scene pixels."""
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.13), int(h * 0.86)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    roi = bgr[y0:y1:4, x0:x1:4]
    if roi.size == 0:
        return ("day_bright", 128.0, 0.0)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_b = float(np.mean(roi[:, :, 0]))
    mean_r = float(np.mean(roi[:, :, 2]))
    warm_diff = mean_r - mean_b

    if mean_v < 78.0:
        bucket = "night_dark"
    elif mean_v < 112.0 and warm_diff < 12.0:
        bucket = "night_bright"
    elif warm_diff >= 16.0 and mean_v < 185.0:
        bucket = "sunset_warm"
    elif mean_s < 95.0 or (mean_v < 145.0 and warm_diff < 16.0):
        bucket = "day_overcast"
    else:
        bucket = "day_bright"
    return (bucket, mean_v, warm_diff)


def _scene_lighting_metrics_v2(bgr):
    """Preserve the old sample metadata and expose the new vote separately."""
    from tidekit.vision.env_optical_features import coastal_light_bucket, extract_optical_features
    features = extract_optical_features(bgr)
    if features is None:
        return None
    legacy, mean_v, _ = _scene_lighting_metrics(bgr)
    return coastal_light_bucket(features, legacy), legacy, mean_v, features


def _is_windows_hdr_enabled() -> bool | None:
    """Return True if any active Windows display has HDR (Advanced Color) enabled."""
    if os.name != "nt":
        return None
    try:
        wt = ctypes.wintypes
        user32 = ctypes.windll.user32
        qdc_only_active = 2
        info_get_advanced_color = 9

        class _Luid(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _PathSource(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("statusFlags", wt.UINT),
            ]

        class _Rational(ctypes.Structure):
            _fields_ = [("Numerator", wt.UINT), ("Denominator", wt.UINT)]

        class _PathTarget(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("outputTechnology", wt.UINT),
                ("rotation", wt.UINT),
                ("scaling", wt.UINT),
                ("refreshRate", _Rational),
                ("scanLineOrdering", wt.UINT),
                ("targetAvailable", wt.BOOL),
                ("statusFlags", wt.UINT),
            ]

        class _PathInfo(ctypes.Structure):
            _fields_ = [("sourceInfo", _PathSource), ("targetInfo", _PathTarget), ("flags", wt.UINT)]

        class _ModeInfo(ctypes.Structure):
            _fields_ = [("infoType", wt.UINT), ("id", wt.UINT), ("adapterId", _Luid), ("pad", ctypes.c_byte * 48)]

        class _DeviceInfoHeader(ctypes.Structure):
            _fields_ = [("type", wt.UINT), ("size", wt.UINT), ("adapterId", _Luid), ("id", wt.UINT)]

        class _AdvancedColorInfo(ctypes.Structure):
            _fields_ = [
                ("header", _DeviceInfoHeader),
                ("value", wt.UINT),
                ("colorEncoding", wt.UINT),
                ("bitsPerColorChannel", wt.UINT),
            ]

        n_paths = wt.UINT(0)
        n_modes = wt.UINT(0)
        if user32.GetDisplayConfigBufferSizes(qdc_only_active, ctypes.byref(n_paths), ctypes.byref(n_modes)) != 0:
            return None
        paths = (_PathInfo * n_paths.value)()
        modes = (_ModeInfo * n_modes.value)()
        if user32.QueryDisplayConfig(qdc_only_active, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None) != 0:
            return None
        for i in range(n_paths.value):
            info = _AdvancedColorInfo()
            info.header.type = info_get_advanced_color
            info.header.size = ctypes.sizeof(info)
            info.header.adapterId = paths[i].targetInfo.adapterId
            info.header.id = paths[i].targetInfo.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info)) == 0 and bool(info.value & 0x2):
                return True
        return False
    except Exception:
        return None


class CoastalSampleCollector:
    def __init__(self, controller=None):
        pass

    def submit(self, *args, **kwargs):
        return False

    def maybe_capture_lighting_shift(self, *args, **kwargs):
        return False


def submit_aim_samples(*args, **kwargs):
    return False
