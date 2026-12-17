"""Diagnostic classifier for generated frames."""

import numpy as np
import cv2 as cv
from optics import group, phase

DAY = {"coastal": "day_bright", "river": "day_sunny", "beach": "day_clear"}


def target(mod, h, w):
    ph = phase(h)
    if ph == "day":
        return dict(
            clear=DAY[mod], cloud="day_overcast", rain="day_rain", snow="day_snow"
        )[group(w)]
    if ph == "dusk":
        return "sunset_warm" if mod == "coastal" else "dusk"
    if ph == "twilight" and mod == "river":
        return ph
    if mod == "coastal":
        return "night_dark" if 1 <= h < 5 else "night_bright"
    return "night"


def features(im):
    roi = cv.resize(im[90:630, 110:1170], (530, 270), interpolation=cv.INTER_AREA)
    v = cv.cvtColor(roi, cv.COLOR_BGR2HSV)[:, :, 2]
    # Compact positive peaks and vertical runs; thin edges alone are not rain.
    sat = cv.cvtColor(roi, cv.COLOR_BGR2HSV)[:, :, 1]
    top = cv.max(
        cv.morphologyEx(v, cv.MORPH_TOPHAT, np.ones((9, 9), np.uint8)),
        cv.morphologyEx(sat, cv.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)),
    )
    _, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(top > 17))
    x, y, w, h, a = stats[1:].T
    streak = int(
        np.count_nonzero((w <= 5) & (h >= 5) & (h <= 17) & (h >= 2 * w) & (a >= 5))
    )
    dot = int(
        np.count_nonzero(
            (w >= 3)
            & (h >= 3)
            & (h <= 9)
            & (w <= 9)
            & (a >= 7)
            & (a >= 0.56 * w * h)
            & (w <= h * 1.5)
            & (h <= w * 1.5)
        )
    )
    b, g, r = cv.split(roi[::4, ::4].astype("f"))
    H, S, V = cv.split(cv.cvtColor(roi[::4, ::4], cv.COLOR_BGR2HSV))
    water = (b - r > 22) & (H >= 74) & (H < 122) & (S > 60)
    warm = (r - b > 36) & (H <= 28) & (S > 105)
    snow = (V >= 177) & (S < 52)

    def med(v, m):
        return round(float(np.median(v[m])), 2) if np.mean(m) > 0.035 else 0.0

    return dict(
        V=round(float(V.mean()), 2),
        S=round(float(S.mean()), 2),
        rb=round(float((r - b).mean()), 2),
        high=int(np.percentile(V, 78)),
        low=int(np.percentile(V, 24)),
        snow=round(float(snow.mean()), 4),
        warm=round(float(warm.mean()), 4),
        bg=med(b - g, water),
        waterH=med(H, water),
        waterV=med(V, water),
        greenH=med(H, (H >= 29) & (H <= 89) & (S > 64) & (V > 42)),
        dots=dot,
        streaks=streak,
    )


def evidence(f):
    n, t = f["dots"], f["streaks"]
    if t >= 13 and t >= 1.7 * n:
        return "rain"
    if (n >= 12 and n >= 2.4 * t) or f["snow"] > 0.12:
        return "snow"
    return "unknown"


def classify(mod, f, old):
    V, H, L, S, r, b, g = (
        f["V"],
        f["high"],
        f["low"],
        f["S"],
        f["rb"],
        f["bg"],
        f["greenH"],
    )
    a = evidence(f)
    if mod == "river":
        if old == "night" and H < 106:
            return old
        if (
            old in ("dusk", "twilight")
            and H >= 119
            and V >= 95
            and 74 <= f["waterH"] <= 87
            and b <= -7
            and g >= 38
            and f["warm"] < 0.115
            and S >= 125
        ):
            return "day_sunny"
        if (
            old == "day_snow"
            and b <= -26
            and f["waterH"] <= 79
            and f["snow"] < 0.04
            and S > 145
            and a == "unknown"
        ):
            return "day_sunny"
        if old == "twilight" and (a == "rain" or f["streaks"] >= 13) and V < 80:
            return old
        if V <= 83 and r < 5:
            return "night"
        if r > 27 and (g <= 36 or f["warm"] > 0.075 or H < 115):
            return "dusk"
        if V < 105 and H < 117:
            return "twilight"
        if a == "rain" and H >= 106:
            return "day_rain"
        if (
            a == "snow"
            and (S < 146 and g <= 56 and -18 <= b <= 3 or f["snow"] > 0.12)
            and old != "day_sunny"
        ):
            return "day_snow"
        if (
            a == "unknown"
            and -25 <= b <= -17
            and 80 <= f["waterH"] <= 84
            and g >= 43
            and H >= 136
            and abs(r) < 13
        ):
            return "day_overcast"
        if old is None and g >= 36 and r > -10 and H >= 125 and b > -25:
            return "day_sunny"
        return old
    coast = mod == "coastal"
    if (
        not coast
        and L > 169
        and H >= 187
        and V >= 175
        and S <= 130
        and a == "unknown"
        and g >= 39
        and f["snow"] < 0.005
    ):
        if 17 <= b <= 27 and 95 <= f["waterH"] <= 98 and 65 <= g <= 72:
            return "day_overcast"
        return "day_clear"
    if r > 16 and (f["warm"] > 0.035 or S > 117) and V < 185:
        return "sunset_warm" if coast else "dusk"
    if V < 112 or (H < 136 and V < 120 and r < 0):
        if coast:
            return "night_dark" if V < 78 or (H < 94 and L < 76) else "night_bright"
        return "night"
    if a == "rain" and r < 8:
        return "day_rain"
    if (
        coast
        and f["dots"] >= 4
        and S <= 110
        and H >= 161
        and f["snow"] >= 0.009
        and f["warm"] < 0.03
    ):
        return "day_snow"
    if not coast and (
        old == "day_snow"
        or (S <= 112 and H >= 161 and f["snow"] >= 0.009 and f["warm"] < 0.03)
    ):
        return "day_snow"
    if a == "snow" and (S < 139 or f["snow"] > 0.12) and r < 12 and V >= 128:
        return "day_snow"
    if (
        17 <= b <= 27
        and 95 <= f["waterH"] <= 98
        and 65 <= g <= 72
        and H >= 158
        and f["warm"] < 0.01
    ):
        return "day_overcast"
    return old
