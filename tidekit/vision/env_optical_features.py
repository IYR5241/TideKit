"""Frame-local optical measurements. No clock, model, I/O or shared history."""
import cv2 as cv
import numpy as np


def extract_optical_features(bgr):
    """Return a compact feature dict or None for an unusable frame."""
    try:
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3
                or bgr.shape[2] not in (3, 4) or min(bgr.shape[:2]) < 32):
            return None
        height, width = bgr.shape[:2]
        crop = bgr[height // 8:7 * height // 8, 11 * width // 128:117 * width // 128, :3]
        roi = cv.resize(crop, (530, 270), interpolation=cv.INTER_AREA)
        hue, sat, val = cv.split(cv.cvtColor(roi, cv.COLOR_BGR2HSV))
        if not cv.countNonZero(val):
            return None
        kernel = np.ones((9, 9), np.uint8)
        peaks = cv.max(cv.morphologyEx(val, cv.MORPH_TOPHAT, kernel),
                       cv.morphologyEx(sat, cv.MORPH_BLACKHAT, kernel))
        stats = cv.connectedComponentsWithStats(cv.compare(peaks, 17, cv.CMP_GT))[2]
        w, h, a = stats[1:, 2:].T
        streaks = (w <= 5) & (h >= 5) & (h <= 17) & (h >= 2*w) & (a >= 5)
        dots = ((w >= 3) & (h >= 3) & (h <= 9) & (w <= 9) & (a >= 7)
                & (a >= .56*w*h) & (w <= h*1.5) & (h <= w*1.5))
        b, g, r = cv.split(roi[::4, ::4].astype(np.float32))
        H, S, V = (c[::4, ::4] for c in (hue, sat, val))
        water = (b-r > 22) & (H >= 74) & (H < 122) & (S > 60)
        warm = (r-b > 36) & (H <= 28) & (S > 105)

        def median(channel, mask):
            return round(float(np.median(channel[mask])), 2) if mask.mean() > .035 else 0.

        low, high = np.percentile(V, (24, 78))
        return dict(V=round(float(V.mean()), 2), S=round(float(S.mean()), 2),
                    rb=round(float((r-b).mean()), 2), p24=int(low), p78=int(high),
                    snow=round(float(((V >= 177) & (S < 52)).mean()), 4),
                    warm=round(float(warm.mean()), 4), bg=median(b-g, water),
                    waterH=median(H, water), waterV=median(V, water),
                    greenH=median(H, (H >= 29) & (H <= 89) & (S > 64) & (V > 42)),
                    dots=int(dots.sum()), streaks=int(streaks.sum()))
    except Exception:
        # An invalid capture must never break a patrol or cast a lighting vote.
        return None


def weather_particle_evidence(features):
    try:
        n, t = features['dots'], features['streaks']
        if t >= 13 and t >= 1.7*n:
            return 'rain'
        if (n >= 12 and n >= 2.4*t) or features['snow'] > .12:
            return 'snow'
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return 'unknown'


def coastal_light_bucket(f, legacy, *, beach=False):
    """Shared shore decision order. Warm light and night precede weather."""
    v, high, low, s = f['V'], f['p78'], f['p24'], f['S']
    r, g = f['rb'], f['greenH']
    evidence = weather_particle_evidence(f)
    cloudy = 17 <= f['bg'] <= 27 and 95 <= f['waterH'] <= 98 and 65 <= g <= 72
    if (beach and low > 169 and high >= 187 and v >= 175 and s <= 130
            and evidence == 'unknown' and g >= 39 and f['snow'] < .005):
        return 'day_overcast' if cloudy else 'day_clear'
    if r > 16 and (f['warm'] > .035 or s > 117) and v < 185:
        return 'dusk' if beach else 'sunset_warm'
    if v < 112 or (high < 136 and v < 120 and r < 0):
        if beach:
            return 'night'
        return 'night_dark' if v < 78 or (high < 94 and low < 76) else 'night_bright'
    if evidence == 'rain' and r < 8:
        return 'day_rain'
    pale = high >= 161 and f['snow'] >= .009 and f['warm'] < .03
    if beach and (legacy == 'day_snow' or (s <= 112 and pale)):
        return 'day_snow'
    if not beach and f['dots'] >= 4 and s <= 110 and pale:
        return 'day_snow'
    if evidence == 'snow' and (s < 139 or f['snow'] > .12) and r < 12 and v >= 128:
        return 'day_snow'
    if cloudy and high >= 158 and f['warm'] < .01:
        return 'day_overcast'
    return legacy


def optical_log(f):
    return ', '.join(f'{k}={f[k]}' for k in
                     ('V', 'p24', 'p78', 'S', 'warm', 'snow', 'waterH', 'bg', 'dots', 'streaks'))


def match_positions(previous, points, radius):
    """Match at most one current candidate to each immediately preceding observation."""
    remaining = list(previous)
    result = []
    for x, y in points:
        distances = [(x-u)**2 + (y-v)**2 for u, v, _ in remaining]
        count = 1
        if distances and min(distances) <= radius**2:
            count = min(3, count + remaining.pop(distances.index(min(distances)))[2])
        result.append((x, y, count))
    return result
