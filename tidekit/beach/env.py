"""Read-only beach settings and low-frequency lighting observations on live BGR frames."""
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from tidekit.core.client_config import resolve_env_mode

RESOURCE = Path(__file__).resolve().parents[2] / "resource"


@dataclass(frozen=True, slots=True)
class BeachEnvProfile:
    name: str
    note: str
    onnx_thresholds: Mapping
    cls_thresholds: Mapping
    rock_opening: Mapping
    shoal_hsv: Mapping
    cv_candidates: Mapping
    prompt_yellow: Mapping
    ui_guards: Mapping
    # Only attached to the immutable worker snapshot on a committed switch.
    optical_label: str = field(default='', compare=False, repr=False)


# Also the schema for loading overrides. HSV bounds are immutable OpenCV scalars.
_BASE = {
    'onnx_thresholds': {},
    'cls_thresholds': dict(hole_occ_min=.78, hole_dual_min=.45, hole_empty_min=.65,
                           hole_empty_veto=.90, direct_min_conf=.62, direct_empty_override=.70,
                           direct_body_min_conf=.30, lookback_min=.62, rush_min=.72),
    'rock_opening': dict(max_val=124, shade_ratio=.62, dark_floor=36, sat_max=75),
    'shoal_hsv': dict(lower=(38, 42, 46), upper=(101, 255, 255), enter_green_ratio=.28,
                      exit_green_ratio=.17, reef_green_ratio=.20, active_green_ratio=.18,
                      drift_green_ratio=.22),
    'cv_candidates': dict(glare_val=232, glare_sat=90, warm_sat=85, warm_val=59,
                          hot_min_conf=.70),
    'prompt_yellow': dict(lower=(18, 110, 160), upper=(35, 255, 255)),
    'ui_guards': dict(map_gray_v_min=30, map_gray_v_max=95, map_gray_s_max=54,
                      map_gray_ratio=.32, map_gold_lower=(15, 110, 150),
                      map_gold_upper=(36, 255, 255), map_gold_ratio=.12, bag_light_min=185),
}
DEFAULT_PROFILE = BeachEnvProfile('default', '', **{
    key: MappingProxyType(values) for key, values in _BASE.items()
})


def _merge(name, base, overrides):
    """Merge individual fields at startup. No nested mutable objects escape the loader."""
    overrides = overrides if isinstance(overrides, dict) else {}
    sections = {}
    for section, schema in _BASE.items():
        parent = getattr(base, section)
        values = dict(parent)
        changes = overrides.get(section, {})
        if section == 'onnx_thresholds' and changes is None:
            values.clear()
        if isinstance(changes, dict):
            for key, value in changes.items():
                if section == 'onnx_thresholds':
                    if value is None:
                        values.pop(key, None)
                    elif type(value) in (int, float) and 0 < value <= 1:
                        values[key] = float(value)
                    continue
                if section == 'cv_candidates' and key == 'cv_confirm_frames':
                    if name == 'day_rain' and type(value) is int and 1 <= value <= 3:
                        values[key] = value
                    continue
                default = schema.get(key)
                if isinstance(default, tuple):
                    if (isinstance(value, list) and len(value) == 3 and
                            all(type(v) is int and 0 <= v <= m for v, m in zip(value, (179, 255, 255)))):
                        values[key] = tuple(value)
                elif isinstance(default, int) and type(value) is int and 0 <= value <= 255:
                    values[key] = value
                elif isinstance(default, float) and type(value) in (int, float) and 0 <= value <= 1:
                    values[key] = float(value)
        for lo, hi in (('lower', 'upper'), ('map_gold_lower', 'map_gold_upper')):
            if lo in values and any(a > b for a, b in zip(values[lo], values[hi])):
                values[lo], values[hi] = parent[lo], parent[hi]
        if section == 'shoal_hsv' and values['exit_green_ratio'] >= values['enter_green_ratio']:
            for key in ('exit_green_ratio', 'enter_green_ratio'):
                values[key] = parent[key]
        if section == 'ui_guards' and values['map_gray_v_min'] > values['map_gray_v_max']:
            for key in ('map_gray_v_min', 'map_gray_v_max'):
                values[key] = parent[key]
        sections[section] = MappingProxyType(values)
    note = overrides.get('note')
    return BeachEnvProfile(name, note if isinstance(note, str) else base.note, **sections)


def map_pixels(frame, profile, stride=1):
    """Shared pixel-only gate for environment sampling and the map recovery check."""
    import cv2 as cv

    ui = profile.ui_guards
    h, w = frame.shape[:2]
    bar = frame[655*h//720:712*h//720:stride, 120*w//1280:1160*w//1280:stride]
    if not bar.size:
        return False
    gray = cv.inRange(cv.cvtColor(bar, cv.COLOR_BGR2HSV), (0, 0, ui['map_gray_v_min']),
                      (179, ui['map_gray_s_max'], ui['map_gray_v_max']))
    if cv.countNonZero(gray) < ui['map_gray_ratio'] * gray.size:
        return False
    tab = frame[525*h//720:580*h//720:stride, 50*w//1280:220*w//1280:stride]
    if not tab.size:
        return False
    gold = cv.inRange(cv.cvtColor(tab, cv.COLOR_BGR2HSV), ui['map_gold_lower'], ui['map_gold_upper'])
    return cv.countNonZero(gold) >= ui['map_gold_ratio'] * gold.size


def _legacy_scene(frame):
    import cv2 as cv
    import numpy as np

    h, w = frame.shape[:2]
    # Pack the strided view only once for the two OpenCV colour reductions.
    roi = np.ascontiguousarray(frame[h//6:5*h//6:4, w//6:5*w//6:4])
    b, _, r, _ = cv.mean(roi)
    hsv = cv.cvtColor(roi, cv.COLOR_BGR2HSV)
    _, mean_s, mean_v, _ = cv.mean(hsv)
    if mean_v <= 12:
        return None
    warm_diff = r - b
    # Snow and deep blue are disjoint in saturation. Exclude black and ocean from
    # the denominator only, keeping lighting statistics representative of the view.
    blue = cv.inRange(hsv, (92, 130, 25), (122, 255, 255))
    bch, gch, rch = cv.split(roi)
    blue &= cv.compare(cv.subtract(bch, gch), 12, cv.CMP_GE)
    blue &= cv.compare(cv.subtract(bch, rch), 25, cv.CMP_GT)
    land = cv.countNonZero(cv.inRange(hsv, (0, 0, 25), (179, 255, 255))) - cv.countNonZero(blue)
    snow = cv.countNonZero(cv.inRange(hsv, (0, 0, 185), (179, 45, 255)))
    snow_r = snow / land if land else 0.
    if mean_v < 112 and warm_diff < 12:
        name = 'night'
    elif warm_diff >= 16 and mean_v < 185:
        name = 'dusk'
    elif snow_r >= .08 or (mean_s < 98 and mean_v >= 112):
        name = 'day_snow'
    else:
        name = 'day_clear'
    return name, dict(mean_v=round(mean_v, 2), mean_s=round(mean_s, 2),
                      warm_diff=round(warm_diff, 2), snow_r=round(snow_r, 4))


def _scene(frame):
    from tidekit.vision.env_optical_features import coastal_light_bucket, extract_optical_features
    features = extract_optical_features(frame)
    if features is None or frame.shape[2] != 3:
        return None
    observation = _legacy_scene(frame)
    if observation is None:
        return None
    legacy, metrics = observation
    name = coastal_light_bucket(features, legacy, beach=True)
    metrics.update(features, legacy=legacy, proposed=name)
    return name, metrics


_CALIBRATED = {
    'day_overcast': {
        'note': '阴天柔光',
        'rock_opening': dict(max_val=109, shade_ratio=.65, dark_floor=39, sat_max=84),
        'shoal_hsv': dict(lower=[42, 44, 43], upper=[99, 255, 255]),
        'cv_candidates': dict(glare_val=228, glare_sat=95, warm_val=63),
    },
    'day_rain': {
        'note': '日雨',
        'rock_opening': dict(max_val=118, shade_ratio=.65, dark_floor=39, sat_max=84),
        'shoal_hsv': dict(lower=[42, 44, 43], upper=[100, 255, 255]),
        'cv_candidates': dict(glare_val=215, glare_sat=107, warm_sat=91, warm_val=63, cv_confirm_frames=2),
    },
    'dusk': {
        'note': '暖色黄昏',
        'rock_opening': dict(max_val=99, shade_ratio=.66, dark_floor=39, sat_max=84),
        'shoal_hsv': dict(enter_green_ratio=.26, exit_green_ratio=.16),
    },
    'night': {
        'note': '夜间',
        'rock_opening': dict(max_val=94, shade_ratio=.62, dark_floor=36, sat_max=75),
        'shoal_hsv': dict(lower=[40, 58, 42], upper=[101, 255, 255],
                          enter_green_ratio=.26, exit_green_ratio=.16),
        'cv_candidates': dict(glare_val=224, glare_sat=95, warm_val=49),
    },
}


class BeachEnvManager:
    def __init__(self, path=RESOURCE / 'model/beach/beach_env_profiles.json', *, mode_override=None):
        try:
            config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError, TypeError, RecursionError):
            config = {}
        if (not isinstance(config, dict) or type(config.get('version', 1)) is not int
                or config.get('version', 1) not in (1, 2)):
            config = {}
        self.env_mode = resolve_env_mode(config, mode_override)
        self.metrics = {}
        self._last_shadow = None
        base = _merge('default', DEFAULT_PROFILE, config.get('default'))
        profiles = config.get('profiles')
        profiles = profiles if isinstance(profiles, dict) else {}
        settings = {}
        for name in ('day_clear', 'day_snow', *_CALIBRATED):
            raw = profiles.get(name)
            if name in ('day_clear', 'day_snow'):
                note = raw.get('note') if isinstance(raw, dict) else None
                settings[name] = _merge(name, DEFAULT_PROFILE, {'note': note})
            elif self.env_mode == 'shadow' and name in ('dusk', 'night'):
                settings[name] = _merge(name, DEFAULT_PROFILE, {
                    'rock_opening': {'max_val': 108 if name == 'dusk' else 96}})
            else:
                settings[name] = _merge(name, _merge(name, base, _CALIBRATED[name]), raw)
        self.profiles = MappingProxyType(settings)
        self.current_name = self._candidate = None
        self.current_profile = base
        self._hits = 0
        self._next_sample = float('-inf')

    @property
    def profile(self):
        return self.current_profile

    def observe(self, frame, now):
        if now < self._next_sample:
            return None
        import numpy as np

        # Until initialization a transition frame must not delay the first real scene.
        if self.current_name is not None:
            self._next_sample = now + 3.
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
                or min(frame.shape[:2]) < 32 or map_pixels(frame, self.profile, stride=4)):
            return None
        sample = _scene(frame)
        if sample is None:
            return None
        name, metrics = sample
        metrics['env_mode'] = self.env_mode
        self.metrics = metrics
        if self.env_mode == 'shadow':
            if name != self._last_shadow:
                from tidekit.core.message_log import write_message
                from tidekit.vision.env_optical_features import optical_log
                write_message(f"赶海环境 shadow legacy={metrics['legacy']} proposed={name} "
                              f"{optical_log(metrics)}", False)
                self._last_shadow = name
            name = metrics['legacy']
        if name == self.current_name:
            self._candidate, self._hits = None, 0
            return None
        self._hits = self._hits + 1 if name == self._candidate else 1
        self._candidate = name
        if self.current_name is not None and self._hits < 3:
            return None
        old = self.current_name
        label = (f"legacy={metrics['legacy']} proposed={metrics['proposed']} "
                 f"V={metrics['V']:.0f} S={metrics['S']:.0f} H={metrics['waterH']:.0f} "
                 f"bg={metrics['bg']:.0f} dots={metrics['dots']} streaks={metrics['streaks']}")
        self.current_name = name
        self.current_profile = replace(self.profiles[name], optical_label=label)
        self._candidate, self._hits = None, 0
        self._next_sample = now + 3.
        return old, name, metrics
