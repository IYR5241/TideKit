"""Prompt detection at 720p; terrain and short-lived tracks at half resolution."""
from dataclasses import dataclass, replace
import json
from math import hypot

import cv2 as cv
import numpy as np

from tidekit.beach.env import DEFAULT_PROFILE
from tidekit.core.runtime import RESOURCE
from tidekit.vision.tongs_vision import CATCH_ICON_THRESHOLD, CATCH_SEARCH_ROI, CatchHit, TongsVision


class BeachVision:
    def __init__(self, top_down=True):
        self.prompt = TongsVision()
        self.top_down = top_down
        self.near_prompt = None
        self.templates = list(self.prompt._catch_templates)
        if top_down:
            for scale, bgr, mask in self.prompt._catch_templates:
                if scale == 1.0:
                    h, w = bgr.shape[:2]
                    size = (max(16, round(w*.72)), max(16, round(h*.72)))
                    self.templates.append((.72, cv.resize(bgr, size, interpolation=cv.INTER_AREA),
                                           cv.resize(mask, size, interpolation=cv.INTER_NEAREST)))
                    break
        path = RESOURCE / 'image/exploration/tongs_equipped_icon.png'
        self.tool = cv.imdecode(np.fromfile(path, np.uint8), 1) if path.is_file() else None

    def equipped_score(self, frame):
        if self.tool is None:
            return 0.0
        roi = frame[515:630, 1150:1280]
        return cv.minMaxLoc(cv.matchTemplate(roi, self.tool, cv.TM_CCOEFF_NORMED))[1]

    def detect(self, frame, profile=None) -> CatchHit | None:
        # Include the two edge strips in one pass. Keep the masked score before thresholding.
        self.near_prompt = None
        x, _, w, _ = CATCH_SEARCH_ROI
        roi = frame[30:640, x:x+w]
        hsv = cv.cvtColor(roi[::2, ::2], cv.COLOR_BGR2HSV)
        prompt = (profile or DEFAULT_PROFILE).prompt_yellow
        yellow = cv.inRange(hsv, prompt['lower'], prompt['upper'])
        min_area, min_size = (28, 7) if self.top_down else (55, 10)
        if cv.countNonZero(yellow) < min_area:
            return None
        best = None
        for component in cv.connectedComponentsWithStats(yellow)[2][1:]:
            left, top, bw, bh, area = map(int, component)
            if not (min_area <= area <= 1350 and min_size <= bw <= 48
                    and min_size <= bh <= 50 and .6 <= bw/bh <= 1.45):
                continue
            x0, y0 = max(0, left*2-12), max(0, top*2-12)
            patch = roi[y0:(top+bh)*2+12, x0:(left+bw)*2+12]
            for scale, bgr, mask in self.templates:
                th, tw = bgr.shape[:2]
                if th > patch.shape[0] or tw > patch.shape[1]:
                    continue
                scores = cv.matchTemplate(patch, bgr, cv.TM_CCOEFF_NORMED, mask=mask)
                _, score, _, (bx, by) = cv.minMaxLoc(scores)
                if np.isfinite(score) and score >= .62 and (not best or score > best.icon_score):
                    best = CatchHit(score, scale, (x+x0+bx, 30+y0+by, tw, th))
        if best and best.icon_score >= CATCH_ICON_THRESHOLD:
            return best
        if self.top_down:
            self.near_prompt = best
        return None


@dataclass(frozen=True)
class Reef:
    x: int
    y: int  # foot of the visible rock
    width: int
    height: int
    shadow: bool = False
    motion: bool = False
    seen: int = 1
    missed: int = 0
    ident: int = 0
    hole_cue: bool = False
    opening: tuple = ()
    source: str = 'cv'
    conf: float = 0.

    @property
    def box(self):
        return self.x-self.width//2, self.y-self.height, self.width, self.height

    @property
    def complete(self):
        x, y, w, _ = self.box
        return x > 1 and x+w < 639 and y > 1 and self.y < 358


def _rock_opening(image, rock, profile=None):
    """Return the centroid and bounds of a recessed shadow inside the lower rock face."""
    if not rock.complete:
        return None
    half = round(rock.width*.35)
    x0, y0 = rock.x-half, rock.y-round(rock.height*.38)
    patch = image[y0:rock.y, x0:rock.x+half]
    h, w = patch.shape[:2]
    if h < 6 or w < 10:
        return None
    hue, sat, val = cv.split(cv.cvtColor(patch, cv.COLOR_BGR2HSV))
    # Compare with the blue wall, not bright water, sand or red coral beside it.
    wall = (hue >= 89) & (hue <= 135) & (sat >= 62)
    if np.count_nonzero(wall) < .24*w*h:
        return None
    shade = float(np.median(val[wall]))
    cfg = (profile or DEFAULT_PROFILE).rock_opening
    limit = min(cfg['max_val'], shade * cfg['shade_ratio'])
    dark = ((val <= limit) & (wall | (sat < cfg['sat_max']) | (val < cfg['dark_floor']))).astype(np.uint8)
    dark = cv.morphologyEx(dark, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv.connectedComponentsWithStats(dark)
    for i in sorted(range(1, len(stats)), key=lambda k: int(stats[k, 4]), reverse=True):
        x, y, bw, bh, area = map(int, stats[i])
        if (not 5 <= bw <= .72*w or not 3 <= bh <= .90*h or not .55 <= bw/bh <= 4
                or area < max(18, .34*bw*bh) or x == 0 or x+bw == w or y+bh == h):
            continue
        component = (labels == i).astype(np.uint8)
        rim = (cv.dilate(component, np.ones((7, 7), np.uint8)) != 0) & (component == 0)
        if np.count_nonzero(rim & wall) < .34*np.count_nonzero(rim):
            continue
        if cv.mean(val, mask=component)[0] + 20 > np.mean(val[rim & wall]):
            continue
        cx, cy = centers[i]
        return (x0+round(cx), y0+round(cy), (x0+x, y0+y, bw, bh))
    return None


def detect_reefs(image, ocean, previous=None, *, top_down=False, check_holes=False):
    # Reef coordinates are always in the 640 x 360 tracking plane.
    if image.shape[:2] == (720, 1280):
        image = cv.resize(image, (640, 360), interpolation=cv.INTER_AREA)
    if ocean.shape[:2] != image.shape[:2]:
        ocean = cv.resize(ocean, image.shape[1::-1], interpolation=cv.INTER_NEAREST)
    if previous is not None and previous.shape[:2] != image.shape[:2]:
        previous = cv.resize(previous, image.shape[1::-1], interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hue, sat, val = cv.split(hsv)
    diff = None
    if check_holes and previous is not None:
        # Reject moving camera frames before considering motion inside any opening.
        diff = cv.absdiff(val, previous)
        if np.mean(diff[44:300:3, 70:570:3] > 18) > .045:
            diff = None
    sample = (sat > 200) & (hue > 75) & (hue < 121) & (val > 36)
    sample[:40] = sample[300:] = False
    water = hue[sample & (ocean > 0)]
    if water.size < 1500:
        water = hue[sample]
    ref = int(np.median(water)) if water.size > 450 else 100
    found = []
    if top_down:
        # Blue-green edges can be much less saturated than the shaded core.
        blue = cv.inRange(hsv, (max(98, min(105, ref+4)), 85, 40), (128, 255, 255))
        blue[ocean != 0] = 0
        passes = [(False, blue)]
    else:
        b, g, r = cv.split(image.astype(np.int16))
        base = (b > 18) & ((b-r)*10 > 5*b) & (b > g) & (g*100 < r*100 + b*62)
        passes = [(near, (base & ((b-g)*30 >= (threshold-90)*(b-r))).astype(np.uint8))
                  for near, threshold in ((False, ref+10), (True, min(ref+7, 107)))]
    # Keep the surf and its immediate fringe out of both angled and overhead masks.
    fringe = cv.dilate(ocean, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
    for near, mask in passes:
        mask[fringe != 0] = 0
        mask[:31] = 0
        mask[133:233, 288:351] = 0
        for op, k in ((cv.MORPH_OPEN, 3 if top_down else 5), (cv.MORPH_CLOSE, 13)):
            mask = cv.morphologyEx(mask, op, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
        for box in cv.connectedComponentsWithStats(mask)[2][1:]:
            x, y, w, h, area = map(int, box)
            cx, foot = x+w//2, y+h
            if top_down:
                if not (29 <= w <= 165 and 22 <= h <= 135 and .5 < w/h < 2.7
                        and 88 <= foot <= 248 and abs(cx-320) <= 158
                        and area >= 560 and area > .33*w*h):
                    continue
            elif not (54 <= w <= 265 and 43 <= h <= 235 and 64 <= cx <= 580 and foot >= 110
                      and y+h/2 < 320 and .45 < w/h < 3 and area >= 1650 and area > .26*w*h):
                continue
            if not (.65 <= w/h <= 1.95 and area >= .43*w*h):
                continue
            if near and (area < 4000 or foot < 158 or w < 80 or h < 65):
                continue
            if any(hypot(cx-q.x, foot-q.y) < .6*w for q in found):
                continue
            rect = np.s_[y:foot, x:x+w]
            if np.mean(fringe[rect] != 0) > .07:
                continue
            # Require a saturated blue body and a brighter cyan/green cap on the same rock.
            body = cv.inRange(hsv[rect], (100, 135, 38), (128, 255, 205))
            body[mask[rect] == 0] = 0
            if cv.countNonZero(body) < .24*w*h:
                continue
            shade = cv.mean(val[rect], mask=body)[0]
            top = hsv[y:y+h//2, x+w//8:x+w-w//8]
            moss = cv.inRange(top, (59, 60, max(68, int(shade)+18)), (99, 255, 246))
            moss = cv.morphologyEx(moss, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if cv.countNonZero(moss) < .06*moss.size:
                continue
            if np.mean((sat[rect] < 58) & (val[rect] > 156)) > .09:
                continue
            opening = ()
            moving = cue = False
            if check_holes:
                y0 = foot - min(50, max(12, h//3))
                patch = val[y0:foot, x:x+w]
                dark = (patch < np.median(patch)*.56).astype(np.uint8)
                for hole in cv.connectedComponentsWithStats(dark)[2][1:]:
                    u, v, bw, bh, a = map(int, hole)
                    if not (7 <= bw <= min(52, w*.65) and 4 <= bh <= 32 and a >= 32
                            and a >= .36*bw*bh and 0 < u and u+bw < w and v+bh < len(patch)):
                        continue
                    opening = (x+u, y0+v, bw, bh)
                    area = np.s_[y0+v:y0+v+bh, x+u:x+u+bw]
                    warm = ((hue[area] < 22) | (hue[area] > 171)) & (sat[area] > 105) & (val[area] > 65)
                    antenna = 4 <= np.count_nonzero(warm) <= .3*bw*bh
                    if diff is not None:
                        local = np.mean(diff[area] > 25)
                        background = np.mean(diff[y:foot, x:x+w] > 18)
                        moving = background < .055 and .055 <= local <= .42 and local > 4*background
                    cue = bool(antenna or moving)
                    if cue:
                        break
            found.append(Reef(cx, foot, w, h, bool(opening), bool(moving),
                              hole_cue=cue, opening=opening))
    return found


@dataclass(frozen=True)
class Target:
    x: int
    y: int
    hot: bool
    alarm: bool
    age: int = 1
    box: tuple = ()
    kind: str = 'critter'
    conf: float = 0.
    source: str = 'cv'
    reef_id: int = 0
    reef: Reef | None = None
    vx: float = 0.
    vy: float = 0.

    @property
    def cls_only(self):
        return self.source == 'cls+shadow'

    def on_reef(self, rock):
        """Carry a measured entrance through brief occlusion without recentering it."""
        if self.reef is None:
            return replace(self, reef_id=rock.ident, reef=rock)
        x = rock.x + round((self.x-self.reef.x)*rock.width/self.reef.width)
        y = rock.y + round((self.y-self.reef.y)*rock.height/self.reef.height)
        bx, by, w, h = self.box
        return replace(self, reef_id=rock.ident, reef=rock, x=x, y=y,
                       box=(bx+x-self.x, by+y-self.y, w, h))

    @property
    def family(self):
        return self.kind.rsplit('_', 1)[0] if self.kind.startswith('lobster_') else self.kind

    @property
    def distance(self):
        return hypot(self.x-320, self.y-195)

    @property
    def actionable(self):
        if self.source == 'onnx' and self.kind.startswith('lobster_'):
            # A weak, unconfirmed posture must not start a long mouse hold.
            return self.age >= 2 or self.conf >= .55
        return (self.kind != 'critter' or self.age >= 2 or
                (self.source.startswith('onnx') and (self.conf >= .25 or self.distance <= 140)))


class BeachOnnxDetector:
    """Optional YOLOv8 detector. Model and session are shared across patrol resets."""
    LABELS = ('critter', 'lobster_lookback_calm', 'lobster_lookback_claw',
              'lobster_spin_away', 'lobster_spin_facing', 'hole_occupied', 'reef_rock')
    DEFAULT_THRESHOLDS = dict(zip(LABELS, (.25, .34, .34, .34, .34, .36, .45)))

    @property
    def has_reef_class(self):
        return self.session is not None and 'reef_rock' in self.labels

    def __init__(self, path=RESOURCE / 'model/beach/beach_det.onnx'):
        self.session = None
        self.labels = self.LABELS
        self.input_w, self.input_h = 640, 640
        self.class_thresholds = self.DEFAULT_THRESHOLDS.copy()
        try:
            if not path.is_file():
                return
            from tidekit.vision.ort_ctypes import create_ort_session
            meta = path.with_suffix('.meta.json')
            if not meta.is_file():
                meta = path.with_suffix('.onnx.meta.json')
            if meta.is_file():
                data = json.loads(meta.read_text(encoding='utf-8-sig'))
                size = data.get('input_size')
                if isinstance(size, list) and len(size) == 2 and size[0] == 640 and size[1] >= 360:
                    self.input_w, self.input_h = map(int, size)
                names = data.get('names', data.get('labels', self.LABELS))
                if isinstance(names, dict):
                    names = [names[str(i)] for i in range(len(names))]
                if (isinstance(names, (list, tuple)) and len(names) in (6, 7)
                        and set(names) == set(self.LABELS[:len(names)])):
                    self.labels = tuple(names)
                limits = data.get('class_thresholds', {})
                if isinstance(limits, list):
                    limits = dict(zip(self.labels, limits))
                if isinstance(limits, dict):
                    for i, name in enumerate(self.labels):
                        value = limits.get(name, limits.get(str(i)))
                        try:
                            limit = float(value)
                        except (TypeError, ValueError):
                            continue
                        if 0 < limit <= 1:
                            self.class_thresholds[name] = limit
            self._threshold_profile = None
            self.thresholds = self._thresholds_for(None)
            self.session = create_ort_session(path.read_bytes(), intra_op_threads=4)
        except Exception:
            self.session = None

    def _thresholds_for(self, profile):
        # Always start from the model metadata, never the previous environment's vector.
        limits = self.class_thresholds.copy()
        if profile is None:
            # Legacy callers cap the critter threshold even with an older sidecar.
            limits['critter'] = min(.25, limits['critter'])
        else:
            limits.update((k, v) for k, v in profile.onnx_thresholds.items() if v is not None)
        return np.array([limits[k] for k in self.labels], np.float32)

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    @staticmethod
    def _nms(items):
        if not items:
            return []
        keep = cv.dnn.NMSBoxes([item.box for item in items], [item.conf for item in items], 0., .45)
        return [items[int(i)] for i in np.asarray(keep).reshape(-1)]

    def detect(self, image, profile=None):
        if self.session is None:
            return None
        try:
            # The tracking image is always 640x360, so letterboxing has unit scale.
            pad_y = max(0, (self.input_h - 360) // 2)
            pad_bottom = max(0, self.input_h - 360 - pad_y)
            padded = cv.copyMakeBorder(image, pad_y, pad_bottom, 0, 0, cv.BORDER_CONSTANT, value=(114,)*3)
            blob = cv.dnn.blobFromImage(padded, 1/255., swapRB=True)
            rows = self.session.run(blob)[0]
            if rows.ndim != 2:
                raise ValueError('Invalid beach detector rank')
            if rows.shape[0] == 4 + len(self.labels) or (
                    rows.shape[1] != 4 + len(self.labels) and rows.shape[0] in (10, 11)):
                rows = rows.T
            nclasses = rows.shape[1] - 4
            if nclasses not in (6, 7):
                raise ValueError('Invalid beach detector classes')
            if nclasses != len(self.labels):
                # During model replacement the sidecar may be absent or from the other version.
                base = tuple(k for k in self.labels if k != 'reef_rock')
                self.labels = base + (('reef_rock',) if nclasses == 7 else ())
            if self._threshold_profile is not profile or self.thresholds.size != nclasses:
                self.thresholds = self._thresholds_for(profile)
                self._threshold_profile = profile
            body_min = (profile or DEFAULT_PROFILE).cls_thresholds['direct_body_min_conf']
            classes = rows[:, 4:].argmax(axis=1)
            scores = rows[np.arange(len(rows)), 4 + classes]
            valid = np.flatnonzero((scores >= self.thresholds[classes]) & np.isfinite(rows).all(axis=1))
            targets, reefs = [], []
            for i in valid:
                cx, cy, w, h = map(float, rows[i, :4])
                cy -= pad_y
                kind = self.labels[classes[i]]
                if kind == 'reef_rock':
                    if not (40 <= cx <= 600 and 40 <= cy <= 345):
                        continue
                else:
                    if not (32 <= cx <= 608 and 32 <= cy <= 328):
                        continue
                    if 292 <= cx <= 348 and 150 <= cy <= 228:
                        if kind == 'hole_occupied':
                            if scores[i] < body_min:
                                continue
                        elif cy >= 155:
                            continue
                x0, y0 = max(0, round(cx-w/2)), max(0, round(cy-h/2))
                x1, y1 = min(640, round(cx+w/2)), min(360, round(cy+h/2))
                if x1-x0 < 3 or y1-y0 < 3:
                    continue
                if kind == 'reef_rock':
                    reefs.append(Reef((x0+x1)//2, y1, x1-x0, y1-y0,
                                      source='onnx', conf=float(scores[i])))
                    continue
                alarm = kind in ('lobster_lookback_claw', 'lobster_spin_facing')
                targets.append(Target(round(cx), round(cy), kind != 'critter', alarm,
                                      box=(x0, y0, x1-x0, y1-y0), kind=kind,
                                      conf=float(scores[i]), source='onnx'))
            # A hole can overlap its parent rock. Suppress duplicates independently.
            return self._nms(targets), self._nms(reefs)
        except Exception:
            self.close()
            return None


class BeachStateClassifier:
    LABELS = ('hole_empty', 'hole_occupied', 'lookback_calm', 'lookback_claw', 'rush_shrimp')

    def __init__(self, path=RESOURCE / 'model/beach/beach_state_cls.onnx'):
        self.session = None
        self.labels = self.LABELS
        try:
            if not path.is_file():
                return
            from tidekit.vision.ort_ctypes import create_ort_session
            meta = path.with_suffix('.meta.json')
            if meta.is_file():
                names = json.loads(meta.read_text(encoding='utf-8-sig')).get('names')
                if isinstance(names, dict):
                    names = [names[str(i)] for i in range(len(names))]
                if names and len(names) == len(self.LABELS) and set(names) == set(self.LABELS):
                    self.labels = tuple(names)
            self.session = create_ort_session(path.read_bytes(), intra_op_threads=2)
        except Exception:
            self.session = None

    @property
    def ready(self):
        return self.session is not None

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    def _classify(self, frame, cx, cy, half):
        if self.session is None or frame is None:
            return None
        try:
            cx, cy = round(cx), round(cy)
            crop = frame[max(0, cy-half):min(720, cy+half), max(0, cx-half):min(1280, cx+half)]
            if not crop.size:
                return None
            patch = cv.resize(crop, (128, 128), interpolation=cv.INTER_AREA)
            blob = cv.dnn.blobFromImage(patch, 1/255., swapRB=True)
            scores = self.session.run(blob).reshape(-1)
            if scores.size != len(self.labels) or not np.isfinite(scores).all():
                return None
            if scores.min() < 0 or not .95 <= scores.sum() <= 1.05:
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
            idx = int(scores.argmax())
            return self.labels[idx], float(scores[idx])
        except Exception:
            self.close()
            return None

    def classify_rock_hole(self, frame720, rock):
        half = max(44, min(92, round(rock.width*.85)))
        return self._classify(frame720, rock.x*2, (rock.y-rock.height*.18)*2, half)

    def classify_shrimp(self, frame720, target):
        half = max(48, min(96, round(max(target.box[2:])*1.8)))
        return self._classify(frame720, target.x*2, target.y*2, half)


class Tracks:
    def __init__(self, top_down=False, detector=None, classifier=None):
        self.top_down = top_down
        self.detector = detector
        self.classifier = classifier
        self.rocks = []
        self.serial = 0
        self._profile = None
        self._rain_positions = []
        self.target = self.prev = None
        self.targets = []
        self.last_hole_cls = None
        self.hole_scores = ()
        self.hole_evidence = {}

    @property
    def backend(self):
        return 'onnx' if self.detector and self.detector.session is not None else 'cv'

    @property
    def cls_status(self):
        return 'on' if self.classifier and self.classifier.ready else 'off'

    def _refine(self, frame, image, found, inspect_reef, reframing, profile=None):
        limits = (profile or DEFAULT_PROFILE).cls_thresholds
        visible = [r for r in self.rocks if not r.missed]
        checked = {}
        direct = set()
        previous, evidence = self.hole_evidence, {}
        refined = []
        inspecting = inspect_reef is not None
        enabled = frame is not None and self.cls_status == 'on'

        def check(rock):
            if rock not in checked:
                result = self.classifier.classify_rock_hole(frame, rock) if enabled else None
                label, conf = checked[rock] = result or (None, 0.)
                empty = label == 'hole_empty' and conf >= limits['hole_empty_min']
                veto = label == 'hole_empty' and conf >= limits['hole_empty_veto']
                prior = previous.get(rock.ident, {})
                evidence[rock.ident] = dict(label=label, score=round(conf, 3), hits=0,
                                            empty=prior.get('empty', 0)+1 if empty else 0,
                                            strong_empty=prior.get('strong_empty', 0)+1 if veto else 0)
            return checked[rock]

        for t in found:
            if t.kind == 'hole_occupied':
                def distance(r):
                    return hypot(r.x-t.x, r.y-r.height*.18-t.y)
                parents = [r for r in visible if abs(r.x-t.x) <= r.width*.5+12
                           and r.y-r.height*.65-8 <= t.y <= r.y+18]
                rock = min(parents, key=distance, default=None)
                if rock is None:
                    continue
                opening = _rock_opening(image, rock, profile)
                if opening is None:
                    continue
                ox, oy, _ = opening
                if hypot(t.x-ox, t.y-oy) > max(22, rock.width*.34):
                    continue
                t = t.on_reef(rock)
                direct.add(rock.ident)
                label, conf = check(rock)
                if (label == 'hole_empty' and conf >= limits['hole_empty_veto']
                        and t.conf < limits['direct_empty_override']):
                    continue
                # Count raw sightings too. A first-frame candidate has not yet reached
                # self.targets, so looking there alone can never confirm it without CLS.
                last = previous.get(rock.ident, {}).get('direct')
                evidence[rock.ident]['direct'] = (t.x, t.y)
                dual = label == 'hole_occupied' and conf >= limits['hole_dual_min']
                stable = last is not None and hypot(last[0]-t.x, last[1]-t.y) <= 48
                if not dual and t.source != 'cv' and (t.conf < limits['direct_min_conf'] or not stable):
                    continue
                if dual and t.source == 'onnx':
                    t = replace(t, age=2, source='onnx+cls')
            # The posture model has no ordinary critter class, even for large boxes.
            elif enabled and t.kind.startswith('lobster_'):
                label, conf = self.classifier.classify_shrimp(frame, t) or (None, 0.)
                rush = label == 'rush_shrimp' and conf >= limits['rush_min'] and t.box[2]*t.box[3] >= 520
                if rush or (conf >= limits['lookback_min'] and label in ('lookback_calm', 'lookback_claw')):
                    kind = label if label == 'rush_shrimp' else 'lobster_' + label
                    t = replace(t, kind=kind, hot=True, alarm=label != 'lookback_calm',
                                source='onnx+cls', conf=conf)
            refined.append(t)

        # Rebuild streaks on each frame. A missed, clipped or low-scoring observation breaks a run.
        radius = 320 if inspecting else 205
        nearby = [r for r in visible if enabled and not reframing and r.complete
                  and r.ident not in direct and hypot(r.x-320, r.y-175) <= radius]
        for r in sorted(nearby, key=lambda r: (inspecting and r.ident != inspect_reef.ident,
                                               hypot(r.x-320, r.y-175)))[:2]:
            label, conf = check(r)
            if label != 'hole_occupied' or conf < limits['hole_occ_min']:
                continue
            opening = _rock_opening(image, r, profile)
            item = evidence[r.ident]
            item['shadow'] = opening is not None
            if not opening:
                continue
            x, y, box = opening
            offset = ((x-r.x)/r.width, (y-r.y)/r.height)
            prior = previous.get(r.ident, {})
            ox, oy = prior.get('offset', offset)
            stable = hypot(offset[0]-ox, offset[1]-oy) <= .18
            hits = prior.get('hits', 0)+1 if stable else 1
            item.update(hits=hits, offset=offset, center=(x, y))
            if hits >= 2:
                refined.append(Target(x, y, True, False, age=hits, box=box, kind='hole_occupied',
                                      conf=conf, source='cls+shadow', reef_id=r.ident, reef=r))
        self.hole_evidence = evidence
        self.hole_scores = tuple((label, round(conf, 3), r.x, r.y)
                                 for r, (label, conf) in checked.items() if label is not None)
        self.last_hole_cls = self.hole_scores[0] if self.hole_scores else None
        return refined

    def confirm_rain_spots(self, found, settings, *, moving=False):
        """Only uncorroborated, weak CV spots need another stationary frame."""
        from tidekit.vision.env_optical_features import match_positions
        frames = settings.cv_candidates.get('cv_confirm_frames', 1)
        if settings.name != 'day_rain' or frames <= 1:
            self._rain_positions = []
            return found
        support = [t for t in found if t.source.startswith('onnx')]
        weak = [t for t in found if t.source == 'cv' and t.kind == 'critter'
                # The ONNX path also admits purely CV hot supplements from .70.
                and not (t.hot and t.conf >= .85)
                and not any(hypot(t.x-q.x, t.y-q.y) <= 12 for q in support)]
        if moving:
            self._rain_positions = []
            return [t for t in found if t not in weak]
        self._rain_positions = match_positions(self._rain_positions, [(t.x, t.y) for t in weak], 12)
        hidden = {id(t) for t, (_, _, n) in zip(weak, self._rain_positions) if n < frames}
        # The first real match counts towards the existing actionable age gate.
        confirmed = {id(t) for t, (_, _, n) in zip(weak, self._rain_positions) if n >= frames}
        return [replace(t, age=max(t.age, frames)) if id(t) in confirmed else t
                for t in found if id(t) not in hidden]

    def clear(self):
        self._rain_positions = []
        self.target = self.prev = None
        self.rocks, self.targets = [], []
        self.last_hole_cls = None
        self.hole_scores = ()
        self.hole_evidence = {}

    def update(self, image, ocean, *, frame720=None, in_shoal=False, shoal_mask=None,
               surf_mask=None, inspect_reef=None, reframing=False, profile=None, moving=False):
        if not in_shoal:
            # Do not carry stale wave/rock tracks back onto sand.
            self.clear()
            return self.rocks, None, self.targets

        if profile is not self._profile:
            # Keep reef identities, but do not combine evidence across lighting thresholds.
            self._profile = profile
            self._rain_positions = []
            self.hole_evidence = {}
            self.prev = self.target = None
            self.targets = []
        result = None
        if self.backend == 'onnx':
            result = self.detector.detect(image, profile=profile) if profile is not None else self.detector.detect(image)
        settings = profile or DEFAULT_PROFILE
        found, visible = result if result is not None else (None, [])
        if result is None or not self.detector.has_reef_class:
            visible = detect_reefs(image, ocean if surf_mask is None else surf_mask,
                                   self.prev, top_down=self.top_down, check_holes=found is None)
        old, self.rocks = self.rocks, []
        for rock in visible:
            distance = lambda q: hypot(q.x-rock.x, q.y-rock.y) + abs(q.width-rock.width)*.35
            prior = min(old, key=distance, default=None)
            if prior and distance(prior) < max(52, rock.width*.65):
                old.remove(prior)
                rock = replace(rock, seen=prior.seen+1, ident=prior.ident)
            else:
                self.serial += 1
                rock = replace(rock, ident=self.serial)
            self.rocks.append(rock)
        self.rocks.extend(replace(q, missed=q.missed+1) for q in old if q.missed < 2 and q.seen >= 2)
        if shoal_mask is None:
            hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
            green = cv.inRange(hsv, settings.shoal_hsv['lower'], settings.shoal_hsv['upper'])
            shoal_mask = cv.dilate(green, cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 19)))
            shoal_mask[ocean != 0] = 0
        if found is None:
            self.prev = cv.extractChannel(cv.cvtColor(image, cv.COLOR_BGR2HSV), 2)
            found = self._candidates(image, ocean, shoal_mask, settings)
            for r in self.rocks:
                if not r.missed and r.seen >= 3 and r.shadow and r.hole_cue:
                    x, y, w, h = r.opening
                    found.append(Target(x+w//2, y+h//2, True, False, age=r.seen,
                                        box=r.opening, kind='hole_occupied', reef_id=r.ident))
        else:
            self.prev = None
            core = cv.erode(ocean, np.ones((13, 13), np.uint8))
            found = [t for t in found if t.kind == 'hole_occupied' or not core[t.y, t.x]]
            onnx_targets = tuple(found)
            if self.top_down:
                # The nameplate sits just above the avatar mask. Allow a track to
                # cross it for one frame, never seed or sustain a track on the text.
                def on_name(t):
                    return t.kind == 'critter' and 301 <= t.x <= 339 and 139 <= t.y < 155

                found = [t for t in found if not on_name(t) or any(
                    q.kind == 'critter' and q.source == 'onnx' and not on_name(q)
                    and hypot(t.x-q.x, t.y-q.y) <= 40 for q in self.targets)]

        found = self._refine(frame720, image, found, inspect_reef, reframing, settings)

        if result is not None:
            # Keep CV supplements separate from ONNX until the duplicate check finishes.
            extra = []
            for t in self._candidates(image, core, shoal_mask, settings):
                if not t.hot or t.conf < settings.cv_candidates['hot_min_conf']:
                    continue
                if any(hypot(t.x-q.x, t.y-q.y) < 36 for q in onnx_targets):
                    continue
                if any(not r.missed and abs(t.x-r.x) <= r.width/2 and r.y-r.height <= t.y <= r.y
                       for r in self.rocks):
                    continue
                extra.append(t)
            found.extend(extra)

        if settings.name == 'day_rain':
            found = self.confirm_rain_spots(found, settings, moving=moving or reframing)

        # Match each previous detection once. Posture changes keep the same identity.
        old = self.targets.copy()
        tracked = []
        for obj in found:
            same = [t for t in old if t.family == obj.family
                    and (not obj.reef_id or not t.reef_id or t.reef_id == obj.reef_id)
                    and (obj.source != 'cv' or t.source == 'cv')]
            def predicted_distance(t):
                px = t.x + max(-18., min(18., t.vx))
                py = t.y + max(-18., min(18., t.vy))
                return hypot(px-obj.x, py-obj.y)
            prior = min(same, key=predicted_distance, default=None)
            match_radius = 82 if obj.source.startswith('onnx') else 64
            if prior and predicted_distance(prior) <= match_radius:
                old.remove(prior)
                dx, dy = obj.x-prior.x, obj.y-prior.y
                obj = replace(obj, age=max(obj.age, prior.age+1),
                              vx=max(-20., min(20., dx*.58+prior.vx*.42)),
                              vy=max(-20., min(20., dy*.58+prior.vy*.42)))
            tracked.append(obj)
        def priority(t):
            continuing = (self.target is not None and t.family == self.target.family
                          and hypot(t.x-self.target.x, t.y-self.target.y) <= 64)
            return (t.kind != 'critter', t.actionable, continuing, t.source.startswith('onnx'),
                    t.age >= 2, t.hot, round(t.conf, 1), -t.distance)

        self.targets = sorted(tracked, key=priority, reverse=True)
        self.target = self.targets[0] if self.targets else None
        return self.rocks, self.target, self.targets

    def _candidates(self, image, ocean, shoal_mask, profile=None):
        cfg = (profile or DEFAULT_PROFILE).cv_candidates
        left, upper, right, bottom = (105, 55, 535, 285) if self.top_down else (230, 68, 410, 196)
        window = np.s_[upper:bottom, left:right]
        roi = image[window]
        hue, sat, val = cv.split(cv.cvtColor(roi, cv.COLOR_BGR2HSV))
        # Keep brightly coloured shells and crabs while rejecting white foam and snow.
        glare = (val >= cfg['glare_val']) & (sat < cfg['glare_sat'])
        valid = ((ocean[window] == 0) & ~glare
                 & ~((hue > 110) & (hue < 164) & (sat > 75)))
        wet = shoal_mask[window] != 0
        valid[125-upper:238-upper, 288-left:353-left] = False
        valid[162-upper:242-upper, 275-left:361-left] = False
        for q in self.rocks:
            if q.missed or q.y+4 <= upper or q.y-q.height-4 >= bottom:
                continue
            x0, x1 = q.x-left-q.width//2-3, q.x-left+q.width//2+3
            if x1 > 0 and x0 < right-left:
                valid[max(0, q.y-q.height-upper-4):q.y-upper+4, max(0, x0):x1] = False
        warm = ((hue <= 22) | (hue >= 173)) & (sat > cfg['warm_sat']) & (val > cfg['warm_val']) & valid
        delta = cv.absdiff(roi, cv.GaussianBlur(roi, (21, 21), 5))
        b, g, r = cv.split(delta)
        contrast = cv.max(cv.max(b, g), r)
        mask = cv.morphologyEx(((warm | (contrast > 29)) & valid).astype(np.uint8),
                               cv.MORPH_CLOSE, np.ones((3, 4), np.uint8))
        choices = []
        for component in cv.connectedComponentsWithStats(mask)[2][1:]:
            x, y, w, h, a = map(int, component)
            if not (8 <= w <= 42 and 4 <= h <= 32 and .8 <= w/h <= 4.5 and 22 <= a < 800):
                continue
            cx, cy = x+w//2, y+h//2
            rect = np.s_[y:y+h, x:x+w]
            if not valid[cy, cx] or not (wet[cy, cx] or wet[rect].mean() >= .6):
                continue
            if np.mean(glare[rect]) > .07 or np.mean(valid[rect]) < .8:
                continue
            density = a / (w*h)
            hot = np.count_nonzero(warm[rect]) >= max(18, .18*a)
            if hot:
                if density < .35:
                    continue
            elif a < 42 or density < .56 or np.mean(contrast[rect] >= 43) < .2:
                continue
            patch = warm[max(0, cy-31):cy+32, max(0, cx-38):cx+39].astype(np.uint8)
            clusters = cv.connectedComponentsWithStats(patch)[2][1:, 4]
            if np.count_nonzero(clusters >= 10) >= 3 or patch.sum() > max(130, 2.5*a):
                continue
            score = min(.99, .48*density + .32*hot + .2*min(1., a/110))
            choices.append(Target(cx+left, cy+upper, hot, False,
                                  box=(x+left, y+upper, w, h), conf=score))
        return choices
