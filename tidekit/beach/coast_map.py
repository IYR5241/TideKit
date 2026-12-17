"""Match the shared outer coastline and track observed coverage for this run."""
import json
from math import hypot

import cv2 as cv
import numpy as np

from tidekit.core.runtime import RESOURCE


class IslandCoastMap:
    def __init__(self, root=RESOURCE / 'model/beach'):
        self.ready = False
        self.lap = 1
        self.visited_waypoints = set()
        self.visited_reefs = set()
        self.visited_zones = set()
        self.waypoints = self.reefs = self.zones = ()
        self.anchor = None
        try:
            path = root / 'island_coast_map.json'
            png = root / 'island_coast_template.png'
            if not path.is_file() or not png.is_file():
                return
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            self.template = cv.imdecode(np.fromfile(png, np.uint8), cv.IMREAD_COLOR)
            if self.template is None or self.template.shape[1::-1] != tuple(data['canvas_wh']):
                return
            self.roi = tuple(data['map_1280_viewport_roi'])
            self.scale = float(data['template_scale_vs_1280'])
            self.pier = tuple(data['pier_center'])
            self.zones = data['zones']
            self.waypoints = data['waypoints']
            self.reefs = data['reefs']
            self.ready = bool(self.waypoints and self.zones)
        except (OSError, KeyError, TypeError, ValueError, cv.error):
            self.ready = False

    @property
    def coverage_pct(self):
        return len(self.visited_waypoints) / max(1, len(self.waypoints))

    @property
    def remaining_reefs(self):
        return len(self.reefs) - len(self.visited_reefs)

    def record_visit(self, gx, gy):
        if not self.ready:
            return self.coverage_pct
        for name, distance in self._distances(gx, gy).items():
            if distance == 0:
                self.visited_zones.add(name)
        for p in self.waypoints:
            if hypot(gx-p['x'], gy-p['y']) <= 85:
                self.visited_waypoints.add(p['idx'])
        for r in self.reefs:
            if hypot(gx-r['x'], gy-r['y']) <= 65:
                self.visited_reefs.add(r['id'])
        if self.coverage_pct >= .90:
            self.lap += 1
            self.visited_waypoints.clear()
            self.visited_reefs.clear()
            self.visited_zones.clear()
        return self.coverage_pct

    def _distances(self, gx, gy):
        distances = {}
        for zone in self.zones:
            x, y, w, h = zone['bbox']
            distances[zone['name']] = hypot(max(x-gx, 0, gx-x-w), max(y-gy, 0, gy-y-h))
        return distances

    def _progress(self, distances):
        unseen = (name for name in distances if name not in self.visited_zones)
        next_zone = min(unseen, key=distances.get, default=None)
        return dict(next_zone=next_zone, remaining_reefs=self.remaining_reefs,
                    next_distance=round(distances[next_zone], 1) if next_zone else None)

    def accept_anchor(self, match):
        # Only the foreground loop commits observations, after worker matching finishes.
        gx, gy = match['gx'], match['gy']
        self.record_visit(gx, gy)
        self.anchor = dict(match, **self._progress(self._distances(gx, gy)))
        return self.anchor

    def encode_viewport(self, frame1280):
        x, y, w, h = self.roi
        view = cv.resize(frame1280[y:y+h, x:x+w], (round(w*self.scale), round(h*self.scale)),
                         interpolation=cv.INTER_AREA)
        hsv = cv.cvtColor(view, cv.COLOR_BGR2HSV)
        # Same HSV classes and BGR codes as the universal_coast_v1 panorama.
        grass = cv.inRange(hsv, (28, 75, 70), (72, 255, 255))
        closed = cv.morphologyEx(grass, cv.MORPH_CLOSE, np.ones((41, 41), np.uint8))
        contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        interior = np.zeros_like(grass)
        if contours:
            cv.drawContours(interior, [max(contours, key=cv.contourArea)], -1, 255, -1)
            interior = cv.erode(interior, np.ones((7, 7), np.uint8))
        outer = interior == 0
        deep = cv.inRange(hsv, (95, 110, 0), (122, 255, 255))
        sand = cv.inRange(hsv, (5, 28, 120), (26, 145, 255))
        shoal = cv.inRange(hsv, (82, 120, 115), (99, 255, 255))
        shoal[~outer] = 0
        shoal = cv.morphologyEx(shoal, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
        shoal = cv.morphologyEx(shoal, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        _, ids, stats, _ = cv.connectedComponentsWithStats(shoal)
        shoal = (ids != 0) & (stats[ids, cv.CC_STAT_AREA] >= 900)
        encoded = np.zeros_like(view)
        encoded[deep != 0] = (180, 70, 20)
        encoded[shoal] = (200, 210, 40)
        encoded[sand != 0] = (140, 140, 220)
        wood = cv.inRange(hsv, (15, 85, 145), (32, 255, 255))
        wood[~outer] = 0
        wood = cv.morphologyEx(wood, cv.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        # The viewport has no known global Y yet. Require the pier to touch coastal water.
        water = cv.dilate((shoal | (deep != 0)).astype(np.uint8), np.ones((9, 9), np.uint8))
        for c in cv.findContours(wood, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(c) >= 1200 and water[c[:, 0, 1], c[:, 0, 0]].any():
                cv.drawContours(encoded, [c], -1, (40, 220, 250), -1)
        encoded[~outer] = 0
        mask = np.any(encoded, axis=2).astype(np.uint8)*255
        return encoded, mask

    def locate_global(self, map_frame1280, player_xy_1280):
        if not self.ready or map_frame1280 is None or player_xy_1280 is None:
            return None
        frame = map_frame1280
        if frame.shape[:2] != (720, 1280):
            frame = cv.resize(frame, (1280, 720), interpolation=cv.INTER_AREA)
        encoded, mask = self.encode_viewport(frame)
        if cv.countNonZero(mask) < 900 or max(cv.meanStdDev(encoded, mask=mask)[1].flat) < 5:
            return None
        scores = cv.matchTemplate(self.template, encoded, cv.TM_CCOEFF_NORMED, mask=mask)
        scores[~np.isfinite(scores) | (scores > 1.001)] = -1.
        _, score, _, (ox, oy) = cv.minMaxLoc(scores)
        if score < .35:
            return None
        gx = round(ox + (player_xy_1280[0]-self.roi[0])*self.scale)
        gy = round(oy + (player_xy_1280[1]-self.roi[1])*self.scale)
        if not (0 <= gx < self.template.shape[1] and 0 <= gy < self.template.shape[0]):
            return None
        distances = self._distances(gx, gy)
        nearest = min(distances, key=distances.get)
        zone = nearest if distances[nearest] == 0 else 'sand'
        if hypot(gx-self.pier[0], gy-self.pier[1]) < 68:
            zone = 'pier'
        return dict(gx=gx, gy=gy, zone=zone, confidence=round(score, 4),
                    nearest_distance=round(distances[nearest], 1), **self._progress(distances))
