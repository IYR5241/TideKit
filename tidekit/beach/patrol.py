"""Pure planning on 720p coast geometry and 360p tracked objects."""
from dataclasses import dataclass, replace
from math import atan2, hypot, radians

import cv2 as cv
import numpy as np

from tidekit.beach.env import DEFAULT_PROFILE
from tidekit.beach.vision import Tracks
from tidekit.coastal.ai import analyze_pier_obstacle, get_coastal_segmenter
from tidekit.coastal.vision import (coastal_scene_motion, detect_ocean_side,
                            extend_ocean_with_surf, plan_coastal_contour_2d)


@dataclass(frozen=True)
class Move:
    state: str
    keys: tuple = ()
    yaw: int = 0
    sprint: bool = False
    hold: bool = False
    deadline: float = 0.


def clamp(x, limit):
    return max(-limit, min(limit, x))


def _contour_2d_steer_step(ocean_side, bearing_deg, last_bearing_deg):
    b, prev = float(bearing_deg), float(last_bearing_deg)
    crossing = prev * b < 0
    if abs(b) > 60:
        seaward = (ocean_side == 'left' and b < 0) or (ocean_side == 'right' and b > 0)
        dx = clamp(round(b * 1.05), 65) if crossing else clamp(round(b * 1.55), 100)
        return True, seaward, dx
    if abs(b) <= 6.0:
        return False, False, 0
    if crossing:
        gain, cap = .85, 42
    elif abs(b) >= 16 and prev * b > 0:
        gain, cap = 1.48, 72
    else:
        gain, cap = 1.28, 72
    return False, False, clamp(round(b * gain), cap)


def shoal_width(green, sea, side):
    """Median width of contiguous shallow green water inland of the drop-off."""
    widths = []
    step = 1 if side == 'left' else -1
    for y in range(78, 273, 12):
        xs = np.flatnonzero(sea[y, ::step])
        if not len(xs):
            continue
        strip = green[y, ::step][xs[-1]+1:xs[-1]+221]
        # Allow for foam or a thin gap immediately inside the shelf.
        starts = np.flatnonzero(strip[:35])
        if len(starts):
            end = np.flatnonzero(strip[starts[0]:] == 0)
            widths.append(2 * (end[0] if len(end) else len(strip)-starts[0]))
        else:
            widths.append(0)
    return float(np.median(widths)) if widths else 0.


class BeachPatrol:
    def __init__(self, strategy='balanced', view='top_down', patrol_only=False, detector=None,
                 classifier=None):
        self.strategy, self.view, self.only = strategy, view, patrol_only
        self.env_profile = None
        self._rain_moving = self._rain_gap = False
        self.tracks = Tracks(top_down=view == 'top_down', detector=detector, classifier=classifier)
        self.map_sand_boost = False
        self.clear_ticks = 0
        self.in_shoal = False
        self.green_ratio = 0.
        self.pixels = 0
        self.last_mode = 'init'
        self.scene = None
        self.side = self.prev = self.lost = self.stalled = None
        self.width = self.last_bearing_deg = self.pier_until = 0.
        self.last_lane_yaw = 0
        self.pivot_sign = self.pivot_pending = 0
        self.pivot_damp_until = 0.
        self.pivot_since = None
        self.pivot_step_until = 0.
        self.pivot_step = ()
        self.offset = 80.
        self.band_start = None
        self.inner_band = False
        self.soft_brakes = 0
        self.pier_seen = 0
        self.pier_payload = None
        self.cool = []
        self.inspected_reefs = {}
        self.inspect_cooldown = 0.
        self.inspect_reef = None
        self.inspect_phase = None
        self.inspect_yaw_accum = 0
        self.inspect_start = self.inspect_seen = self.inspect_sweep = 0.
        self.inspect_direction = 1
        self.inspect_vector = None
        self.focus = None
        self.focus_start = self.focus_seen = 0.
        self.rush_wait_start = None
        self.hole_until = self.wait_until = self.post_catch_until = 0.
        self.hole_wait_start = None
        self.hole_phase = self.hole_stand = self.hole_exit = None
        self.hole_adjust = ()
        self.hole_adjust_until = 0.
        self.avoid_start = self.avoid_side = None
        self.avoid_seen = self.escape_until = self.reef_until = 0.
        self.last = None
        self.walking = False

    @property
    def zone(self):
        return 'shoal' if self.in_shoal else 'sand'

    def cool_hole(self, target, now):
        self.hole_until = now + 6.
        self.cool.append((target, self.hole_until))
        if target.reef is not None:
            self.remember_reef(target.reef, now)
        self.inspect_cooldown = max(self.inspect_cooldown, now + 2.5)

    def finish_focus(self, now, timeout=False, reason=None):
        if self.focus and self.focus.kind == 'hole_occupied':
            self.hole_exit = (self.focus.reef_id, reason or ('timeout' if timeout else 'interrupted'),
                              self.hole_phase, round(now-self.focus_start, 2))
            if timeout or self.wait_until:
                self.cool_hole(self.focus, now)
        elif self.focus and timeout:
            self.cool.append((self.focus, now + 4))
        self.focus = None
        self.rush_wait_start = None
        self.wait_until = 0.
        self.hole_wait_start = None
        self.hole_phase = self.hole_stand = None
        self.hole_adjust = ()
        self.hole_adjust_until = 0.

    def finish_avoid(self, now):
        if self.avoid_start is not None:
            self.avoid_start = None
            self.reef_until = now + 7

    def remember_reef(self, rock, now):
        self.inspected_reefs[rock.ident] = (rock.x, rock.y, rock.width, now + 60., now)

    def finish_inspect(self, now):
        rock = self.inspect_reef
        if rock is not None:
            self.remember_reef(rock, now)
            self.inspect_cooldown = now + 2.5
            self.inspect_reef = self.inspect_vector = None
            self.stalled = None
        self.inspect_phase = 'back-restore' if self.inspect_yaw_accum else None

    def restore_inspect(self, now):
        self.finish_inspect(now)
        yaw = -self.inspect_yaw_accum
        self.inspect_yaw_accum = 0
        self.inspect_phase = None
        self.prev = None
        self.tracks.clear()
        return Move('inspect-restore', yaw=yaw)

    def turn_for_peek(self, now):
        self.inspect_phase = 'back-turn'
        self.inspect_start = now
        self.remember_reef(self.inspect_reef, now)
        turn_px = self.inspect_direction * 1536
        self.inspect_yaw_accum += turn_px
        self.prev = self.stalled = None
        self.tracks.clear()
        return Move('inspect-turn', yaw=turn_px)

    def frame_back(self, rocks, now):
        # Tracks are new after the turn. Use the nearest plausible body even on frame one.
        rock = min((r for r in rocks if not r.missed and r.width >= 32
                    and hypot(r.x-320, r.y-175) <= 320),
                   key=lambda r: hypot(r.x-320, r.y-r.height*.35-195), default=None)
        if self.inspect_phase == 'back-turn':
            self.inspect_start = now
            self.inspect_phase = 'back-frame'
        if self.inspect_phase == 'back-frame':
            cramped = (rock is None or not rock.complete or rock.y > 295 or
                       hypot(rock.x-320, rock.y-rock.height*.35-195) < rock.width*.45+22)
            if cramped and now-self.inspect_start < .30:
                return Move('inspect-reframe', ('backward',))
            # Stop first. Save event_peek only on a fresh, scored frame.
            self.inspect_phase = 'back-settle'
            return Move('inspect-settle')
        if self.inspect_phase == 'back-settle':
            self.inspect_phase = 'back-peek'
            self.inspect_start = now
        if rock is not None and rock.complete:
            self.inspect_reef = rock
        return None

    def unvisited(self, r):
        # A screen coordinate is useful for brief track loss, not as a world position.
        return r.ident not in self.inspected_reefs and not any(
            (self.last or 0.) - seen <= 5. and hypot(x-r.x, y-r.y) <= 75
            for x, y, _, _, seen in self.inspected_reefs.values())

    def update_inspected_reefs(self, visible, now):
        self.inspected_reefs = {k: v for k, v in self.inspected_reefs.items() if v[3] > now}
        visible_ids = {r.ident for r in visible}
        for r in visible:
            if r.ident not in self.inspected_reefs and not self.inspect_yaw_accum:
                # Transfer the remaining cooldown across a short identification gap only.
                nearby = [(hypot(r.x-x, r.y-y), k) for k, (x, y, w, _, seen)
                          in self.inspected_reefs.items() if k not in visible_ids
                          and now-seen <= 1.5 and abs(w-r.width) <= max(12, w*.3)]
                if nearby:
                    distance, old_id = min(nearby)
                    if distance <= 50:
                        self.inspected_reefs[r.ident] = self.inspected_reefs.pop(old_id)
            if r.ident in self.inspected_reefs:
                expiry = self.inspected_reefs[r.ident][3]
                self.inspected_reefs[r.ident] = (r.x, r.y, r.width, expiry, now)

    def inspect(self, visible, now):
        previous = self.inspect_reef
        if previous is None:
            if not self.in_shoal or self.only or now < self.inspect_cooldown:
                return None
            candidates = []
            for r in visible:
                if (r.missed or r.seen < 3 or r.width < 48 or r.height < 36
                        or not 95 <= r.y <= 255 or abs(r.x-320) > 165):
                    continue
                if not self.unvisited(r):
                    continue
                candidates.append(r)
            rock = min(candidates, key=lambda r: hypot(r.x-320, r.y-r.height*.35-195), default=None)
            if rock is None:
                return None
            self.inspect_start = self.inspect_seen = now
            self.inspect_phase = 'front-check'
            self.inspect_direction = 1 if rock.x >= 320 else -1
            self.inspect_sweep = 0.
            self.inspect_vector = self.stalled = None
        else:
            rock = next((r for r in visible if r.ident == previous.ident), None)
            if rock is None:
                # Keep the last tangent through brief avatar occlusion or a changed track ID.
                rock = min((r for r in visible if abs(r.width-previous.width) < 28),
                           key=lambda r: hypot(r.x-previous.x, r.y-previous.y), default=None)
                if rock is None or hypot(rock.x-previous.x, rock.y-previous.y) > 54:
                    if now - self.inspect_seen > .45:
                        if self.inspect_phase == 'orbit-back' and (
                                previous.y >= 255 or self.inspect_sweep >= radians(90)):
                            return self.turn_for_peek(now)
                        self.finish_inspect(now)
                        return None
                    rock = previous
            if rock is not previous:
                self.inspect_seen = now
        self.inspect_reef = rock
        if self.inspect_phase == 'front-check':
            if now - self.inspect_start < .35:
                return Move('inspect-front')
            self.inspect_phase = 'orbit-back'
            self.inspect_start = now
        # Radial unit vector from the reef to the player in screen coordinates.
        dx, dy = 320-rock.x, 195-(rock.y-rock.height*.35)
        distance = hypot(dx, dy)
        ux, uy = (dx/distance, dy/distance) if distance > 1 else (0., 1.)
        direction = self.inspect_direction
        if self.inspect_vector:
            px, py = self.inspect_vector
            delta = atan2(px*uy-py*ux, px*ux+py*uy)
            if abs(delta) < radians(65):
                self.inspect_sweep += direction * delta
            if self.inspect_sweep >= radians(140) and uy < -.45:
                return self.turn_for_peek(now)
        # When starting beside a rock, the far side can be reached before a 140° sweep.
        if ((uy < -.85 and self.inspect_sweep >= radians(65)) or
                now-self.inspect_start >= 1.95):
            return self.turn_for_peek(now)
        self.inspect_vector = ux, uy
        radius = rock.width*.65 + 48
        radial = clamp((radius-distance) / (radius*.38), 2.)
        vx, vy = radial*ux - direction*uy, radial*uy + direction*ux
        keys = []
        if abs(vy) > .41*abs(vx):
            keys.append('forward' if vy < 0 else 'backward')
        if abs(vx) > .41*abs(vy):
            keys.append('right' if vx > 0 else 'left')
        return Move('inspect', tuple(keys), yaw=0)

    def avoid(self, rock, now):
        if self.avoid_start is None:
            self.avoid_start = now
            self.avoid_side = 'right' if rock.x < 320 else 'left'
        if rock:
            self.avoid_seen = now
        elif now - self.avoid_seen > .25:
            self.finish_avoid(now)
            return None
        # Keep the same side even if the rock crosses the center or its track changes.
        if now - self.avoid_start >= 1.8:
            self.finish_avoid(now)
            self.escape_until = now + .6
        return self.reef_move(now)

    def reef_move(self, now):
        sign = 1 if self.avoid_side == 'right' else -1
        if now < self.escape_until:
            return Move('escape', ('backward', self.avoid_side), sign * 38)
        return Move('avoid', ('forward', self.avoid_side), sign * 14)

    @staticmethod
    def toward(target):
        dx, dy = target.x - 320, target.y - 195
        keys = []
        if abs(dy) > max(9, abs(dx)*.4):
            keys.append('forward' if dy < 0 else 'backward')
        if abs(dx) > max(9, abs(dy)*.4):
            keys.append('right' if dx > 0 else 'left')
        yaw = round(clamp(dx*.13, 16)) if dy < -20 and abs(dx) > 24 else 0
        return tuple(keys), yaw

    def hole_move(self, target, now, *, observed=True):
        rock = target.reef
        foot = rock.y if rock else target.y
        # Approach the entrance from open ground below the silhouette. Never aim at its centre.
        self.hole_stand = (target.x, max(target.y+24, foot+16))
        dx, dy = target.x-320, self.hole_stand[1]-195
        side = 'right' if dx > 0 else 'left'
        blocked = foot+10 > 195
        if not self.wait_until:
            deadline = self.focus_start+4.5
            if not observed and now-self.focus_seen > .25:
                return Move('hole', deadline=deadline)
            if blocked:
                self.hole_phase = 'round-edge'
                # If still above the body, clear its lateral edge before moving down.
                if (rock and 195 < foot-rock.height*.42
                        and abs(rock.x-320) < rock.width*.5+12):
                    outside = 'left' if rock.x > 320 or (rock.x == 320 and dx < 0) else 'right'
                    return Move('hole', (outside,), deadline=deadline)
                return Move('hole', ('backward',), deadline=deadline)
            if abs(dx) > 22 or (target.distance > 86 and dy < -24):
                self.hole_phase = 'align'
                keys = []
                if dy < -24 and abs(dy) > abs(dx)*.45:
                    keys.append('forward')
                if abs(dx) > 12:
                    keys.append(side)
                return Move('hole', tuple(keys), deadline=deadline)
            if not observed:
                return Move('hole', deadline=deadline)
            self.hole_wait_start = now
        # A direct sighting can upgrade a provisional wait, but never restart its clock.
        elapsed = now-self.hole_wait_start
        self.wait_until = self.hole_wait_start + (3.8 if target.cls_only else 5.5)
        keys = ()
        self.hole_phase = 'wait'
        if not observed:
            return Move('hole', hold=True, deadline=self.wait_until)
        if elapsed >= 2. and not self.hole_adjust_until:
            self.hole_adjust_until = now+.35
            if blocked:
                self.hole_adjust = ('backward',)
            elif abs(dx) > 7:
                self.hole_adjust = (side,)
            elif dy < -5 and foot < 178:
                self.hole_adjust = ('forward',)
        if now < self.hole_adjust_until and self.hole_adjust:
            self.hole_phase = 'adjust'
            keys = self.hole_adjust
            # Stop a lateral correction once aligned. Face the opening instead of
            # spending the rest of the wait pointing along the rock wall.
            if keys[0] in ('left', 'right') and (abs(dx) <= 7 or side != keys[0]):
                self.hole_adjust = keys = ()
                self.hole_adjust_until = now
            elif keys == ('forward',) and (blocked or dy >= -4):
                self.hole_adjust = keys = ()
        elif (self.hole_adjust_until and 0 <= now-self.hole_adjust_until < .18
              and abs(dx) <= 12 and foot < 178 and dy < -5):
            self.hole_phase = 'face'
            keys = ('forward',)
        elif elapsed < 1.:
            if blocked or dy > 10:
                keys = ('backward',)
            elif abs(dx) > 9:
                keys = (side,)
            elif dy < -10:
                keys = ('forward',)
            if keys:
                self.hole_phase = 'settle'
        return Move('hole', keys, hold=True, deadline=self.wait_until)

    def follow_hole(self, rocks, targets, now):
        prior = self.focus
        reef = next((r for r in rocks if not r.missed and r.ident == prior.reef_id), None)
        elapsed = now-self.focus_seen
        evidence = self.tracks.hole_evidence.get(prior.reef_id, {})
        # A direct detection often disappears as the avatar moves. Check consecutive
        # negatives on the same reef even when the current frame has no direct box.
        if (evidence.get('strong_empty', 0) >= (8 if prior.cls_only else 10)
                and elapsed >= (.8 if prior.cls_only else 1.1)):
            self.finish_focus(now, timeout=True, reason='confirmed-empty')
            return None
        same = [t for t in targets if t.kind == 'hole_occupied' and (
            (prior.reef_id and t.reef_id == prior.reef_id) or
            ((not reef or not t.reef_id) and hypot(t.x-prior.x, t.y-prior.y) <= 36))]
        if same:
            target = min(same, key=lambda t: (t.cls_only, hypot(t.x-prior.x, t.y-prior.y)))
            if target.cls_only and not prior.cls_only:
                # A disappearing antenna must not replace the measured entrance with another spot.
                target = prior.on_reef(target.reef)
            elif not target.reef and reef:
                target = target.on_reef(reef)
            return self.pursue(target, now)
        grace = (1.25 if self.wait_until else .75) if prior.cls_only else .85
        if self.wait_until and not prior.cls_only:
            grace = 1.65 if reef else 1.
        if elapsed <= grace:
            if reef:
                return self.pursue(prior.on_reef(reef), now, observed=False)
            if self.wait_until:
                return Move('hole', hold=True, deadline=self.wait_until)
            # No reliable position to keep walking toward while the reef itself is missing.
            return Move('hole', deadline=self.focus_start+4.5)
        self.finish_focus(now, timeout=True, reason='lost-opening')
        return None

    def pursue(self, target, now, *, observed=True):
        if self.focus is None:
            self.focus_start = now
        self.focus = target
        if observed:
            self.focus_seen = now
        keys, yaw = self.toward(target)
        if target.kind == 'rush_shrimp':
            if target.distance <= 105 and self.rush_wait_start is None:
                self.rush_wait_start = now
            if self.rush_wait_start is not None and now - self.rush_wait_start >= 1.8:
                return Move('approach', keys, yaw)
            if target.distance <= 105:
                return Move('rush')
            return Move('rush', keys, yaw)
        if target.kind == 'hole_occupied':
            return self.hole_move(target, now, observed=observed)
        if target.family in ('lobster_lookback', 'lobster_spin'):
            if (target.kind in ('lobster_lookback_claw', 'lobster_spin_facing')
                    or (not observed and now-self.focus_seen > .22)):
                keys, yaw = (), 0
            return Move('alert', keys, yaw, hold=True, deadline=now+1.3)
        if target.kind == 'critter':
            lead = 1.25 if target.distance > 90 else .55
            predicted = replace(target,
                                x=round(max(32, min(608, target.x+target.vx*lead))),
                                y=round(max(32, min(328, target.y+target.vy*lead))))
            keys, yaw = self.toward(predicted)
            sprint = self.in_shoal and target.distance >= 95 and 'forward' in keys
            return Move('approach', keys, yaw, sprint=sprint)
        return Move('approach', keys, yaw)

    def nearby(self, rocks, targets, now):
        self.cool = [(q, t) for q, t in self.cool if t > now]
        visible = [r for r in rocks if not r.missed and r.seen >= 3]
        close = [r for r in visible if (150 if self.view == 'top_down' else 115) <= r.y <= 233
                 and abs(r.x-320) <= r.width/2+22]
        blocking = [r for r in close if abs(r.x-320) <= r.width*.35 and 165 <= r.y <= 228]
        q = min(blocking or close, key=lambda r: hypot(r.x-320, r.y-195), default=None)
        target = None
        if self.in_shoal and not self.only:
            if self.focus:
                kind = self.focus.kind
                if kind == 'hole_occupied':
                    expired = (now >= self.wait_until if self.wait_until else
                               now-self.focus_start >= 4.5)
                elif kind.startswith('lobster_'):
                    expired = now-self.focus_seen >= 1.25
                elif kind == 'rush_shrimp':
                    expired = now-self.focus_seen >= 1.8
                else:
                    expired = now-self.focus_seen >= .9
                if expired:
                    was_hole = self.focus.kind == 'hole_occupied'
                    self.finish_focus(now, timeout=True)
                    if self.inspect_yaw_accum:
                        return self.restore_inspect(now)
                    if was_hole:
                        return Move('hole-end')
            # Apply the same gates on acquisition and continuation, including during inspection.
            targets = [obj for obj in targets if obj.actionable and not any(
                t.family == obj.family and not (t.cls_only and not obj.cls_only)
                and ((t.reef_id and t.reef_id == obj.reef_id)
                     or hypot(obj.x-t.x, obj.y-t.y) < (68 if t.reef_id else 38))
                for t, _ in self.cool)]
            if self.focus and self.focus.kind == 'hole_occupied':
                follow = self.follow_hole(rocks, targets, now)
                if follow:
                    return follow
                return self.restore_inspect(now) if self.inspect_yaw_accum else Move('hole-end')
            if self.inspect_phase in ('back-turn', 'back-frame', 'back-settle', 'back-peek'):
                adjustment = self.frame_back(rocks, now)
                if adjustment and not any(t.kind == 'hole_occupied' and not t.cls_only for t in targets):
                    return adjustment
            if self.inspect_reef is not None:
                # Do not abandon the rock for a distant one-frame detection across the screen.
                targets = [t for t in targets if (
                    (t.kind == 'hole_occupied' and (t.reef_id == self.inspect_reef.ident
                                                   or not t.cls_only or t.distance <= 145))
                    or t.distance <= 85 or (t.distance <= 165 and (t.age >= 2 or t.conf >= .45)))]
                targets.sort(key=lambda t: (t.kind != 'hole_occupied', t.cls_only,
                                            t.reef_id != self.inspect_reef.ident, t.distance))
            target = next(iter(targets), None)
            if target and self.inspect_reef is not None:
                self.finish_inspect(now)
                return self.pursue(target, now)
            if self.inspect_phase == 'back-peek':
                if now - self.inspect_start < .90:
                    return Move('inspect-peek')
                return self.restore_inspect(now)
            if self.focus:
                prior = self.focus
                same = [obj for obj in targets if obj.family == prior.family
                        and ((prior.reef_id and prior.reef_id == obj.reef_id)
                             or hypot(obj.x-prior.x, obj.y-prior.y) <= 82)]
                if prior.family in ('lobster_lookback', 'lobster_spin') and not same:
                    if now-self.focus_seen <= 1.25:
                        return self.pursue(prior, now, observed=False)
                if (prior.kind == 'rush_shrimp' and prior.distance <= 105 and not same
                        and self.rush_wait_start is not None and now-self.rush_wait_start < 1.8
                        and now-self.focus_seen < 1.):
                    return Move('rush')
                if (prior.kind == 'rush_shrimp' and prior.distance > 105 and not same
                        and now-self.focus_seen <= .25 and not blocking
                        and (not target or (target.kind == 'critter' and target.distance > 75))):
                    # Stay at walking speed through brief posture dropouts.
                    return Move('rush', self.toward(prior)[0])
                nearest_same = min(same, key=lambda t: hypot(t.x-prior.x, t.y-prior.y), default=None)
                if same and (prior.kind.startswith('lobster_') or target is None
                             or target.family == prior.family
                             or target.distance > nearest_same.distance-55):
                    target = min(same, key=lambda t: hypot(t.x-prior.x, t.y-prior.y))
                elif (prior.kind == 'critter' and not blocking and now-self.focus_seen <= .28
                      and (not target or (target.age < 2 and target.distance > prior.distance+55))):
                    # The first detection can disappear for a frame during a turn or under the avatar.
                    if prior.age >= 2 and prior.distance >= 95 and now-self.focus_seen <= .18:
                        return replace(self.pursue(prior, now, observed=False), yaw=0)
                    return Move('approach', self.toward(prior)[0])
                elif (prior.kind not in ('critter', 'rush_shrimp', 'hole_occupied')
                      and now-self.focus_seen <= 1.25):
                    return Move(self.last_mode, hold=True, deadline=now+1.3)
                elif (not target and prior.distance < 72 and not blocking
                      and now - self.focus_seen <= .22):
                    # The player's feet can briefly occlude a nearby target.
                    return Move('approach', self.toward(prior)[0])
                else:
                    self.finish_focus(now)
                    if self.inspect_yaw_accum:
                        return self.restore_inspect(now)
        if self.inspect_yaw_accum:
            if target:
                return self.pursue(target, now)
            return self.restore_inspect(now)
        if (not target and self.in_shoal and not self.only and now < self.post_catch_until
                and not blocking):
            return Move('search')
        if target and (target.kind != 'critter' or (not blocking and (
                target.distance < 72 or (self.focus and self.focus.distance < 72)))):
            self.finish_avoid(now)
            self.escape_until = 0.
            return self.pursue(target, now)
        if now < self.escape_until:
            return self.reef_move(now)
        if (not target and self.in_shoal and not self.only and self.avoid_start is None
                and now >= self.inspect_cooldown and (self.inspect_reef is not None or not targets)):
            inspecting = self.inspect_reef is not None
            orbit = self.inspect(visible, now)
            if orbit or inspecting:
                return orbit
        if self.avoid_start is not None or (q and now >= self.reef_until):
            move = self.avoid(q, now)
            if move:
                self.finish_focus(now)
                return move
        if target:
            return self.pursue(target, now)
        return None

    def scan(self, now, pixels):
        self.finish_focus(now)
        self.finish_inspect(now)
        self.finish_avoid(now)
        self.prev = self.stalled = None
        self.clear_ticks = 0
        if self.lost is None:
            self.lost = now
        elapsed = now - self.lost
        after_pier = self.pier_until > 0 and now < self.pier_until + 5
        if elapsed >= (8.5 if after_pier else 7.5):
            return Move('map')
        sign = -1 if self.side == 'left' else 1
        if not self.side or (elapsed < 1.2 and pixels < 1500):
            return Move('scan', yaw=sign * 24)
        keys = ('forward', self.side) if elapsed < 4 else (self.side,)
        return Move('scan', keys, sign * (8 if pixels >= 1500 else 12))

    def reverse(self):
        self.stalled = self.prev = None
        self.side = 'right' if self.side == 'left' else 'left'
        return Move('reverse', yaw=1440 if self.side == 'right' else -1440)

    def want_sprint(self, plan, ocean, ocean_ratio, running):
        corridor = ocean[230:410, 540:740]
        water = cv.countNonZero(corridor) / corridor.size
        dist = plan.dist_to_lane_px
        bearing, preview = abs(plan.bearing_deg), abs(plan.preview_bearing_deg)
        if self.stalled is not None or water >= .40 or dist > 235 or bearing > 42 or preview > 48:
            self.soft_brakes = 0
            return False
        if self.in_shoal:
            return self.clear_ticks >= 2 and bearing <= 28 and preview <= 40 and water < .30
        if water < .34 and dist <= 220 and bearing <= 40 and preview <= 46:
            self.soft_brakes = 0
            return True
        if running:
            bad = water >= .35 or preview > 46
            self.soft_brakes = self.soft_brakes + 1 if bad else 0
            return self.soft_brakes < (4 if self.map_sand_boost else 3)
        self.soft_brakes = 0
        return False

    def update_zone(self, width, green_ratio, dt, now):
        shoal = (self.env_profile or DEFAULT_PROFILE).shoal_hsv
        self.green_ratio = green_ratio
        self.width += min(1., dt * 2) * (width - self.width)
        reef = any(r.seen >= 3 and not r.missed for r in self.tracks.rocks)
        busy = (self.inspect_reef is not None or self.inspect_yaw_accum or
                self.last_mode in ('approach', 'search', 'hole', 'alert', 'rush', 'avoid', 'escape'))
        if (self.width >= 175 or width >= 195 or green_ratio >= shoal['enter_green_ratio']
                or (reef and (width >= 145 or green_ratio >= shoal['reef_green_ratio']))):
            self.in_shoal = True
            self.map_sand_boost = False
        elif (green_ratio <= shoal['exit_green_ratio'] and (not self.pixels or self.width <= 135)
              and not busy and now >= self.post_catch_until):
            self.in_shoal = False

    def lane(self, ocean, pier, dt, ocean_ratio, running):
        # Blend into the two tracks only where the measured shelf has room.
        goal = max(80., min(150., self.width * .55))
        if self.in_shoal and self.inner_band:
            goal += min(70., max(0., self.width - 280.))
        if not self.in_shoal:
            goal = min(goal, 100.)
        self.offset += clamp(goal-self.offset, dt*22)
        plan = plan_coastal_contour_2d(ocean, self.side, pier_mask=pier,
                                      desired_offset_px=self.offset)
        if not plan:
            return None
        pivot, _, dx = _contour_2d_steer_step(self.side, plan.bearing_deg, self.last_bearing_deg)
        if pivot:
            # Confirm a reversal on a fresh frame. Near +/-180 both signs point back.
            sign = 1 if dx > 0 else -1
            if self.pivot_sign and abs(plan.bearing_deg) >= 145:
                sign = self.pivot_sign
            now = self.last or 0.
            if self.pivot_since is None:
                self.pivot_since = now
            # The closest contour can stay behind the feet for several seconds. Shift the
            # sampling position toward it instead of repeatedly turning in place.
            if now-self.pivot_since >= 1.6 and not self.pier_seen:
                self.pivot_since = now
                sides = (('right', 695), ('left', 465))
                for key, x in (sides if sign > 0 else reversed(sides)):
                    area = np.s_[354:480, x:x+120]
                    if cv.countNonZero(ocean[area]) < 120*126*.12 and not cv.countNonZero(pier[area]):
                        self.pivot_step = (key,)
                        self.pivot_step_until = now+.36
                        break
            if now < self.pivot_step_until and not self.pier_seen:
                self.last_lane_yaw = 0
                return Move('lane', self.pivot_step)
            if self.pivot_sign and sign != self.pivot_sign:
                self.pivot_damp_until = now + .75
                if self.pivot_pending != sign:
                    self.pivot_pending = sign
                    self.last_lane_yaw = 0
                    return Move('lane')
            self.pivot_sign, self.pivot_pending = sign, 0
            cap = 26 if now < self.pivot_damp_until else (46 if self.in_shoal else 58)
            dx = sign * min(abs(dx), cap)
        else:
            self.pivot_since = None
            self.pivot_step_until = 0.
            self.pivot_sign = self.pivot_pending = 0
            if self.in_shoal:
                dx = 0 if abs(plan.bearing_deg) <= 12 else round(dx*.76)
            dx = clamp(dx, 36 if self.in_shoal else 42)
            if dx * self.last_lane_yaw < 0 and abs(dx) >= 24:
                dx = round(dx*.55)
        self.last_lane_yaw = dx
        self.last_bearing_deg = plan.bearing_deg
        sprint = self.want_sprint(plan, ocean, ocean_ratio, running)
        return Move('lane', () if pivot else ('forward',), dx, sprint)

    def step(self, frame, now, running=False, profile=None):
        # The worker owns this snapshot for the entire plan, even if the next frame switches.
        self.env_profile = profile
        self._rain_gap = self.last is not None and now - self.last > .75
        self.hole_exit = None
        if self.band_start is None:
            self.band_start = now
        self.inner_band = bool(int((now - self.band_start) / 90) % 2)
        move = self.plan(frame, now, running)
        if self.inspect_yaw_accum and move.state not in (
                'inspect-turn', 'inspect-reframe', 'inspect-settle', 'inspect-peek'):
            if move.state not in ('hole', 'alert', 'rush', 'approach'):
                self.finish_focus(now)
                move = self.restore_inspect(now)
            elif move.yaw:
                # Preserve the exact heading debt while interacting behind a rock.
                move = replace(move, yaw=0)
        self._rain_moving = bool(move.keys or move.yaw or move.state == 'pier-bypass')
        if self._rain_moving and profile is not None and profile.name == 'day_rain':
            self.tracks._rain_positions = []
        if profile is not None and profile.optical_label and self.scene is not None:
            # Telemetry owns this copy. Do not draw into a detector input or the captured frame.
            small, sea, rocks, targets = self.scene
            preview = small.copy()
            for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv.putText(preview, profile.optical_label, (8, 350), cv.FONT_HERSHEY_SIMPLEX,
                           .38, color, thickness, cv.LINE_AA)
            self.scene = (preview, sea, rocks, targets)
        self.last_mode = move.state
        if self.pier_seen and move.sprint:
            move = replace(move, sprint=False)
        if move.state != 'lane':
            self.last_bearing_deg = 0.
            self.last_lane_yaw = 0
            self.pivot_sign = self.pivot_pending = 0
            self.pivot_since = None
            self.pivot_step_until = 0.
            self.soft_brakes = 0
        return move

    def plan(self, frame, now, running):
        model = get_coastal_segmenter()
        seg = model.segment(frame) if model else None
        if seg is None:
            raise RuntimeError('海岸分割模型不可用')
        dt = min(.2, max(0, now-self.last)) if self.last is not None else .1
        self.last = now
        small = cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA)
        sea = cv.resize(seg.ocean_mask, (640, 360), interpolation=cv.INTER_NEAREST)
        pier = cv.resize(seg.pier_mask, (640, 360), interpolation=cv.INTER_NEAREST)
        excluded = (sea != 0) | (pier != 0)
        shoal = (self.env_profile or DEFAULT_PROFILE).shoal_hsv
        green = cv.inRange(cv.cvtColor(small, cv.COLOR_BGR2HSV), shoal['lower'], shoal['upper'])
        green[excluded] = 0
        # Measure coverage before closing gaps for the cross-shore width estimate.
        green_ratio = cv.countNonZero(green) / green.size
        green = cv.morphologyEx(green, cv.MORPH_CLOSE, np.ones((9, 23), np.uint8))
        green[excluded] = 0
        foamy = extend_ocean_with_surf(small, sea, pier_mask=pier)
        ocean = cv.resize(foamy, (1280, 720), interpolation=cv.INTER_NEAREST)
        self.side = self.side or detect_ocean_side(frame, ocean)
        self.pixels = pixels = cv.countNonZero(ocean)
        width = shoal_width(green, sea, self.side) if pixels and self.side else 0.
        self.update_zone(width, green_ratio, dt, now)
        self.scene = (small, sea, [], [])
        self.pier_payload = None
        if self.side in ('left', 'right') and not self.inspect_yaw_accum and now >= self.pier_until:
            state = analyze_pier_obstacle(seg.pier_mask)
            on_deck = getattr(state, 'near_feet_px', 0) >= 2500
            self.pier_seen = self.pier_seen + 1 if state.detected or on_deck else 0
            if on_deck or self.pier_seen >= 2:
                self.pier_seen = 0
                self.clear_ticks = 0
                self.finish_focus(now)
                self.finish_inspect(now)
                self.finish_avoid(now)
                self.escape_until = 0.
                self.lost = self.prev = self.stalled = None
                self.pier_payload = (state, seg.ocean_mask)
                return Move('pier-bypass')
        else:
            self.pier_seen = 0
        can_plan = self.side and pixels >= (18000 if self.lost is not None else 12000)
        active = self.focus is not None or self.inspect_reef is not None
        drift_min = shoal['active_green_ratio'] if active else shoal['drift_green_ratio']
        sheltered = self.inspect_yaw_accum or (self.in_shoal and green_ratio >= drift_min)
        if not can_plan and not self.in_shoal:
            self.tracks.clear()
            return self.scan(now, pixels)
        wet = None
        if self.in_shoal:
            wet = cv.dilate(green, cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 19)))
            wet[excluded] = 0
        rocks, _, targets = self.tracks.update(
            small, sea, frame720=frame, in_shoal=self.in_shoal, shoal_mask=wet, surf_mask=foamy,
            inspect_reef=self.inspect_reef, reframing=self.inspect_phase in ('back-turn', 'back-frame'),
            profile=self.env_profile, moving=self._rain_moving or running or self._rain_gap)
        self.scene = (small, sea, rocks, targets)
        if self.inspected_reefs:
            self.update_inspected_reefs([r for r in rocks if not r.missed], now)
        nearby_rock = any(not r.missed and hypot(r.x-320, r.y-175) <= 145 and self.unvisited(r)
                          for r in rocks)
        clear = (self.in_shoal and not any(t.actionable for t in targets) and not nearby_rock and not active
                 and now >= self.post_catch_until and not self.inspect_yaw_accum)
        self.clear_ticks = min(3, self.clear_ticks+1) if clear else 0
        # A valid capture or inspection does not depend on finding a coast contour.
        move = self.nearby(rocks, targets, now)
        if move is None and can_plan and not self.inspect_yaw_accum:
            move = self.lane(ocean, seg.pier_mask, dt, pixels / ocean.size, running)
        if move is None and not sheltered:
            return self.scan(now, pixels)
        self.lost = None
        if move is None:
            keys = ('forward', self.side) if self.side else ('forward',)
            yaw = {'left': -6, 'right': 6}.get(self.side, 0)
            move = Move('shoal-drift', keys, yaw)
        if self.inspect_yaw_accum or move.state in ('avoid', 'escape', 'inspect-restore'):
            self.prev = self.stalled = None
            return move
        if (self.walking and move.keys and not move.hold and self.prev is not None
                and (self.last_mode == 'inspect') == (move.state == 'inspect')
                and coastal_scene_motion(self.prev, frame, ocean_side=self.side, ocean_mask=ocean) < 1.5):
            if self.stalled is None:
                self.stalled = now
            if move.state == 'inspect':
                if now-self.stalled >= 1.1:
                    self.finish_inspect(now)
                    move = Move('inspect-stop')
            elif now-self.stalled >= 2.4:
                self.finish_focus(now, timeout=True)
                return self.reverse()
            elif now-self.stalled >= 1.4:
                move = Move('unstick', ('backward', 'right' if self.side == 'left' else 'left'))
        else:
            self.stalled = None
        self.prev = frame
        self.walking = bool(move.keys) and not move.hold
        return move
