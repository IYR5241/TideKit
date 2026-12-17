"""Beachcombing. Only the foreground task owns input and UI interactions."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import cos, radians, sin
import time
from types import SimpleNamespace

import cv2 as cv
from maa.custom_action import CustomAction

from tidekit.beach.env import BeachEnvManager, DEFAULT_PROFILE, map_pixels
from tidekit.beach.coast_map import IslandCoastMap
from tidekit.beach.patrol import BeachPatrol, Move
from tidekit.beach.stats import BY_ID, BY_NAME, BeachLedger, HarvestReader
from tidekit.beach.vision import BeachOnnxDetector, BeachStateClassifier, BeachVision
from tidekit.vision.claim_assist import (CollectionAssistVision, HudFootprintsClaimState,
                          find_hud_footprints_badge, maybe_claim_hud_footprints)
from tidekit.core.client_config import parse_custom_param
from tidekit.coastal.ai import analyze_pier_obstacle, get_coastal_segmenter
from tidekit.coastal.vision import detect_ocean_side
from tidekit.vision.dialogue import DialogueDetector
from tidekit.core.runtime import ROOT, Runtime
from tidekit.core.fishing_stats import FishingSessionTracker
from tidekit.core.fishing_stop import FishingStopController, parse_fishing_stop_policy
from tidekit.vision.fishing_vision import (BAG_FULL_KEYWORDS, CENTER_TOAST_ROI, FishingVision,
                            WHEEL_BADGE_ROI, WHEEL_CENTER_XY, WHEEL_SEARCH_ROI,
                            _resolve_tool_ring_vk, dismiss_fishing_blocking_popup,
                            has_fishing_social_popup)
from tidekit.vision.food_vision import FoodVision, perform_safe_eat
from tidekit.core.game_keys import Binding
from tidekit.navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open, _is_sprinting
from tidekit.navigation.controller import relative_camera
from tidekit.navigation.map_return import (MAP_OCR_ROI, _close_map_safely, _scan_map_player,
                                   detect_map_player_arrow, return_to_coast_via_map)
from tidekit.core.network_recovery import NetworkReconnectGuard, detect_center_prompt_modal
from tidekit.core.registration import agent_action
from tidekit.core.task_control import active_clock


class BeachInput:
    def __init__(self, adapter):
        self.adapter = adapter
        self.keys = set()
        self.tongs_held = False
        self.deadline = self.shift_up = self.cooldown = 0.
        self.last_hit = self.toggle = self.last_stop = -100.
        self.icon_seen = -100.
        self.icon_attempts = 0
        self.shift = adapter.bindings.get('sprint') or Binding('key', 160)
        self.generation = adapter.generation
        self.inspect_yaw_applied = 0

    def walk(self, keys):
        wanted = set(keys)
        for key in self.keys - wanted:
            self.adapter._up(self.adapter.bindings.get(key))
            self.keys.remove(key)
        for key in wanted - self.keys:
            self.adapter._down(self.adapter.bindings.get(key))
            self.keys.add(key)

    def brake(self):
        if self.shift_up:
            self.adapter._up(self.shift)
            self.shift_up = 0.

    def release_tongs(self):
        if self.tongs_held:
            if hasattr(self.adapter, 'release_mouse'):
                self.adapter.release_mouse(0)
            else:
                self.adapter.mouse_up(0)
            self.tongs_held = False

    def prompt(self, now):
        # A persistent icon used to refresh last_hit every frame, blocking both retry and patrol.
        if now-self.icon_seen >= .22:
            self.icon_attempts = 0
        self.icon_seen = now
        if now < self.cooldown or self.icon_attempts >= 2:
            return False
        if self.icon_attempts and now-self.last_hit < 1.:
            return False
        self.walk(())
        self.brake()
        if self.tongs_held:
            self.release_tongs()
        else:
            self.adapter.click_mouse(0)
        self.last_hit = now
        self.icon_attempts += 1
        self.cooldown = now + .7
        return True

    def apply(self, move, frame, now):
        if move.hold and now >= move.deadline:
            move = Move('expired')
        if not move.hold:
            self.release_tongs()
        if move.hold and not self.tongs_held:
            self.walk(())
            self.brake()
            self.adapter.mouse_down(0)
            self.tongs_held = True
            self.deadline = move.deadline
        elif move.hold:
            self.deadline = max(self.deadline, move.deadline)
        self.walk(move.keys)
        can_toggle = now-self.toggle >= .9 if move.sprint else now-self.last_stop >= .4
        if (not self.shift_up and can_toggle
                and bool(_is_sprinting(frame)) != move.sprint):
            self.adapter._down(self.shift)
            self.toggle, self.shift_up = now, now+.032
            if not move.sprint:
                self.last_stop = now

    def turn(self, rt, move):
        # A cancelled plan may never reach the input device. Restore only sent steps.
        inspect = move.state in ('inspect-turn', 'inspect-restore')
        yaw = -self.inspect_yaw_applied if move.state == 'inspect-restore' else move.yaw
        steps = max(1, (abs(yaw)+79)//80) if inspect or move.state in ('reverse', 'pier-escape') else 1
        sent = 0
        for i in range(1, steps+1):
            self.adapter.check()
            if rt.stopped or self.adapter.generation != self.generation:
                return False
            dx = round(yaw*i/steps) - sent
            if dx and not relative_camera(rt.controller, dx, 0):
                return False
            sent += dx
            if inspect:
                self.inspect_yaw_applied += dx
            if i < steps:
                rt.sleep(.016)
        return True

    def restore_view(self, rt):
        if not self.inspect_yaw_applied:
            return True
        self.walk(())
        self.brake()
        self.release_tongs()
        return self.turn(rt, Move('inspect-restore', yaw=-self.inspect_yaw_applied))

    def release(self):
        self.adapter.release()
        self.keys.clear()
        self.tongs_held = False
        self.shift_up = 0.
        self.generation = self.adapter.generation


class _BeachLiveTelemetry:
    def __init__(self, island_map):
        self.island = island_map
        self.profile = DEFAULT_PROFILE
        self.last = self.last_image = -100.
        self.phase = None
        self.hole_phase = None
        self.file = ROOT / 'debug/beach_live' / time.strftime('%Y%m%d_%H%M%S.jsonl')

    def map_status(self):
        if not self.island.ready:
            return 'off'
        zone = (self.island.anchor or {}).get('zone', 'unknown')
        return f'{zone} {self.island.coverage_pct:.0%}'

    def log(self, now, event, **fields):
        if event == 'tick':
            if now - self.last < 1:
                return
            self.last = now
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open('a', encoding='utf8', newline='\n') as stream:
                stream.write(json.dumps(dict(t=round(now, 3), event=event, **fields),
                                        ensure_ascii=False) + '\n')
        except OSError:
            pass

    def snapshot(self, now, planner, move, count, *, event=None, frame=None, box=None):
        phase = 'pier' if move.state.startswith('pier-') else move.state
        # Prompt snapshots use the current capture, navigation snapshots use the worker's frame.
        profile = self.profile if frame is not None else (planner.env_profile or self.profile)
        hole_cls = planner.tracks.last_hole_cls
        if event is None and planner.hole_exit:
            ident, reason, stage, elapsed = planner.hole_exit
            self.log(now, 'hole_exit', reef=ident, reason=reason, phase=stage, elapsed=elapsed,
                     hole_evidence=planner.tracks.hole_evidence)
        if phase == 'hole' and planner.hole_phase != self.hole_phase and planner.focus:
            self.log(now, 'hole_position', phase=planner.hole_phase, reef=planner.focus.reef_id,
                     source=planner.focus.source, opening=(planner.focus.x, planner.focus.y),
                     stand=planner.hole_stand, keys=move.keys, hold=move.hold,
                     remaining=round(max(0., move.deadline-now), 2))
        self.hole_phase = planner.hole_phase
        if phase != self.phase and (phase.startswith('inspect') or phase in (
                'approach', 'hole', 'alert', 'rush', 'shoal-drift')):
            focus = planner.focus
            self.log(now, phase, width=round(planner.width), offset=round(planner.offset),
                     zone=planner.zone, det=planner.tracks.backend, cls=planner.tracks.cls_status,
                     env=profile.name,
                     yaw=move.yaw, inspect_phase=planner.inspect_phase,
                     green_ratio=round(planner.green_ratio, 3), pixels=planner.pixels,
                     hole_cls=hole_cls, hole_scores=planner.tracks.hole_scores,
                     hole_evidence=planner.tracks.hole_evidence, keys=move.keys,
                     source=focus.source if focus else None, conf=round(focus.conf, 3) if focus else None,
                     distance=round(focus.distance) if focus else None, hold=move.hold,
                     xy=(focus.x, focus.y) if focus else None, sprint=move.sprint,
                     kind=focus.kind if focus else None)
        if event is None and phase != self.phase and phase in ('pier', 'scan', 'avoid', 'inspect-peek', 'hole'):
            event = 'peek' if phase == 'inspect-peek' else phase
        self.phase = phase
        latest = now - self.last_image >= 3
        if not latest and not event:
            return
        if latest:
            self.last_image = now
        try:
            scene = planner.scene
            # Use the actual prompt frame for clicks and the segmented frame for navigation.
            image = (cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA)
                     if frame is not None else scene[0].copy())
            if scene is not None:
                _, sea, rocks, targets = scene
                overlay = image.copy()
                overlay[sea != 0] = (220, 75, 15)
                contours = cv.findContours(sea, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
                cv.drawContours(overlay, contours, -1, (255, 255, 60), 2)
                cv.addWeighted(overlay, .32, image, .68, 0, image)
                def draw_box(obj, kind, color, thickness):
                    x, y, w, h = obj.box
                    cv.rectangle(image, (x, y), (x+w, y+h), color, thickness)
                    label = f'{obj.source}:{kind}'
                    if obj.source.startswith('onnx') or obj.source == 'cls+shadow':
                        label += f' {obj.conf:.2f}'
                    size = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, .4, 1)[0][0]
                    pos = (min(x, 635-size), max(76, y-4))
                    for ink, weight in (((0, 0, 0), 3), (color, 1)):
                        cv.putText(image, label, pos, cv.FONT_HERSHEY_SIMPLEX, .4, ink, weight, cv.LINE_AA)

                for rock in rocks:
                    if not rock.missed:
                        draw_box(rock, 'reef_rock', (255, 105, 20), 2)
                for label, score, x, y in planner.tracks.hole_scores:
                    pos = (max(2, min(466, x-45)), min(355, max(78, y+15)))
                    for ink, thickness in (((0, 0, 0), 3), ((50, 240, 255), 1)):
                        cv.putText(image, f'{label} {score:.3f}', pos, cv.FONT_HERSHEY_SIMPLEX,
                                   .42, ink, thickness, cv.LINE_AA)
                for target in reversed(targets):
                    active = target == planner.focus or (planner.focus is None and target is targets[0])
                    color = (50, 255, 80) if active else (55, 190, 85)
                    draw_box(target, target.kind, color, 2 if active else 1)
                if planner.hole_stand and planner.focus and planner.focus.kind == 'hole_occupied':
                    entrance = (planner.focus.x, planner.focus.y)
                    cv.line(image, entrance, planner.hole_stand, (0, 200, 255), 1)
                    cv.drawMarker(image, planner.hole_stand, (0, 255, 255), cv.MARKER_CROSS, 12, 2)
            if box is not None:
                x, y, w, h = (int(v)//2 for v in box)
                cv.rectangle(image, (x, y), (x+w, y+h), (0, 235, 255), 2)
            lines = (f'mode={move.state}  side={planner.side}  offset={planner.offset:.0f}  '
                     f'width={planner.width:.0f}',
                     f'yaw={move.yaw:+d}  sprint={int(move.sprint)}  count={count}  '
                     f'zone={planner.zone} det={planner.tracks.backend} {event or ""}',
                     f'env={profile.name} cls={planner.tracks.cls_status} map={self.map_status()} '
                     f'lap={self.island.lap} reefs={self.island.remaining_reefs}')
            for line, y in zip(lines, (18, 39, 60)):
                scale = .46 if y == 60 else .52
                for color, size in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv.putText(image, line, (8, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, size, cv.LINE_AA)
            ok, jpg = cv.imencode('.jpg', image, [cv.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.file.parent.mkdir(parents=True, exist_ok=True)
                if latest:
                    (self.file.parent / 'latest.jpg').write_bytes(jpg.tobytes())
                if event:
                    (self.file.parent / f'event_{event}.jpg').write_bytes(jpg.tobytes())
        except (OSError, cv.error):
            pass


def _settled_frame(rt):
    """Do not interpret a black transition or a missing capture as a closed map."""
    for delay in (0., .15, .15, .15):
        if rt.stopped:
            return None
        if delay:
            rt.sleep(delay)
        frame = rt.capture()
        if frame is not None and max(cv.mean(frame[::16, ::16])[:3]) > 12:
            return frame
    return None


def _close_beach_map(rt):
    if rt.stopped:
        return None
    _close_map_safely(rt)
    rt.sleep(.35)
    chk = _settled_frame(rt)
    if chk is not None and not rt.stopped and _is_map_open(rt, chk):
        rt.click(*MAP_CLOSE_PT, post_delay=.45)
        chk = _settled_frame(rt)
        # M toggles the map. Never reopen it after a successful close click.
        if chk is not None and not rt.stopped and _is_map_open(rt, chk):
            rt.press_key(VK_M, post_delay=.45)
            chk = _settled_frame(rt)
            if chk is not None and _is_map_open(rt, chk):
                return None
    return chk


def _select_tongs_slot(rt, adapter, wheel):
    cx, cy = WHEEL_CENTER_XY
    slots = [(cx + round(154*sin(radians(a))), cy - round(154*cos(radians(a))))
             for a in range(0, 360, 45)]
    direct = rt.find_text(('赶海钳',), roi=WHEEL_SEARCH_ROI, frame=wheel)
    first = None
    if direct is not None:
        x, y = direct.center
        if (x-cx)**2 + (y-cy)**2 < 75**2:
            # A name shown at the hub belongs to the currently highlighted slot.
            first = next((p for p in slots if FishingVision.is_wheel_slot_highlighted(wheel, p)), None)
        else:
            first = (x, y)
        if first is not None:
            slots = [first] + [p for p in slots if p != first]

    def selected(img, pos):
        if img is None:
            return False
        sx, sy = pos
        highlighted = FishingVision.is_wheel_slot_highlighted(img, pos)
        label_roi = (max(0, sx-85), max(0, sy-105), 170, 80)
        for roi in (label_roi, (530, 295, 220, 130)):
            hit = rt.find_text(('赶海钳', '钳', '钓竿', '鱼竿', '捕虫网'), roi=roi, frame=img)
            if hit is not None:
                if any(name in hit.text for name in ('钓竿', '鱼竿', '捕虫网')):
                    return False
                if '钳' in hit.text:
                    return True
        return pos == first and highlighted

    px, py = WHEEL_CENTER_XY
    scale = getattr(rt, 'capture_vertical_scale', 1.) or 1.
    for sx, sy in slots:
        if rt.stopped:
            return None
        adapter.check()
        moved = relative_camera(rt.controller, sx-px, round((sy-py)/scale))
        px, py = sx, sy
        if not moved:
            rt.move(sx, sy)
        rt.sleep(.11)
        img = rt.capture()
        if selected(img, (sx, sy)):
            return sx, sy
        if (moved and not rt.stopped
                and (img is None or not FishingVision.is_wheel_slot_highlighted(img, (sx, sy)))):
            rt.move(sx, sy)
            rt.sleep(.11)
            if selected(rt.capture(), (sx, sy)):
                return sx, sy
    # Avoid committing the last, unrelated tool on hold-and-release wheels.
    if not rt.stopped:
        relative_camera(rt.controller, cx-px, round((cy-py)/scale))
        rt.move(cx, cy)
    return None


def ensure_tongs_equipped(rt, owner, vision):
    adapter = owner.adapter
    curr = _settled_frame(rt)
    if curr is not None and _is_map_open(rt, curr):
        owner.release()
        curr = _close_beach_map(rt)
    if curr is not None:
        _, curr = dismiss_fishing_blocking_popup(rt, curr)
        if curr is not None and vision.equipped_score(curr) >= .85:
            return True

    def wheel_open(img):
        return img is not None and rt.find_text(
            ('工具焕新', '工具换新'), roi=WHEEL_BADGE_ROI, frame=img) is not None

    tool_vk = _resolve_tool_ring_vk(rt)
    for _ in range(2):
        if rt.stopped:
            return False
        if curr is None:
            curr = _settled_frame(rt)
            if curr is None or _is_map_open(rt, curr):
                curr = _close_beach_map(rt)
                if curr is None:
                    continue
        adapter.check()
        slot = None
        held = False
        try:
            held = adapter.controller.post_key_down(tool_vk).wait().succeeded
            if held:
                adapter.held.add(tool_vk)
                for delay in (.28, .22):
                    rt.sleep(delay)
                    if rt.stopped:
                        return False
                    wheel = rt.capture()
                    if wheel_open(wheel):
                        slot = _select_tongs_slot(rt, adapter, wheel)
                        break
        finally:
            if held:
                adapter.release_key(tool_vk)
        if rt.stopped:
            return False
        rt.sleep(.42)
        if rt.stopped:
            return False
        curr = _settled_frame(rt)
        if wheel_open(curr):
            if slot is not None:
                if not rt.click(*slot, post_delay=.42):
                    slot = None
                curr = rt.capture()
            if wheel_open(curr) and not rt.stopped:
                rt.press_key(tool_vk, post_delay=.42)
                curr = rt.capture()
                if wheel_open(curr):
                    continue
        if curr is not None and (vision.equipped_score(curr) >= .82 or slot is not None):
            rt.log('已自动切换手中道具为赶海钳。')
            return True
    if not rt.stopped:
        rt.log('自动切换赶海钳未确认，请手动检查当前装备。继续按图标判断。')
    return False


class _MapView:
    """Reuse the player scan during map return without changing any input timings."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.frame = None
        self.hits = ()

    def __getattr__(self, key):
        return getattr(self.runtime, key)

    def ocr(self, *args, **kwargs):
        if kwargs.get('roi') != MAP_OCR_ROI or kwargs.get('frame') is None:
            return self.runtime.ocr(*args, **kwargs)
        self.frame = kwargs['frame']
        self.hits = ()
        self.hits = tuple(self.runtime.ocr(*args, **kwargs) or ())
        return self.hits

    def player_xy(self, name):
        if self.frame is None:
            return None
        cached = SimpleNamespace(ocr=lambda **kwargs: self.hits)
        return _scan_map_player(cached, self.frame, cached_name=name)[0]


class Checks:
    def __init__(self, runtime, owner, params, only, vision):
        self.rt, self.owner, self.vision = runtime, owner, vision
        self.net = NetworkReconnectGuard.from_context(runtime.context, params=params)
        self.food = FoodVision() if not only and params.get('auto_eat', True) else None
        self.claim = CollectionAssistVision() if not only and params.get('auto_claim_footprints') else None
        self.badge = HudFootprintsClaimState()
        self.dialogue = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        self.returns = []
        self.last_catch_at = float('-inf')
        self.last_bag_ocr = time.monotonic()
        self.last_bag_check_catch = float('-inf')
        self.player = None
        self.map_pending = False
        self.map_suspected = False
        self.stop_status = 'failed'
        self.stop_reason = ''

    def check(self, slot, frame, profile=None):
        rt, owner = self.rt, self.owner
        profile = profile or DEFAULT_PROFILE
        if slot == 5:
            if not self.map_pending:
                if not map_pixels(frame, profile) or self.vision.equipped_score(frame) >= .72:
                    self.map_suspected = False
                    return None
                if not self.map_suspected:
                    self.map_suspected = True
                    return None
            self.map_suspected = False
            if not _is_map_open(rt, frame):
                return None
            owner.release()
            self.map_pending = _close_beach_map(rt) is None
            if self.map_pending:
                return 'wait'
            rt.log('检测到意外滞留地图界面，已自动关闭恢复赶海。')
            return 'reset'
        if slot == 0 and detect_center_prompt_modal(frame, vertical_scale=rt.capture_vertical_scale):
            owner.release()
            result = self.net.check_and_recover(rt, frame, adapter=owner.adapter,
                                               require_visual_hint=True)
            if result.fatal or result.status == 'stopped':
                self.stop_status = 'stopped' if result.status == 'stopped' else 'failed'
                self.stop_reason = result.message or '网络恢复失败'
                rt.log(result.message)
                return 'stop'
            if result.recovered:
                return 'reset'
            if dismiss_fishing_blocking_popup(rt, frame)[0]:
                return 'reset'
            return 'wait'
        if slot == 1:
            now = time.monotonic()
            after_catch = (self.last_catch_at > self.last_bag_check_catch
                           and now-self.last_catch_at <= 4.)
            if not after_catch and now-self.last_bag_ocr <= 8.:
                return None
            x, y, w, h = CENTER_TOAST_ROI
            light = cv.inRange(frame[y:y+h, x:x+w], (profile.ui_guards['bag_light_min'],)*3, (255,)*3)
            if cv.countNonZero(light) < 50:
                return None
            # Foam and parasols often fill this ROI. Require text-sized strokes
            # even just after a catch before paying for synchronous OCR.
            lines = {}
            for left, top, width, height, area in cv.connectedComponentsWithStats(light)[2][1:]:
                if 2 <= width <= 48 and 6 <= height <= 36 and 6 <= area <= 520:
                    # The player name and sparse snow also form short rows. A toast
                    # spans the centre with several glyphs on a common baseline.
                    cx = int(left+width//2)
                    if abs(cx-w//2) <= 135:
                        row = int(top+height)//8
                        lines.setdefault(row, []).append(cx)
            for row, xs in lines.items():
                centers = sorted(xs + lines.get(row+1, []))
                if len(centers) < (3 if after_catch else 5):
                    continue
                if centers[0] > w//2-18 or centers[-1] < w//2+18:
                    continue
                if not after_catch and (centers[-1]-centers[0] < 60 or
                        any(b-a > 42 for a, b in zip(centers, centers[1:]))):
                    continue
                break
            else:
                return None
            self.last_bag_check_catch = self.last_catch_at
            self.last_bag_ocr = now
            if rt.find_text(
                    BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                owner.release()
                self.stop_status, self.stop_reason = 'stopped', '背包已满'
                rt.log('背包已满，停止赶海。')
                return 'stop'
        if slot == 2 and self.food and self.food.ready:
            state = self.food.inspect(frame)
            if state.hud_visible and state.hunger_zero:
                owner.release()
                if state.food_configured:
                    ready = lambda f: f is not None and (
                        self.vision.equipped_score(f) >= .90 or self.food.inspect(f).hud_visible)
                    ok, _, _ = perform_safe_eat(rt, self.food, frame, max_attempts=2,
                                                idle_hud_ready_fn=ready, pre_eat_ready_fn=ready,
                                                pre_eat_settle_s=.12)
                    if ok:
                        return 'ate'
                self.stop_reason = '快捷食物未配置或未确认恢复体力'
                rt.log('快捷食物未配置或未确认恢复体力，停止赶海。')
                return 'stop'
        if slot == 3:
            hit = self.dialogue.detect(frame)
            if hit or has_fishing_social_popup(frame):
                owner.release()
                if not dismiss_fishing_blocking_popup(rt, frame)[0] and hit and hit.kind != 'choice':
                    rt.press_key('skip', post_delay=.35)
                return 'reset'
        if (slot == 4 and self.claim and self.claim.ready
                and time.monotonic() >= self.badge.cooldown_until and find_hud_footprints_badge(
                    rt, frame, self.claim.badge_template) is not None):
            owner.release()
            result = maybe_claim_hud_footprints(rt, frame, self.claim, self.badge, adapter=owner.adapter)
            if result.triggered:
                if result.returned_to_hud:
                    return 'reset'
                self.stop_reason = '领取奖励后未返回主界面'
                return 'stop'
            return 'wait'

    def scan_anchor(self, frame):
        self.owner.release()
        rt = self.rt
        if rt.stopped:
            return None
        map_frame = frame if frame is not None and _is_map_open(rt, frame) else None
        pressed_at = None
        try:
            if map_frame is None:
                pressed_at = time.monotonic()
                rt.press_key(VK_M, post_delay=.45)
                deadline = time.monotonic() + 1.
                while not rt.stopped and time.monotonic() < deadline:
                    candidate = rt.capture()
                    if candidate is not None and _is_map_open(rt, candidate):
                        map_frame = candidate
                        break
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        rt.sleep(min(.15, remaining))
            if map_frame is not None and not rt.stopped:
                xy, _, name = _scan_map_player(rt, map_frame, cached_name=self.player)
                self.player = name or self.player
                if xy is not None:
                    return map_frame, xy
                # The map labels can precede the player marker during the fade.
                # Use the settling time already reserved before closing, without OCR or a swipe.
                if pressed_at is not None and not rt.stopped:
                    remaining = .95 - (time.monotonic() - pressed_at)
                    if remaining > 0:
                        rt.sleep(remaining)
                    settled = rt.capture() if not rt.stopped else None
                    xy = detect_map_player_arrow(settled) if settled is not None else None
                    if xy is not None:
                        return settled, xy
        finally:
            # Even a failed OCR may be the middle of a fade into the map.
            if pressed_at is not None and not rt.stopped:
                remaining = .95 - (time.monotonic() - pressed_at)
                if remaining > 0:
                    rt.sleep(remaining)
            self.map_pending = _close_beach_map(rt) is None

    def map_return(self, now, capture_anchor=None):
        self.owner.release()
        self.returns = [t for t in self.returns if now-t < 180]
        if len(self.returns) >= 4:
            self.rt.log('近期已尝试地图定位 4 次，本次直接在附近找海。')
            return None
        self.returns.append(now)
        view = _MapView(self.rt) if capture_anchor else self.rt
        side, ok, self.player = return_to_coast_via_map(
            view, self.owner.adapter, player_name=self.player,
            segment_fn=lambda f: get_coastal_segmenter().segment(f).ocean_mask, label='赶海')
        if capture_anchor and not self.rt.stopped and view.frame is not None:
            capture_anchor(view.frame, view.player_xy(self.player))
        return side if ok else None


@agent_action('maapetit.beachcombing')
class BeachcombingAction(CustomAction):
    def run(self, context, argv):
        rt = Runtime(context)
        owner = BeachInput(rt._foreground_input())
        try:
            params = parse_custom_param(argv.custom_action_param)
            if getattr(argv, 'node_name', '') == 'MaaPetit_BeachcombingPatrolTest':
                params['patrol_only'] = True
            return self.execute(rt, owner, params)
        finally:
            owner.release()

    @staticmethod
    def pitch(rt, owner, view):
        if view == 'top_down':
            for _ in range(12):
                owner.adapter.check()
                if not relative_camera(rt.controller, 0, 220):
                    raise RuntimeError('无法调整俯视角')
                rt.sleep(.03)

    def execute(self, rt, owner, params):
        # Use the package already registered by the launcher, avoiding duplicate actions.
        if __package__:
            from tidekit.coastal.action import CoastalFishingAction
        else:
            from tidekit.coastal.action import CoastalFishingAction

        only = bool(params.get('patrol_only'))
        strategy = params.get('strategy', 'balanced')
        view = params.get('view', 'top_down')
        if strategy not in ('efficiency', 'balanced', 'thorough') or view not in ('top_down', 'angled'):
            return False
        policy = parse_fishing_stop_policy(params, mode='coastal', patrol_only=only)
        if policy.is_invalid_custom:
            rt.log('请设置有效的收获数量或执行时长。')
            return False
        stop = FishingStopController(policy)
        clock = active_clock()
        mode = params.get("env_mode")
        mode = mode if mode in ("active", "shadow") else None
        env_mgr = BeachEnvManager(mode_override=mode)
        vision = BeachVision(top_down=view == 'top_down')
        if not only and not vision.prompt.ready:
            rt.log('缺少赶海提示模板。')
            return False
        checks = Checks(rt, owner, params, only, vision)
        coastal_pier = CoastalFishingAction()
        island_map = IslandCoastMap()
        trace = _BeachLiveTelemetry(island_map)
        reader = None if only else HarvestReader()
        record_harvest = bool(params.get('record_harvest', True))
        ledger = BeachLedger(clock=clock) if reader and record_harvest else None
        stats_tracker = None if only else FishingSessionTracker(
            '自动赶海', record_harvest=record_harvest, clock=clock, meta=stop.stats_meta())
        final_status, stop_reason = 'failed', '赶海运行异常'
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='beach-vision')
        nav = ocr = anchor_job = retired = None
        running_at_plan = False
        count = tick = slot = 0
        pending_catches = []
        lost_recoveries = 0
        last_deck_failure = None
        local_until = next_water = 0.
        next_check = next_ocr = next_plan = next_near = camera_ready = 0.
        prompt_center = None
        prompt_sample_at = -100.
        prompt_samples = 0
        prompt_reject_at = -100.
        detector = BeachOnnxDetector()
        classifier = BeachStateClassifier()
        planner = BeachPatrol(strategy, view, only, detector, classifier)
        move = Move('init')
        side = None
        reset = False
        stop.start()
        last_flush = clock()
        next_anchor = last_flush + 15.
        next_map_check = last_flush + 1.1
        boost_until = 0.
        last_plan = last_tick = -100.

        def submit_anchor(map_frame, xy):
            nonlocal anchor_job, next_anchor
            if map_frame is not None and xy is not None and anchor_job is None:
                anchor_job = pool.submit(island_map.locate_global, map_frame.copy(), xy)
                next_anchor = clock() + 110.

        def run_check(index, frame):
            start = time.monotonic()
            result = checks.check(index, frame, profile=env_mgr.profile)
            elapsed = round((time.monotonic()-start)*1000)
            if elapsed >= 100:
                trace.log(clock(), 'slow_check', slot=index, ms=elapsed, status=result)
            return result

        def collect_harvest(now):
            nonlocal ocr, count, last_flush
            result, ocr = ocr, None
            name = result.result()
            if name:
                if pending_catches:
                    pending_catches.pop(0)
                count += 1
                rank = BY_ID[BY_NAME[name][0]].rank
                rarity = {3: 'gold', 2: 'purple'}.get(rank, 'normal')
                stats_tracker.record_catch(name, rarity=rarity)
                if ledger:
                    ledger.flush(name)
                    last_flush = now
                trace.log(now, 'harvest', name=name, rarity=rarity, count=count)

        try:
            if not only:
                ensure_tongs_equipped(rt, owner, vision)
                if rt.stopped:
                    return False
            self.pitch(rt, owner, view)
            while not rt.stopped:
                started = time.monotonic()
                owner.adapter.check()
                now = clock()
                if owner.adapter.generation != owner.generation:
                    # A new input generation may have moved the camera independently.
                    owner.inspect_yaw_applied = 0
                    owner.release()
                    reset = True
                if ocr and ocr.done():
                    collect_harvest(now)
                while pending_catches and now-pending_catches[0][0] >= 4.:
                    sent, action = pending_catches.pop(0)
                    trace.log(now, 'harvest_unconfirmed', action=action, sent=round(sent, 3))
                if anchor_job is not None and anchor_job.done():
                    try:
                        anchor = anchor_job.result()
                    except (cv.error, ValueError, TypeError, KeyError, IndexError):
                        anchor = None
                    anchor_job = None
                    if anchor:
                        anchor = island_map.accept_anchor(anchor)
                        boost = anchor['zone'] == 'sand' and anchor['nearest_distance'] > 90
                        boost_until = now + 55. if boost and not planner.in_shoal else 0.
                        trace.log(now, 'anchor', **anchor, lap=island_map.lap,
                                  coverage_pct=round(island_map.coverage_pct, 3))
                    else:
                        next_anchor = now + 220.
                        trace.log(now, 'anchor_miss', reason='no_match')
                reason = stop.check(count)
                if reason:
                    final_status = 'completed'
                    stop_reason = f'达到目标收获 {count} 只' if stop.catch_reason(count) else reason
                    rt.log(f'赶海结束，已确认 {count} 次收获。')
                    return True
                if checks.map_pending:
                    # Block navigation and prompt clicks until a non-map frame is confirmed.
                    owner.release()
                    checks.map_pending = _close_beach_map(rt) is None
                    if checks.map_pending:
                        continue
                    rt.log('检测到意外滞留地图界面，已自动关闭恢复赶海。')
                    reset = True
                if reset:
                    local_until = 0.
                    if nav:
                        if not nav.cancel() and not nav.done():
                            retired = nav
                        nav = None
                    if owner.inspect_yaw_applied:
                        move = Move('inspect-restore', yaw=-owner.inspect_yaw_applied)
                        if not owner.restore_view(rt):
                            stop_reason = '绕礁镜头回正失败'
                            return False
                        now = clock()
                        camera_ready = now + .08
                        trace.log(now, move.state, yaw=move.yaw, reason=str(reset))
                    # Discard a stale future without letting it mutate the next plan.
                    previous = planner
                    planner = BeachPatrol(strategy, view, only, detector, classifier)
                    planner.side = side or previous.side
                    planner.in_shoal = previous.in_shoal
                    planner.green_ratio = previous.green_ratio
                    planner.pixels = previous.pixels
                    planner.inspected_reefs = previous.inspected_reefs.copy()
                    planner.inspect_cooldown = previous.inspect_cooldown
                    planner.inspect_reef = previous.inspect_reef
                    planner.finish_inspect(now)
                    planner.offset = previous.offset
                    planner.width = previous.width
                    planner.band_start = previous.band_start
                    planner.hole_until = previous.hole_until
                    planner.pier_until = previous.pier_until
                    planner.reef_until = previous.reef_until
                    planner.cool = previous.cool.copy()
                    planner.tracks.serial = previous.tracks.serial
                    previous_focus = previous.focus
                    if (previous_focus and previous_focus.kind == 'hole_occupied'
                            and (reset == 'caught' or previous.wait_until)):
                        planner.cool_hole(previous_focus, now)
                    if previous.avoid_start is not None:
                        planner.reef_until = now + 7
                    if reset == 'caught':
                        planner.post_catch_until = owner.cooldown + .85
                        move = Move('search' if planner.in_shoal else 'caught')
                    else:
                        planner.post_catch_until = previous.post_catch_until
                    reset = False
                if owner.shift_up and now >= owner.shift_up:
                    owner.brake()
                if owner.tongs_held and now >= owner.deadline:
                    owner.walk(())
                    owner.release_tongs()
                captured_at = clock()
                frame = rt.capture()
                if frame is None:
                    owner.release()
                    rt.sleep(.1)
                    reset = True
                    continue
                now = clock()
                tick += 1
                change = env_mgr.observe(frame, now)
                profile = env_mgr.profile
                if change is not None:
                    prev, env, metrics = change
                    trace.profile = profile
                    trace.log(now, 'env_switch', prev=prev, env=env, **metrics)
                    rt.log(f'赶海环境切换 {prev} → {env}' if prev else f'赶海初始环境 {env}')
                    # Two-frame guards must use the same thresholds for both observations.
                    prompt_center, prompt_samples = None, 0
                    checks.map_suspected = False
                hit = None if only else vision.detect(frame, profile=profile)
                if hit is not None:
                    cx = (hit.box[0] + hit.box[2]*.5)*.5
                    cy = (hit.box[1] + hit.box[3]*.5)*.5
                    if (prompt_center is not None and now-prompt_sample_at <= .18
                            and (cx-prompt_center[0])**2+(cy-prompt_center[1])**2 <= 48**2):
                        prompt_samples += 1
                    else:
                        prompt_samples = 1
                    prompt_center, prompt_sample_at = (cx, cy), now
                    focus = planner.focus
                    if focus and focus.kind == 'hole_occupied':
                        dx, dy = abs(cx-focus.x), abs(cy-focus.y)
                        near_opening = (dx*dx+dy*dy <= 92**2)
                        rock = focus.reef
                        if rock:
                            x0, y0, w, h = rock.box
                            near_opening |= (max(x0-cx, 0, cx-(x0+w)) <= 26
                                             and max(y0-cy, 0, cy-(y0+h)) <= 26)
                        if not near_opening:
                            if now-prompt_reject_at >= 1.:
                                trace.log(now, 'prompt_unmatched', kind=focus.kind,
                                          prompt=(round(cx), round(cy)), opening=(focus.x, focus.y),
                                          score=round(hit.icon_score, 3))
                                prompt_reject_at = now
                            hit = None
                    if hit is not None and prompt_samples < 2:
                        hit = None
                else:
                    if now-prompt_sample_at > .12:
                        prompt_center = None
                        prompt_samples = 0
                # This guard must also run during tool holds and local shore recovery.
                if now >= next_map_check and not hit and now >= owner.cooldown:
                    next_map_check = now + 1.1
                    if run_check(5, frame):
                        reset = True
                        local_until = 0.
                        next_anchor = clock() + 110.
                        continue
                    now = clock()
                if hit:
                    checks.map_suspected = False
                    held = owner.tongs_held
                    if owner.prompt(now):
                        checks.last_catch_at = time.monotonic()
                        event = 'up' if held else 'click'
                        if owner.icon_attempts == 1 or not pending_catches:
                            pending_catches.append((now, event))
                        stats_tracker.sync(casts=stats_tracker.casts + 1)
                        trace.log(now, event, dt_ms=round((now-last_tick)*1000),
                                  attempt=owner.icon_attempts, phase=planner.hole_phase,
                                  kind=focus.kind if focus else None,
                                  prompt=(round(cx), round(cy)),
                                  score=round(hit.icon_score, 5), scale=hit.scale)
                        trace.snapshot(now, planner, move, count, event=event, frame=frame, box=hit.box)
                        stats_tracker.flush()
                        # Both inputs stop walking. Discard any pre-click navigation
                        # result before the cooldown ends. Only harvest OCR increments count.
                        reset = 'caught'
                elif not only and vision.near_prompt and now >= next_near:
                    near = vision.near_prompt
                    trace.log(now, 'near_prompt', score=round(near.icon_score, 5),
                              box=near.box, scale=near.scale)
                    next_near = now + .75
                if reader and ocr is None and now >= next_ocr:
                    ocr = pool.submit(reader.observe, frame[378:450, :230].copy(), now)
                    next_ocr = now + (.06 if pending_catches else .09)
                if ledger and now-last_flush >= 30:
                    ledger.flush()
                    last_flush = now
                focus = planner.focus or planner.tracks.target
                anchor = island_map.anchor or {}
                trace.log(now, 'tick', mode=move.state, side=side, yaw=move.yaw, sprint=bool(move.sprint),
                          env=profile.name, zone=planner.zone, det=planner.tracks.backend, cls=planner.tracks.cls_status,
                          map=trace.map_status(), lap=island_map.lap, gx=anchor.get('gx'), gy=anchor.get('gy'),
                          coverage_pct=round(island_map.coverage_pct, 3), remaining_reefs=island_map.remaining_reefs,
                          map_sand_boost=planner.map_sand_boost, inspect_phase=planner.inspect_phase,
                          hole_cls=planner.tracks.last_hole_cls, hole_scores=planner.tracks.hole_scores,
                          hole_evidence=planner.tracks.hole_evidence, hole_phase=planner.hole_phase,
                          stand=planner.hole_stand, keys=move.keys, focused=bool(planner.focus),
                          applied_yaw=owner.inspect_yaw_applied,
                          targets=len(planner.tracks.targets), source=focus.source if focus else None,
                          xy=(focus.x, focus.y) if focus else None,
                          running_at_plan=running_at_plan,
                          conf=round(focus.conf, 3) if focus else None, age=focus.age if focus else None,
                          green_ratio=round(planner.green_ratio, 3), pixels=planner.pixels,
                          kind=focus.kind if focus else None,
                          band='inner' if planner.inner_band else 'outer',
                          interval_ms=round((now-last_tick)*1000) if last_tick >= 0 else 0,
                          offset=round(planner.offset), width=round(planner.width),
                          held=owner.tongs_held, count=count)
                last_tick = now
                if reset == 'caught':
                    # Do not let local recovery overwrite the post-catch reset or resume movement.
                    continue
                # Continue checking prompts and harvesting OCR on every local recovery frame.
                if local_until:
                    if now >= next_water or now >= local_until:
                        seg = get_coastal_segmenter().segment(frame)
                        pixels = cv.countNonZero(seg.ocean_mask) if seg is not None else 0
                        now = clock()
                        next_water = now + .15
                        if pixels >= 18000 or now >= local_until:
                            owner.walk(())
                            local_until = 0.
                            if pixels >= 18000:
                                lost_recoveries = 0
                            else:
                                lost_recoveries += 1
                            trace.log(now, 'local_return', pixels=pixels, failures=lost_recoveries)
                            if lost_recoveries >= 3:
                                stop_reason = '连续 3 次地图定位及本地找海均未恢复海岸'
                                rt.log(stop_reason)
                                return False
                            reset = True
                        else:
                            keys = ('forward', side) if side else ('forward',)
                            move = Move('local-return', keys)
                            owner.apply(move, frame, now)
                    rt.sleep(.025)
                    continue
                if now >= max(owner.cooldown, owner.last_hit+.22):
                    if now >= next_check and (not owner.tongs_held or slot == 0):
                        busy = planner.focus or planner.inspect_reef or planner.pier_seen
                        defer_bag = (slot == 1 and busy and
                                     time.monotonic()-checks.last_catch_at > 4.)
                        status = None if defer_bag else run_check(slot, frame)
                        if status == 'ate':
                            stats_tracker.sync(eats=stats_tracker.eats + 1)
                            stats_tracker.flush(force=True)
                            status = 'reset'
                        next_check = now + .18
                        slot = (slot+1) % 5
                        if status == 'stop' or rt.stopped:
                            final_status, stop_reason = checks.stop_status, checks.stop_reason
                            return False
                        if status:
                            reset = True
                            if status == 'reset':
                                self.pitch(rt, owner, view)
                            owner.cooldown = clock()+.24
                            continue
                    elif owner.tongs_held and now >= next_check:
                        slot = 0
                    if nav and nav.done():
                        move = nav.result()
                        nav = None
                        now = clock()
                        side = planner.side
                        if now - submitted > .75:
                            owner.release()
                            reset = True
                            continue
                        last_plan = now
                        if move.state == 'pier-bypass':
                            owner.release()
                            boost_until = 0.
                            planner.map_sand_boost = False
                            pier_state, pier_ocean = planner.pier_payload
                            near_feet = int(getattr(pier_state, 'near_feet_px', 0))
                            if pier_ocean is not None and cv.countNonZero(pier_ocean) >= 12000:
                                real_side = detect_ocean_side(nav_frame, pier_ocean)
                                if real_side is not None:
                                    side = planner.side = real_side
                            trace.snapshot(now, planner, move, count, event='pier')
                            coastal_pier._last_pier_bypass_mode = 'blocked'
                            try:
                                bypassed = coastal_pier._bypass_pier_obstacle(
                                    rt, owner.adapter, side, desired_offset_px=planner.offset,
                                    tracker=None, near_feet_px=near_feet,
                                    init_frame=nav_frame, init_ocean=pier_ocean)
                                if rt.stopped:
                                    return False
                                after = rt.capture()
                                seg = get_coastal_segmenter().segment(after) if after is not None else None
                                after_near = None
                                if seg is not None:
                                    after_near = int(analyze_pier_obstacle(seg.pier_mask).near_feet_px)
                                    if after_near >= 2200:
                                        bypassed = False
                                    if not bypassed and cv.countNonZero(seg.ocean_mask) >= 12000:
                                        side = detect_ocean_side(after, seg.ocean_mask) or side
                                finished = clock()
                                deck_failure = not bypassed and max(near_feet, after_near or 0) >= 2200
                                escape = (deck_failure and last_deck_failure is not None
                                          and finished - last_deck_failure <= 40.)
                                last_deck_failure = finished if deck_failure and not escape else None
                                trace.log(finished, 'pier_bypass', ok=bool(bypassed),
                                          mode=getattr(coastal_pier, '_last_pier_bypass_mode', ''),
                                          near_feet_px=near_feet, after_near=after_near,
                                          side=side, inland_escape=escape)
                                if escape:
                                    yaw = 600 if side == 'left' else -600
                                    if not owner.turn(rt, Move('pier-escape', yaw=yaw)):
                                        stop_reason = '码头向内陆转向失败'
                                        return False
                                    owner.walk(('forward',))
                                    rt.sleep(1.2)
                                    if rt.stopped:
                                        return False
                                elif not bypassed:
                                    turned_side = coastal_pier._turn_around(
                                        rt, owner.adapter, side, desired_offset_px=planner.offset,
                                        tracker=None)
                                    if rt.stopped:
                                        return False
                                    if getattr(coastal_pier, '_last_turnaround_found_coast', False):
                                        side = turned_side
                            finally:
                                owner.release()
                            planner.pier_until = clock() + 10.
                            self.pitch(rt, owner, view)
                            reset = True
                            continue
                        trace.snapshot(now, planner, move, count)
                        if move.state == 'map':
                            boost_until = 0.
                            mapped_side = checks.map_return(now, submit_anchor if island_map.ready else None)
                            if rt.stopped:
                                return False
                            self.pitch(rt, owner, view)
                            if mapped_side:
                                side = mapped_side
                                reset = True
                                continue
                            rt.log('地图暂未定位到外海边缘，执行本地向海回撤找海。')
                            if not side:
                                for _ in range(6):
                                    owner.adapter.check()
                                    if not relative_camera(rt.controller, 120, 0):
                                        break
                                    rt.sleep(.025)
                            next_water = clock()
                            local_until = next_water + 2.4
                            continue
                        if move.state == 'lane' and move.keys:
                            lost_recoveries = 0
                            if (island_map.ready and now >= next_anchor and anchor_job is None
                                    and not planner.in_shoal and not planner.pier_seen and abs(move.yaw) <= 12
                                    and not planner.focus and not planner.inspect_reef
                                    and not owner.inspect_yaw_applied and not owner.tongs_held
                                    and now >= planner.post_catch_until and not hit):
                                next_anchor = now + 110.
                                location = checks.scan_anchor(frame)
                                if location and not rt.stopped:
                                    submit_anchor(*location)
                                elif not rt.stopped:
                                    next_anchor = clock() + 220.
                                    trace.log(clock(), 'anchor_miss', reason='no_player')
                                # Never reuse the pre-map frame for steering or motion detection.
                                planner.prev = planner.stalled = None
                                planner.walking = False
                                next_plan = tick + 1
                                continue
                        owner.apply(move, frame, now)
                        if move.yaw:
                            # This frame predates the camera command. Plan again on a fresh capture.
                            next_plan = tick + 1
                            if not owner.turn(rt, move):
                                stop_reason = '镜头转向失败'
                                return False
                            if abs(move.yaw) >= 22:
                                camera_ready = clock() + (.08 if abs(move.yaw) >= 40 else .05)
                            continue
                    elif now-last_plan > .45 and (owner.keys or owner.tongs_held):
                        # Brake stale movement without releasing a live hold before the prompt.
                        owner.walk(())
                        owner.brake()
                    if retired is not None and retired.done():
                        retired = None
                    if nav is None and retired is None and tick >= next_plan and captured_at >= camera_ready:
                        submitted = clock()
                        if planner.in_shoal:
                            boost_until = 0.
                        planner.map_sand_boost = submitted < boost_until
                        # The pose probe must receive the same image as the segmented ocean mask.
                        nav_frame = frame
                        running_at_plan = bool(_is_sprinting(nav_frame))
                        nav = pool.submit(planner.step, nav_frame, submitted, running_at_plan,
                                          profile=profile)
                        next_plan = tick + 1
                delay = 1/30 - (time.monotonic()-started)
                if delay > 0:
                    rt.sleep(delay)
            final_status, stop_reason = 'stopped', '手动停止'
            return False
        except Exception as exc:
            final_status, stop_reason = 'failed', str(exc) or type(exc).__name__
            raise
        finally:
            try:
                try:
                    if (owner.inspect_yaw_applied and not rt.stopped
                            and owner.adapter.generation == owner.generation):
                        owner.restore_view(rt)
                finally:
                    owner.release()
                    pool.shutdown(wait=True)
                if ocr is not None:
                    collect_harvest(clock())
            finally:
                if stats_tracker:
                    if rt.stopped:
                        final_status, stop_reason = 'stopped', '手动停止'
                    stats_tracker.finish(status=final_status, stop_reason=stop_reason)
                if reader:
                    reader.close()
                if detector:
                    detector.close()
                classifier.close()
                if ledger:
                    ledger.flush()
