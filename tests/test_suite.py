"""Standard-library regression suite. No window, native runtime, or model required."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from beach_env import BeachEnvManager
from coastal_env_profiles import BASELINE, load_coastal_settings
from daily.clock import server_day_key
from fishing_stats import FishingSessionTracker, stats_path
from fishing_stop import FishingStopController, parse_fishing_stop_policy
from river_fishing_profiles import PROFILES, RiverEnvironment, load_river_settings
from standalone_runner import Status
from suite_options import ENTRIES, load_options, overrides

TEMPLATE = ROOT / "config/suite_config.example.json"
RUNNER = [sys.executable, "-B", "-S", "-X", "utf8", str(ROOT / "agent/standalone_runner.py")]


class ScratchCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def save(self, data):
        path = self.temp / "配置.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path


class RunnerTests(ScratchCase):
    def run_cli(self, *args, code=0):
        result = subprocess.run([*RUNNER, *args], cwd=self.temp, capture_output=True,
                                encoding="utf-8", timeout=15)
        self.assertEqual(result.returncode, code, result.stderr)
        return result

    def test_list_tasks(self):
        result = self.run_cli("--list-tasks")
        self.assertEqual(json.loads(result.stdout), ["fishing_coastal", "fishing_river", "beachcombing"])
        self.assertEqual(result.stderr, "")

    def test_unknown_task_rejected_by_parser(self):
        result = self.run_cli("--task", "unknown_task", code=2)
        self.assertIn("unknown_task", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_config_failure_precedes_engine_start(self):
        status = self.temp / "状态.json"
        cfg = load_options(TEMPLATE)
        cfg["tasks"]["beachcombing"]["strategy"] = "invalid"
        for path in (self.save(cfg), self.temp / "missing.json"):
            with self.subTest(path=path):
                result = self.run_cli("--task", "beachcombing", "--config", path,
                                      "--status-file", status, code=1)
                events = [json.loads(s) for s in result.stdout.splitlines()]
                self.assertEqual([e["state"] for e in events], ["starting", "failed"])
                self.assertEqual(json.loads(status.read_bytes()), events[-1])
                self.assertIn("missing.json" if not path.exists() else "赶海策略", events[-1]["message"])

    def test_stop_before_window_search(self):
        signal = self.temp / "stop"
        signal.touch()
        status = self.temp / "状态.json"
        result = self.run_cli("--task", "fishing_river", "--config", TEMPLATE,
                              "--stop-file", signal, "--status-file", status)
        events = [json.loads(s) for s in result.stdout.splitlines()]
        self.assertEqual([e["state"] for e in events], ["starting", "stopped"])
        self.assertEqual(json.loads(status.read_bytes()), events[-1])

    def test_atomic_snapshot_publication(self):
        path = self.temp / "子目录" / "状态.json"
        status = Status(path, "fishing_coastal")
        output = io.StringIO()
        replace = os.replace

        def inspect(src, dst):
            self.assertEqual(Path(src).parent, path.parent)
            self.assertEqual(Path(dst), path)
            self.assertEqual(json.loads(path.read_bytes())["state"], "starting")
            self.assertEqual(json.loads(Path(src).read_bytes())["state"], "running")
            replace(src, dst)

        with redirect_stdout(output):
            status.emit("starting")
            with patch("os.replace", side_effect=inspect) as publish:
                status.emit("running", "海岸")
                publish.assert_called_once()
            status.emit(message="鱼" * 420)
        snapshot = json.loads(path.read_bytes())
        self.assertEqual(snapshot, json.loads(output.getvalue().splitlines()[-1]))
        self.assertEqual(snapshot["state"], "running")
        self.assertEqual(snapshot["last_log"], "鱼" * 400)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_publish_error_keeps_previous_snapshot_and_cleans_temp(self):
        path = self.temp / "status.json"
        status = Status(path, "fishing_river")
        error = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(error):
            status.emit("running")
            previous = path.read_bytes()
            with patch("os.replace", side_effect=OSError("disk failure")):
                status.emit("stopping")
            self.assertIn("disk failure", error.getvalue())
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(self.temp.iterdir()), [path])
            status.emit("stopped")
        self.assertEqual(json.loads(path.read_bytes())["state"], "stopped")


class OptionsTests(ScratchCase):
    def setUp(self):
        super().setUp()
        self.cfg = load_options(TEMPLATE)

    def check_field(self, path, valid, invalid):
        for allowed, values in ((True, valid), (False, invalid)):
            for value in values:
                with self.subTest(field=path, value=value):
                    self.check_value(path, value, allowed)

    def check_value(self, path, value, allowed):
        cfg = deepcopy(self.cfg)
        parent = cfg
        *keys, field = path.split(".")
        for key in keys:
            parent = parent[key]
        parent[field] = value
        saved = self.save(cfg)
        if allowed:
            self.assertEqual(load_options(saved), cfg)
        else:
            with self.assertRaises(ValueError):
                load_options(saved)

    def test_all_overrides(self):
        for task, node in ENTRIES.items():
            inputs = self.cfg["tasks"][task]
            inputs.update(custom_stop=True, custom_target_catches=615, auto_claim_footprints=True,
                          close_game=True, env_mode="shadow")
            self.cfg["game_keys"]["map"] = "F9"
            before = deepcopy(self.cfg)
            data = overrides(self.cfg, task)
            self.assertEqual(data["MaaPetit_Key_Map"]["custom_action_param"]["key"], "F9")
            self.assertEqual(data[node]["custom_action_param"],
                             {k: v for k, v in inputs.items() if k != "close_game"})
            self.assertEqual(self.cfg, before)

    def test_schema_and_task_isolation(self):
        self.check_field("schema_version", [1], [True, 2, "1"])
        self.check_field("selected_task", list(ENTRIES), ["river"])
        self.check_field("tasks.fishing_river.strategy", [], ["balanced"])
        del self.cfg["tasks"]["fishing_coastal"]["auto_eat"]
        with self.assertRaisesRegex(ValueError, "auto_eat"):
            load_options(self.save(self.cfg))

    def test_runtime_bounds(self):
        self.check_field("start_timeout", [30, 900], [29, 901, True])
        self.check_field("runtime.focus_lost", ["pause", "return", "background"], ["ignore"])
        self.check_field("runtime.display_profile", ["Windowed16x9", "Fullscreen16x10"], ["4x3"])
        for key in ("max_retries", "max_wait_seconds"):
            self.check_field(f"runtime.network_reconnect.{key}", [0], [-1, False])

    def test_coastal_patrol(self):
        self.check_field("tasks.fishing_coastal.coast_offset_px", [-40, 260], [-41, 261])
        self.check_field("tasks.fishing_coastal.patrol_profile", ["contour_2d", "current"], ["auto"])
        self.check_field("tasks.fishing_coastal.allow_start_map_return", [False, True], [1, "true"])

    def test_river_patrol(self):
        self.check_field("tasks.fishing_river.bank_offset_px", [32, 85], [31, 86])
        self.check_field("tasks.fishing_river.max_spot_casts", [1, 16], [0, 17, True])

    def test_fishing_timeouts_and_quality(self):
        for task, low, high in (("fishing_coastal", 15, 60), ("fishing_river", 6, 30)):
            self.check_field(f"tasks.{task}.bite_timeout", [8, 12.5, 40],
                             [7.99, 40.01, float("nan"), float("inf"), True])
            self.check_field(f"tasks.{task}.reel_timeout", [low, high], [low - .1, high + .1])
            self.check_field(f"tasks.{task}.target_quality", ["all", "gold_priority", "gold_only"], ["rare"])

    def test_beach_strategy_and_view(self):
        self.check_field("tasks.beachcombing.strategy", ["efficiency", "balanced", "thorough"], ["fast"])
        self.check_field("tasks.beachcombing.view", ["top_down", "angled"], ["side"])

    def test_task_limits_and_modes(self):
        for task in ENTRIES:
            self.check_field(f"tasks.{task}.env_mode", ["profile", "shadow", "active"], ["auto"])
            self.check_field(f"tasks.{task}.max_catches", [0, 500], [-1, 501, False])
            self.check_field(f"tasks.{task}.custom_stop", [False], [True])
            self.check_field(f"tasks.{task}.custom_max_duration_minutes", [0], [-1])
            cfg = deepcopy(self.cfg)
            cfg["tasks"][task].update(custom_stop=True, custom_target_catches=615)
            self.assertEqual(load_options(self.save(cfg)), cfg)

    def test_movement_bindings(self):
        self.check_field("game_keys.left", ["A"], ["d", "MouseRight", "Ctrl+A", "F25"])


class EnvironmentTests(ScratchCase):
    def test_shipped_profiles(self):
        for source, key, profiles, size in (
            ("config/coastal_env_profiles.json", "environments", load_coastal_settings()[0], 7),
            ("config/river_env_profiles.json", "profiles", load_river_settings()[0], 11),
            ("resource/model/beach/beach_env_profiles.json", "profiles", BeachEnvManager().profiles, 6),
        ):
            with self.subTest(source=source):
                raw = json.loads((ROOT / source).read_bytes())
                self.assertEqual(raw.get("schema_version", raw.get("version")), 2)
                self.assertTrue(raw[key])
                self.assertLessEqual(set(raw[key]), set(profiles))
                self.assertEqual(len(profiles), size)
                with self.assertRaises(TypeError):
                    profiles["extra"] = None

    def test_mode_precedence_for_all_modules(self):
        for saved in ("active", "shadow"):
            path = self.save(dict(schema_version=2, version=2, env_mode=saved))
            for override, expected in ((None, saved), ("profile", saved), ("active", "active"), ("shadow", "shadow")):
                with self.subTest(saved=saved, override=override):
                    self.assertEqual(load_coastal_settings(path, mode_override=override)[1], expected)
                    self.assertEqual(RiverEnvironment.from_config(path, mode_override=override).env_mode, expected)
                    self.assertEqual(BeachEnvManager(path, mode_override=override).env_mode, expected)

    def test_corrupt_profile_retains_explicit_shadow(self):
        path = self.temp / "broken.json"
        path.write_text("{", encoding="utf-8")
        for override, expected in (("profile", "active"), ("shadow", "shadow")):
            self.assertEqual(load_coastal_settings(path, mode_override=override)[1], expected)
            self.assertEqual(load_river_settings(path, mode_override=override)[1], expected)
            self.assertEqual(BeachEnvManager(path, mode_override=override).env_mode, expected)

    def test_coastal_locked_bucket_and_shadow_baseline(self):
        change = {"red_line": {"ridge_min": 52, "ridge_confirm_frames": -1}}
        path = self.save(dict(schema_version=2, environments=dict(day_bright=change, day_rain=change)))
        active, _ = load_coastal_settings(path, mode_override="active")
        shadow, _ = load_coastal_settings(path, mode_override="shadow")
        self.assertEqual(active["day_bright"].red_line, BASELINE.red_line)
        self.assertEqual(active["day_rain"].red_line.ridge_min, 52)
        self.assertEqual(active["day_rain"].red_line.ridge_confirm_frames, 3)
        self.assertEqual(shadow["day_rain"].red_line, BASELINE.red_line)

    def test_river_fill_and_shadow_recovery(self):
        patch = {"crop_confidence": .61, "water_fill": {"bg": [2, -2]}}
        path = self.save(dict(version=2, profiles=dict(day_sunny=patch, day_rain=patch)))
        active, _ = load_river_settings(path)
        shadow, _ = load_river_settings(path, mode_override="shadow")
        self.assertEqual(active["day_sunny"], PROFILES["day_sunny"])
        self.assertEqual(active["day_rain"].crop_confidence, .61)
        self.assertEqual(active["day_rain"].water_fill, PROFILES["day_rain"].water_fill)
        for name in ("twilight", "dusk"):
            self.assertIsNotNone(active[name].water_fill)
            self.assertIsNone(shadow[name].water_fill)

    def test_river_weak_night_votes_and_reset(self):
        env = RiverEnvironment(observed="twilight", weak_night=True)
        self.assertEqual(env.select().name, "twilight")
        env.observed = "night"
        for _ in range(8):
            self.assertEqual(env.select().name, "twilight")
        env.observed = None
        env.select()
        env.observed = "night"
        for _ in range(15):
            self.assertEqual(env.select().name, "twilight")
        self.assertEqual(env.select().name, "night")

    def test_beach_locked_bucket_and_shadow_thresholds(self):
        change = {"rock_opening": {"max_val": 78}}
        path = self.save(dict(version=2, profiles=dict(day_clear=change, night=change)))
        active = BeachEnvManager(path)
        shadow = BeachEnvManager(path, mode_override="shadow")
        self.assertEqual(active.profiles["day_clear"].rock_opening["max_val"], 124)
        self.assertEqual(active.profiles["night"].rock_opening["max_val"], 78)
        self.assertEqual(shadow.profiles["night"].rock_opening["max_val"], 96)
        with self.assertRaises(TypeError):
            active.profiles["night"].rock_opening["max_val"] = 0


class HarvestTests(ScratchCase):
    def test_limits(self):
        params = dict(custom_stop=True, custom_target_catches=2, custom_max_duration_minutes=1)
        clock = [1.0]
        policy = parse_fishing_stop_policy(params, mode="coastal")
        stop = FishingStopController(policy, now_fn=lambda: clock[0])
        stop.start()
        self.assertIsNone(stop.check(1))
        self.assertTrue(stop.check(2))
        clock[0] += 60.0
        self.assertTrue(stop.check(0))
        self.assertFalse(parse_fishing_stop_policy({"max_catches": 0}, mode="river").effective_target_catches)

    def test_ledger(self):
        for mode, item in (("river", "草鱼"), ("自动赶海", "海胆"), ("coastal", "海鱼")):
            session = FishingSessionTracker(mode, root=self.temp)
            session.record_catch(item)
            self.assertTrue(session.finish(status="stopped"))
            self.assertFalse(session.finish())
        doc = json.loads(stats_path(self.temp).read_bytes())
        sessions = [s for day in doc["days"].values() for s in day["sessions"]]
        self.assertEqual(sum(s["catches"] for s in sessions), 3)
        self.assertTrue(all(s["status"] == "stopped" for s in sessions))
        self.assertEqual({s["mode"] for s in sessions}, {"river", "自动赶海", "coastal"})

    def test_record_disabled(self):
        session = FishingSessionTracker("自动赶海", root=self.temp, record_harvest=False)
        session.record_catch("海胆")
        session.finish()
        self.assertEqual(session.catches, 1)
        self.assertFalse(stats_path(self.temp).exists())

    def test_game_day(self):
        for hour, expected in [(21, "2026-01-01"), (22, "2026-01-02")]:
            self.assertEqual(server_day_key(datetime(2026, 1, 1, hour, tzinfo=timezone.utc)), expected)


if __name__ == "__main__":
    unittest.main()
