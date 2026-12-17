"""Schema validation, keybinding conflict detection and pipeline override tests."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidekit.options import ENTRIES, load_options, overrides

TEMPLATE = ROOT / "config/suite_config.example.json"


class OptionsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.cfg = load_options(TEMPLATE)

    def save(self, data):
        path = self.temp / "配置.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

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


if __name__ == "__main__":
    unittest.main()
