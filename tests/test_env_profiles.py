"""Multi-environment lighting bucket, locked baseline and shadow-mode override tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidekit.beach.env import BeachEnvManager
from tidekit.coastal.env_profiles import BASELINE, load_coastal_settings
from tidekit.river.profiles import PROFILES, RiverEnvironment, load_river_settings


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def save(self, data):
        path = self.temp / "配置.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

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


if __name__ == "__main__":
    unittest.main()
