"""Seeded, in-memory optical regressions. Requires NumPy and OpenCV only."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/env_sim")]

from tidekit.beach.env import BeachEnvManager
from tidekit.coastal.env_profiles import CoastalEnvironmentSelector, load_coastal_settings
from tidekit.vision.env_optical_features import extract_optical_features, weather_particle_evidence
from calibration import parse_samples, trained
from classifier import classify, features, target
from optics import Optics, default_state
from scenes import MODULES, render


def frame(module, hour, weather, seed=531):
    state = "snow_cover" if weather.endswith("Snow") else default_state(weather)
    return render(Optics(), module, hour, weather, state, seed)[0]


class OpticsTests(unittest.TestCase):
    def test_render_reproducibility(self):
        image = frame("coastal", 12, "HeavyRain")
        self.assertEqual(image.shape, (720, 1280, 3))
        self.assertEqual(image.dtype, np.uint8)
        np.testing.assert_array_equal(image, frame("coastal", 12, "HeavyRain"))
        self.assertFalse(np.array_equal(image, frame("coastal", 12, "HeavyRain", seed=532)))

    def test_day_precipitation_and_feature_parity(self):
        for module in MODULES:
            for weather, evidence in (("HeavyRain", "rain"), ("HeavySnow", "snow")):
                with self.subTest(module=module, weather=weather):
                    image = frame(module, 12, weather)
                    live = extract_optical_features(image)
                    diagnostic = features(image)
                    self.assertEqual(weather_particle_evidence(live), evidence)
                    self.assertEqual(classify(module, diagnostic, None), "day_" + evidence)
                    for key in ("dots", "streaks", "waterH", "snow", "V"):
                        self.assertEqual(live[key], diagnostic[key])
                    self.assertEqual((live["p24"], live["p78"]), (diagnostic["low"], diagnostic["high"]))

    def test_night_takes_precedence_over_rain(self):
        for module in MODULES:
            with self.subTest(module=module):
                night = features(frame(module, 3, "HeavyRain"))
                noon = features(frame(module, 12, "HeavyRain"))
                self.assertLess(night["V"], noon["V"])
                self.assertEqual(classify(module, night, None), "night_dark" if module == "coastal" else "night")

    def test_transition_hour_targets(self):
        self.assertEqual(target("river", 5.25, "HeavyRain"), "twilight")
        self.assertEqual(target("coastal", 18, "HeavySnow"), "sunset_warm")
        self.assertEqual(target("beach", 18, "Clear"), "dusk")
        self.assertEqual(target("river", 12, "Cloudy"), "day_overcast")

    def test_bad_frames_cannot_cast_votes(self):
        manager = BeachEnvManager()
        for bad in (None, np.zeros((72, 128, 3), np.uint8), np.ones((8, 8, 3), np.uint8),
                    np.ones((72, 128), np.uint8), np.ones((72, 128, 3), np.float32)):
            self.assertIsNone(extract_optical_features(bad))
            self.assertIsNone(manager.observe(bad, 0))
        self.assertIsNone(manager.current_name)

    def test_coastal_dwell_gap_and_shadow(self):
        profiles, _ = load_coastal_settings()
        selector = CoastalEnvironmentSelector(profiles, lambda _: None)
        mask = np.ones((720, 1280), np.uint8)
        clear = frame("coastal", 12, "Clear")
        rain = frame("coastal", 12, "HeavyRain")
        self.assertTrue(selector.observe(clear, mask, 0, safe=True))
        self.assertEqual(selector.profile.bucket, "day_bright")
        for now in (1, 3, 5, 9, 11, 13):
            self.assertFalse(selector.observe(rain, mask, now, safe=True))
        self.assertTrue(selector.observe(rain, mask, 15, safe=True))
        self.assertEqual(selector.profile.bucket, "day_rain")
        logs = []
        shadow = CoastalEnvironmentSelector(profiles, logs.append, env_mode="shadow")
        self.assertTrue(shadow.observe(rain, mask, 0, safe=True))
        self.assertEqual(shadow.profile.bucket, "day_bright")
        self.assertIn("proposed=day_rain", logs[0])

    def test_beach_sampling_cadence_and_shadow(self):
        manager = BeachEnvManager(mode_override="active")
        rain = frame("beach", 12, "HeavyRain")
        night = frame("beach", 3, "HeavyRain")
        self.assertEqual(manager.observe(rain, 0)[1], "day_rain")
        for now in (1, 2, 3, 4, 6, 8):
            self.assertIsNone(manager.observe(night, now))
        self.assertEqual(manager.observe(night, 9)[:2], ("day_rain", "night"))
        shadow = BeachEnvManager(mode_override="shadow")
        with patch("tidekit.core.message_log.write_message") as log:
            _, actual, metrics = shadow.observe(rain, 0)
            self.assertEqual(actual, metrics["legacy"])
            self.assertEqual(metrics["proposed"], "day_rain")
            self.assertNotEqual(actual, metrics["proposed"])
            log.assert_called_once()

    def test_calibration_rejects_bad_rgb_and_uses_median(self):
        def samples(rgb):
            return parse_samples([dict(hour=12, weather="Clear", materials={"sea": rgb})])

        for bad in ([[0, 0]], [[0, 0, 256]], [[0, -1, 1]], [[0, float("nan"), 0]]):
            with self.assertRaises(ValueError):
                list(samples(bad))
        rgb = [35, 156, 199]
        fit = trained(Optics(), samples([rgb]))
        self.assertEqual(fit, trained(Optics(), samples([rgb, [255, 255, 255], rgb])))
        json.dumps(fit, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
