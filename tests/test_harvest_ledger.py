"""Shared harvest ledger, stop-policy enforcement and UTC+8 06:00 day boundary tests."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidekit.core.clock import server_day_key
from tidekit.core.fishing_stats import FishingSessionTracker, stats_path
from tidekit.core.fishing_stop import FishingStopController, parse_fishing_stop_policy


class HarvestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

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
