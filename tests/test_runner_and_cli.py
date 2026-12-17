"""Runner CLI, exit code, atomic snapshot and graceful stop tests."""
from contextlib import redirect_stderr, redirect_stdout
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidekit.options import load_options
from tidekit.runner import Status

TEMPLATE = ROOT / "config/suite_config.example.json"
RUNNER = [sys.executable, "-B", "-S", "-X", "utf8", str(ROOT / "tidekit/runner.py")]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def save(self, data):
        path = self.temp / "配置.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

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

    def test_batch_launchers_crlf_and_dryrun(self):
        launchers = {
            "一键后台钓海鱼.bat": "--auto-coastal-fish",
            "一键后台钓河鱼.bat": "--auto-river-fish",
            "一键后台赶海.bat": "--auto-beachcombing",
            "查看今日产物日报.bat": "--show-report",
        }
        for name, flag in launchers.items():
            with self.subTest(launcher=name):
                raw = (ROOT / name).read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{name} must not have UTF-8 BOM")
                self.assertIn(b"\r\n", raw, f"{name} must use CRLF")
                self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), f"{name} contains bare LF")
                if os.name == "nt":
                    copy = self.temp / name
                    copy.write_bytes(raw)
                    (self.temp / "TideKit.exe").write_bytes(b"")
                    env = dict(os.environ, TIDEKIT_DRYRUN="1")
                    res = subprocess.run(
                        ["cmd.exe", "/d", "/c", str(copy)],
                        cwd=self.temp,
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(res.stderr.strip(), "")
                    self.assertIn(flag, res.stdout)


if __name__ == "__main__":
    unittest.main()
