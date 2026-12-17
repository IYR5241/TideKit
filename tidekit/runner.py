"""Single-process MaaFramework runner. No external agent, server or UI needed."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
from threading import Event, Lock
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tidekit.core.file_io import write_json
from tidekit.options import ENTRIES, load_options, overrides

WINDOW_CLASS = re.compile(r"^(UnityWndClass|UnrealWindow)$")
WINDOW_TITLE = re.compile(r"^\s*(Petit\s*Planet|星布谷地)\s*$")
CAPTURE = ("FramePool", "DXGI_DesktopDup_Window", "ScreenDC", "PrintWindow")


class Status:
    """Newline-delimited events on stdout, atomic latest snapshot for WinForms."""
    def __init__(self, path, task):
        self.path = path
        self.task = task
        self.lock = Lock()
        self.state = "starting"
        self.last = ""
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, state=None, message="", **details):
        with self.lock:
            self.state = state or self.state
            if not state:
                self.last = str(message)[-400:]
            record = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                          task=self.task, pid=os.getpid(), state=self.state,
                          message=str(message), last_log=self.last, **details)
            try:
                print(json.dumps(record, ensure_ascii=False), flush=True)
            except OSError:
                pass
            if self.path:
                try:
                    write_json(self.path, record)
                except OSError as exc:
                    print(f"状态文件写入失败 {exc}", file=sys.stderr)


def load_engine():
    from maa.library import Library
    Library.open(ROOT / "maafw")
    from maa.define import LoggingLevelEnum
    from maa.resource import Resource
    from maa.tasker import Tasker
    from tidekit.core.registration import local_registration
    from maa.custom_action import CustomAction
    Tasker.set_log_dir(ROOT / "logs/framework")
    Tasker.set_stdout_level(LoggingLevelEnum.Off)
    Tasker.set_save_on_error(False)
    resource = Resource()
    resource.use_cpu()
    with local_registration(resource) as handlers:
        from tidekit.beach import action as beach_action
        from tidekit.coastal import action as coastal_action
        from tidekit.river import action as river_action
        from tidekit.tasks import close_game, game_key, start_game
        from tidekit.vision import ui_template

    class Settings(CustomAction):
        def run(self, context, argv):
            return True

    if not resource.register_custom_action("maapetit.feature_settings", Settings()):
        raise RuntimeError("运行选项节点注册失败")
    if not resource.post_bundle(ROOT / "resource").wait().succeeded:
        raise RuntimeError("资源加载失败，详见 logs/framework")
    return resource, handlers


def self_check(resource, cfg):
    from maa.library import Library
    from tidekit.core.client_config import node_action_params, read_json
    from tidekit.vision.ort_ctypes import create_ort_session
    from tidekit.beach.env import BeachEnvManager
    from tidekit.river.profiles import load_river_settings
    from tidekit.coastal.env_profiles import load_coastal_settings
    from tidekit.beach.vision import BeachVision
    from tidekit.beach.coast_map import IslandCoastMap
    from tidekit.vision.claim_assist import CollectionAssistVision
    from tidekit.vision.dialogue import DialogueDetector
    from tidekit.vision.entry_overlay import EntryOverlay
    from tidekit.vision.fishing_vision import FishingVision
    from tidekit.vision.food_vision import FoodVision
    import cv2
    import numpy as np

    actions = set(resource.custom_action_list)
    recognitions = set(resource.custom_recognition_list)
    nodes = set(resource.node_list)
    required = {"MaaPetit_StartGame", "MaaPetit_CloseGame", "MaaPetit_Daily_OCR",
                "MaaPetit_Daily_Action", "MaaPetit_UITemplate", *ENTRIES.values()}
    if not nodes.issuperset(required):
        raise RuntimeError(f"缺少必需节点 {sorted(required - nodes)}")
    for path in (ROOT / "resource/pipeline").glob("*.json"):
        for name, definition in read_json(path).items():
            for field in ("all_of", "any_of", "next", "on_error", "interrupt"):
                for ref in definition.get(field, []):
                    if isinstance(ref, str) and ref not in nodes:
                        raise RuntimeError(f"{name}.{field} 引用了不存在的节点 {ref}")
            if name not in nodes or definition.get("custom_action", "") not in actions | {""}:
                raise RuntimeError(f"节点或动作未注册 {name}")
            if definition.get("custom_recognition", "") not in recognitions | {""}:
                raise RuntimeError(f"识别器未注册 {name}")
    for task in ENTRIES:
        data = overrides(cfg, task)
        if not nodes.issuperset(data) or not resource.override_pipeline(data):
            raise RuntimeError(f"覆盖节点失败 {task}")
        for node, expected in data.items():
            actual = node_action_params(resource, node)
            if any(actual.get(k) != v for k, v in expected["custom_action_param"].items()):
                raise RuntimeError(f"参数回读失败 {node} {actual}")
    models = ("coastal/coastal_seg", "coastal/reticle_cls", "fish/fish_det",
              "beach/beach_det", "beach/beach_state_cls", "ocr/det", "ocr/rec")
    root = ROOT / "resource/model"
    for name in models:
        session = create_ort_session((root / f"{name}.onnx").read_bytes(), intra_op_threads=1)
        if not session:
            raise RuntimeError(f"ONNX 加载失败 {name}")
        session.close()
    if not (root / "ocr/keys.txt").read_text(encoding="utf-8-sig").strip():
        raise ValueError("OCR 字典为空")
    for name in ("beach_det", "beach_state_cls"):
        metadata = read_json(root / f"beach/{name}.meta.json")
        if not metadata.get("names") or not metadata.get("input_size"):
            raise ValueError(f"赶海元数据无效 {name}")
    for path in [root / "beach/island_coast_map.json", ROOT / "resource/data/material_prices.json"]:
        if not read_json(path):
            raise ValueError(path.name)
    with np.load(ROOT / "resource/data/coastal_pier_atlas.npz", allow_pickle=False) as atlas:
        if not atlas.files:
            raise ValueError("码头图集为空")
    images = ROOT / "resource/image"
    catalog = read_json(ROOT / "resource/templates.json")
    for path in [root / "beach/island_coast_template.png", *(images / f for f in catalog["templates"])]:
        if not path.is_file():
            raise FileNotFoundError(path)
        if cv2.imdecode(np.fromfile(path, np.uint8), -1) is None:
            raise ValueError(path.name)
    IslandCoastMap()
    dialog, overlay, fish = DialogueDetector(), EntryOverlay(), FishingVision()
    if not all((dialog.ready, overlay.skip_ready, overlay.reward_ready, fish.bite_ready,
                fish.tool_tab_ready, fish.rod_action_ready, FoodVision().ready,
                CollectionAssistVision().ready, BeachVision(top_down=True).prompt.ready)):
        raise RuntimeError("缺少识别模板")
    sys.path.insert(1, str(ROOT / "desktop_clone"))
    from auto_enter_game import EntryVisionContext
    EntryVisionContext(enable_ocr=False).close()
    profiles = [load_coastal_settings()[0], load_river_settings()[0], BeachEnvManager().profiles]
    for path, key, parsed in zip(("config/coastal_env_profiles.json", "config/river_env_profiles.json",
                                  "resource/model/beach/beach_env_profiles.json"),
                                 ("environments", "profiles", "profiles"), profiles):
        raw = read_json(ROOT / path)
        if (raw.get("schema_version", raw.get("version")) not in (1, 2)
                or not raw[key] or not set(raw[key]) <= set(parsed)):
            raise ValueError(f"环境配置无效 {path}")
    from tidekit.offline_probe import verify_tasker
    verify_tasker(resource, cfg)
    return dict(framework=Library.version(), nodes=len(nodes), actions=sorted(actions),
                tasker_probe=True, templates=len(catalog["templates"]),
                recognitions=sorted(recognitions), models=len(models),
                environments=[len(p) for p in profiles])


def connect(status, stopped, profile):
    from maa.controller import Win32Controller
    from maa.define import MaaWin32InputMethodEnum as Input, MaaWin32ScreencapMethodEnum as Cap
    from maa.toolkit import Toolkit
    from tidekit.core.game_view import DisplayProfile, require_game_frame
    matches = [w for w in Toolkit.find_desktop_windows()
               if WINDOW_CLASS.fullmatch(w.class_name) and WINDOW_TITLE.fullmatch(w.window_name)]
    if len(matches) != 1:
        raise RuntimeError(f"当前会话匹配到 {len(matches)} 个游戏窗口，需要一个")
    for method in CAPTURE:
        if stopped():
            return None
        last_error = None
        attempts = 3 if method == "FramePool" else 2
        for attempt in range(attempts):
            if stopped():
                return None
            try:
                controller = Win32Controller(matches[0].hwnd, getattr(Cap, method), Input.Seize, Input.Seize)
                if not controller.set_screenshot_target_short_side(720):
                    raise RuntimeError("无法设置截图短边")
                if not controller.post_connection().wait().succeeded:
                    raise RuntimeError("连接失败")
                frame = controller.post_screencap().wait().get()
                if frame is None or not frame.size or not frame.any():
                    raise RuntimeError("空白截图")
                require_game_frame(frame, DisplayProfile(profile))
                status.emit("connected", method)
                return controller
            except Exception as error:
                last_error = error
                if attempt + 1 < attempts:
                    Event().wait(0.5)
        status.emit("connecting", f"{method} {last_error}")
    raise RuntimeError("所有截图方法均失败")


def execute(cfg, task, status, stopped):
    from maa.tasker import Tasker
    import tidekit.core.message_log as message_log
    resource, handlers = load_engine()
    controller = connect(status, stopped, cfg["runtime"]["display_profile"])
    if controller is None:
        return
    tasker = Tasker()
    if not tasker.bind(resource, controller):
        raise RuntimeError("Tasker 绑定失败")
    data = overrides(cfg, task)
    entries = [ENTRIES[task]]
    if cfg["start_game"]:
        entries.insert(0, "MaaPetit_StartGame")
    if cfg["tasks"][task]["close_game"]:
        entries.append("MaaPetit_CloseGame")
    message_log.subscribe(lambda text: status.emit(message=text))
    try:
        for node in entries:
            if stopped():
                break
            status.emit("running", node)
            node_data = resource.get_node_data(node)
            action = node_data["action"]
            key = action["param"]["custom_action"] if isinstance(action, dict) else node_data["custom_action"]
            handler = handlers[key]
            handler.callback_result = None
            job = tasker.post_task(node, data)
            while not job.done and not stopped():
                Event().wait(0.1)
            if stopped():
                status.emit("stopping", "正在释放输入并保存统计")
                break
            if not job.wait().succeeded or handler.callback_result is not True:
                raise RuntimeError(f"{node} 执行失败")
    finally:
        # Each action owns its ledger. Its finally block finishes and flushes
        # before the callback event is set, even if native cancellation won.
        tasker.post_stop().wait()
        for handler in handlers.values():
            handler.callback_finished.wait()
        message_log.subscribe(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", choices=ENTRIES)
    mode.add_argument("--list-tasks", action="store_true")
    mode.add_argument("--self-check", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps(list(ENTRIES)))
        return 0
    status = Status(args.status_file, args.task)
    try:
        status.emit("starting")
        from tidekit.core.task_control import stop_requested
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop_requested.set())

        def stopped():
            if args.stop_file and args.stop_file.exists():
                stop_requested.set()
            return stop_requested.is_set()

        cfg = load_options(args.config)
        if args.self_check:
            resource, _ = load_engine()
            status.emit("ok", **self_check(resource, cfg))
        else:
            if not stopped():
                execute(cfg, args.task, status, stopped)
            status.emit("stopped" if stopped() else "completed")
        return 0
    except Exception as exc:
        traceback.print_exc()
        status.emit("failed", str(exc))
        return 1


if __name__ == "__main__":
    os.environ["MAAFW_BINARY_PATH"] = str(ROOT / "maafw")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
