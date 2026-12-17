"""Exercise the native callback boundary without enumerating or opening windows."""
from copy import deepcopy

import numpy as np
from maa.controller import CustomController
from maa.custom_action import CustomAction
from maa.tasker import Tasker

from tidekit.core.client_config import node_action_params, parse_custom_param
from tidekit.core.runtime import Runtime
from tidekit.core.game_keys import parse_key
from tidekit.core.network_recovery import NetworkReconnectGuard
from tidekit.options import ENTRIES, overrides
from tidekit.core.task_control import task_session


class MemoryController(CustomController):
    def connect(self):
        return True

    def request_uuid(self):
        return "local-probe"

    def screencap(self):
        return np.full((720, 1280, 3), 96, dtype=np.uint8)

    def _deny(self, *args):
        return False

    start_app = stop_app = click = swipe = _deny
    touch_down = touch_move = touch_up = _deny
    click_key = input_text = key_down = key_up = _deny


class Probe(CustomAction):
    def run(self, context, argv):
        self.error = None
        try:
            with task_session(context, argv.task_detail.task_id):
                runtime = Runtime(context)
                self.observed = parse_custom_param(argv.custom_action_param)
                self.focus = node_action_params(context, "MaaPetit_FocusLost")
                self.map_key = runtime.game_keys.get("map")
                self.retries = NetworkReconnectGuard.from_context(context).config.max_retries
                self.profile = runtime.display_profile.value
            return True
        except Exception as error:
            self.error = error
            return False


def verify_tasker(resource, config):
    controller = MemoryController()
    if not controller.post_connection().wait().succeeded:
        raise RuntimeError("离线控制器连接失败")
    probe = Probe()
    if not resource.register_custom_action("suite.probe", probe):
        raise RuntimeError("离线动作注册失败")
    tasker = Tasker()
    if not tasker.bind(resource, controller):
        raise RuntimeError("离线 Tasker 绑定失败")
    try:
        cfg = deepcopy(config)
        cfg["runtime"]["focus_lost"] = "return"
        cfg["game_keys"]["map"] = "F9"
        cfg["runtime"]["network_reconnect"].update(enabled=True, max_retries=2)
        cfg["runtime"]["display_profile"] = "Fullscreen16x10"
        for idx, (task, entry) in enumerate(ENTRIES.items()):
            cfg["tasks"][task]["max_catches"] = 17 + idx
            data = overrides(cfg, task)
            data[entry]["custom_action"] = "suite.probe"
            probe.observed = probe.focus = None
            # Exercise a copy with the same entry parameters, never a real action.
            node = "SuiteOfflineProbe"
            data[node] = dict(data.pop(entry), recognition="DirectHit", action="Custom")
            job = tasker.post_task(node, data)
            if (not job.wait().succeeded or probe.observed != data[node]["custom_action_param"]
                    or probe.focus != {"mode": "return"} or probe.map_key != parse_key("F9")
                    or probe.retries != 2 or probe.profile != "Fullscreen16x10"):
                raise RuntimeError(f"离线动作参数传递失败 {task}") from probe.error
    finally:
        tasker.post_stop().wait()
