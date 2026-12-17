from __future__ import annotations

from maa.custom_action import CustomAction

from tidekit.core.client_config import parse_custom_param
from tidekit.core.runtime import Runtime
from tidekit.core.registration import agent_action


def _execute_key_action(context, argv) -> bool:
    runtime = Runtime(context)
    try:
        param = parse_custom_param(argv.custom_action_param)
        action_name = param.get("name") or param.get("action")
        raw_key = param.get("key") or param.get("value")
        seconds = param.get("seconds")
        target = action_name or raw_key
        if not target:
            raise KeyError("缺少按键参数 name/action/key。")
        if seconds is not None:
            return runtime.hold_key(target, float(seconds))
        return runtime.press_key(target, post_delay=float(param.get("post_delay", 0.0)))
    except (ValueError, TypeError, KeyError) as error:
        runtime.log(f"游戏按键未执行：{error}")
        return False


@agent_action("maapetit.game_key")
class GameKeyAction(CustomAction):
    def run(self, context, argv: CustomAction.RunArg) -> bool:
        return _execute_key_action(context, argv)


@agent_action("PressConfiguredKeyAction")
class PressConfiguredKeyAction(CustomAction):
    def run(self, context, argv: CustomAction.RunArg) -> bool:
        return _execute_key_action(context, argv)
