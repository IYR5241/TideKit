from functools import wraps
from copy import copy
from contextlib import contextmanager
from threading import Event
import traceback
from tidekit.core.performance import action_profile
from tidekit.core.message_log import message_scope
from tidekit.navigation.models import GameWindowClosed, NavigationError
from tidekit.core.task_control import TaskStopped, task_session

_ACTION_TYPES = {}
_RECOGNITION_TYPES = {}


@contextmanager
def local_registration(resource):
    """Reuse guarded handlers in the startup coordinator's local Maa session."""
    handlers = {}
    yield handlers
    # Imports are cached across game restarts; bind fresh instances each time.
    for name, cls in _ACTION_TYPES.items():
        handler = cls()
        finished = Event()
        finished.set()
        run = handler.run

        handler.callback_result = None

        def local_run(context, argv, run=run, finished=finished, handler=handler):
            finished.clear()
            try:
                handler.callback_result = False
                result = run(context, argv)
                handler.callback_result = bool(result)
                return result
            finally:
                finished.set()

        # Native cancellation may finish a job before its Python callback.
        # The startup owner must retain the Tasker until both have ended.
        handler.run = local_run
        handler.callback_finished = finished
        if not resource.register_custom_action(name, handler):
            raise RuntimeError(f"无法注册启动动作：{name}")
        handlers[name] = handler
    for name, cls in _RECOGNITION_TYPES.items():
        if not resource.register_custom_recognition(name, cls()):
            raise RuntimeError(f"无法注册启动识别：{name}")


def agent_action(name, *, stop_on_failure=False):
    def register(cls):
        run = cls.run

        @wraps(run)
        def guarded(self, context, argv):
            task_id = getattr(getattr(argv, "task_detail", None), "task_id", 0)
            succeeded = False
            with action_profile(argv.node_name) as profile, message_scope(argv.node_name):
                try:
                    with task_session(context, task_id) as session:
                        saved = session.evidence.saved if session else 0
                        try:
                            result = run(self, context, argv)
                        except TaskStopped:
                            raise
                        except Exception as error:
                            if (isinstance(error, NavigationError) and not isinstance(error, GameWindowClosed)
                                    and session and session.stopped()):
                                # 停止后按键、截图等操作都会失败，由此抛出的错误按正常停止处理。
                                raise TaskStopped(str(error)) from error
                            if session:
                                session.evidence.save("action_exception", str(error), details={
                                    "node": argv.node_name, "action": name,
                                    "traceback": traceback.format_exc()[-3000:]},
                                    generation=session.generation)
                            raise
                        if (session and not result and not session.stopped()
                                and session.evidence.saved == saved):
                            session.evidence.save("action_failed", "动作返回失败", details={
                                "node": argv.node_name, "action": name,
                                "phase": "after_action_return"}, generation=session.generation)
                    succeeded = bool(result)
                    if profile is not None:
                        profile.succeeded = bool(result)
                    return result
                except TaskStopped:
                    return False
                except Exception as error:
                    # Never let an exception escape a ctypes boolean callback:
                    # its undefined return value can otherwise look successful.
                    if profile is not None:
                        profile.succeeded = False
                    traceback.print_exc()
                    from tidekit.core.message_log import write_message
                    write_message(str(error), f"{argv.node_name} 未完成 {error}")
                    return False
                finally:
                    if stop_on_failure and not succeeded:
                        try:
                            context.tasker.post_stop()
                        except Exception:
                            traceback.print_exc()

        cls.run = guarded
        _ACTION_TYPES[name] = cls
        return cls
    return register


def agent_recognition(name):
    def register(cls):
        analyze = cls.analyze

        @wraps(analyze)
        def guarded(self, context, argv):
            task_id = getattr(getattr(argv, "task_detail", None), "task_id", 0)
            try:
                with task_session(context, task_id) as session:
                    while True:
                        generation = session.generation if session else 0
                        if session:
                            session.wait()
                        if session and generation != session.generation:
                            captured = session.controller.post_screencap().wait()
                            if not captured.succeeded:
                                return None
                            argv = copy(argv)
                            argv.image = captured.get()
                        generation = session.generation if session else 0
                        if session and argv.image is not None and argv.image.size:
                            image = session.validate_frame(argv.image).normalize(argv.image)
                            session.evidence.remember_frame(image, generation)
                            if image is not argv.image:
                                argv = copy(argv)
                                argv.image = image
                        try:
                            result = analyze(self, context, argv)
                        except TaskStopped:
                            raise
                        except Exception as error:
                            if session:
                                session.evidence.save("recognition_exception", str(error), details={
                                    "node": argv.node_name, "recognition": name,
                                    "traceback": traceback.format_exc()[-3000:]},
                                    generation=session.generation)
                            raise
                        if session:
                            session.wait()
                        if not session or generation == session.generation:
                            return result
                        captured = session.controller.post_screencap().wait()
                        if not captured.succeeded:
                            return None
                        argv = copy(argv)
                        argv.image = captured.get()
            except TaskStopped:
                return None
            except Exception:
                # Recognition callbacks must also return a defined result if
                # the window/Agent channel closes during a foreground wait.
                traceback.print_exc()
                return None

        cls.analyze = guarded
        _RECOGNITION_TYPES[name] = cls
        return cls
    return register
