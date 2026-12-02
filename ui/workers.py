"""
ui/workers.py

Keeping the window responsive.

    on_ui(fn, *args)          run fn on the GUI thread (safe from any thread)
    run_task(fn, ..., on_done=, on_error=, on_progress=, owner=)
                              run fn on a background thread; the callbacks
                              run on the GUI thread, and are skipped if
                              `owner` (a widget) was deleted meanwhile.

fn may accept keyword arguments `progress` (callable(done, total, text=""))
and `cancel` (threading.Event) - they're passed only if fn's signature has
them. Heavy work (image decoding, pressure maps, Excel, PDF...) goes through
here, so the GUI thread only ever draws.
"""

import inspect
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Qt, Signal, Slot

try:
    from shiboken6 import isValid as _is_valid
except Exception:  # pragma: no cover
    def _is_valid(obj):
        return obj is not None


class _Dispatcher(QObject):
    _call = Signal(object)

    def __init__(self):
        super().__init__()
        self._call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, fn):
        try:
            fn()
        except Exception:
            traceback.print_exc()

    def post(self, fn):
        self._call.emit(fn)


_dispatcher = None
_pool = None
_pool_lock = threading.Lock()


def init():
    """Create the dispatcher on the GUI thread (call once after QApplication)."""
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = _Dispatcher()


def on_ui(fn, *args, **kwargs):
    if _dispatcher is None:
        raise RuntimeError("workers.init() was not called")
    if args or kwargs:
        _dispatcher.post(lambda: fn(*args, **kwargs))
    else:
        _dispatcher.post(fn)


def alive(widget):
    try:
        return widget is not None and _is_valid(widget)
    except Exception:
        return False


def _executor():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="plantar-task")
        return _pool


class TaskHandle:
    def __init__(self):
        self.cancel = threading.Event()
        self.done = False

    def cancel_task(self):
        self.cancel.set()


def _accepts(fn, name):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def run_task(fn, *args, on_done=None, on_error=None, on_progress=None, owner=None, **kwargs):
    handle = TaskHandle()

    def deliver(callback, *cb_args):
        if callback is None:
            return
        if owner is not None and not alive(owner):
            return
        if handle.cancel.is_set() and callback is not on_error:
            return
        try:
            callback(*cb_args)
        except Exception:
            traceback.print_exc()

    last = {"t": 0.0}

    def progress(done, total, text=""):
        if on_progress is None:
            return
        import time
        now = time.monotonic()
        # throttle progress updates to ~30/s so the GUI thread isn't flooded
        if done < total and now - last["t"] < 0.033:
            return
        last["t"] = now
        on_ui(deliver, on_progress, done, total, text)

    call_kwargs = dict(kwargs)
    if _accepts(fn, "progress"):
        call_kwargs["progress"] = progress
    if _accepts(fn, "cancel"):
        call_kwargs["cancel"] = handle.cancel

    def job():
        try:
            result = fn(*args, **call_kwargs)
        except Exception as exc:
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            traceback.print_exc()
            handle.done = True
            on_ui(deliver, on_error, detail)
            return
        handle.done = True
        on_ui(deliver, on_done, result)

    _executor().submit(job)
    return handle


def shutdown():
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
