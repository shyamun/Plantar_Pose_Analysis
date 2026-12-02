"""
core/parallel.py

Multiprocessing for the heavy per-frame work (Spot Marching + Postural).

    map_ordered(func, items, ...)   like  [func(x) for x in items]  but spread over a pool of
                                    worker PROCESSES; the results come back in the SAME ORDER.
    prewarm()                       start the workers in the background (e.g. while a recording
                                    is still running) so processing begins at full speed
    shutdown()                      close the pool (the main window calls this on exit)
    scope(cancel=, progress=)       v38: a cancel Event / progress callback for every map_ordered /
                                    imap_ordered run on THIS thread (Data Processing: Cancel stops a job
                                    between two frames; the progress bar follows every per-frame stage)

Why processes and not threads: the per-frame pipeline mixes NumPy / OpenCV (which release the
GIL) with a lot of plain Python (contours, masks, dictionaries, PNG naming ...). Threads only
scale for the first part; processes scale for all of it.

No compromise in data quality
-----------------------------
* Exactly the same functions run on exactly the same inputs - only WHERE they run changes.
  The results are collected in input order, so every CSV / JSON / image comes out identical to
  the serial run (tests/test_parallel.py compares them).
* The worker gets the same live settings the GUI process has (colours, ADC threshold, white
  background, gaussian sigma ...) with every task, so a setting changed a second ago is honoured.
* If a pool cannot be started (locked-down PC, frozen build without freeze_support, broken
  worker) the remaining work silently continues on threads - slower, never wrong.

Workers are started with the "spawn" method on every platform (a fork of a running Qt
application is unsafe), so the launcher must keep its entry point behind
`if __name__ == "__main__":` and call multiprocessing.freeze_support() (PlantarAnalysis.pyw and
main.py do).
"""

import multiprocessing
import os
import threading
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

_POOL = None
_POOL_LOCK = threading.Lock()
_DISABLED = {"reason": None}
_SCOPE = threading.local()


class Cancelled(Exception):
    """Raised inside a scope() when its cancel Event is set (the work stops between two items)."""


@contextmanager
def scope(cancel=None, progress=None):
    """Cancel Event and progress(done, total) callback for every (i)map_ordered call made on this thread.

    The scopes nest (the inner one wins) and only affect the calling thread, so other work in the app
    is untouched. A cancelled run stops between two results and raises Cancelled; work already handed to
    the pool but not started is dropped.
    """
    previous = getattr(_SCOPE, "value", None)
    _SCOPE.value = (cancel, progress)
    try:
        yield
    finally:
        _SCOPE.value = previous


def _current_scope():
    return getattr(_SCOPE, "value", None) or (None, None)


def check_cancel():
    """Raise Cancelled if this thread's scope() was cancelled (call it between steps of a long job)."""
    cancel, _ = _current_scope()
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _report(done, total):
    _, progress = _current_scope()
    if progress is not None:
        try:
            progress(done, total)
        except Exception:
            pass


def worker_count():
    """Worker processes to use: all but one core (at least 2 when there are 2+ cores), capped at 8."""
    n = os.cpu_count() or 1
    if n <= 1:
        return 1
    return int(min(8, max(2, n - 1)))


def parallel_available():
    return _DISABLED["reason"] is None and worker_count() > 1


# ------------------------------------------------------------
# state shipped to the workers with every task
# ------------------------------------------------------------

def _export_state():
    state = {"settings": None, "render": None, "cache_dir": None}
    try:
        import app_settings
        state["settings"] = dict(app_settings._current)
    except Exception:
        pass
    try:
        from core import render as RND
        state["render"] = RND.export_state()
    except Exception:
        pass
    try:
        from core import pressure as P
        state["cache_dir"] = P._default_cache_dir()
    except Exception:
        pass
    return state


def _apply_state(state):
    if not state:
        return
    if state.get("settings"):
        try:
            import app_settings
            app_settings._current.update(state["settings"])
        except Exception:
            pass
    if state.get("render"):
        try:
            from core import render as RND
            RND.import_state(state["render"])
        except Exception:
            pass
    if state.get("cache_dir"):
        try:
            from core import pressure as P
            P.set_cache_dir(state["cache_dir"])
        except Exception:
            pass


class _Task:
    """Picklable wrapper: apply the GUI process's settings, then call the real function."""

    def __init__(self, func, state):
        self.func = func
        self.state = state

    def __call__(self, item):
        _apply_state(self.state)
        return self.func(item)


class _ThreadTask:
    """func run on a helper THREAD with the calling thread's render overrides (core.render.overrides).

    Worker processes get them through _export_state(); helper threads of this process would otherwise draw
    with the app-wide "Remove background" / gaussian sigma instead of the ones of the job that started them.
    """

    def __init__(self, func):
        self.func = func
        self.local = (None, None)
        try:
            from core import render as RND
            self.local = RND.local_overrides()
        except Exception:
            pass

    def __call__(self, item):
        if self.local == (None, None):
            return self.func(item)
        from core import render as RND
        with RND.use_local_overrides(self.local):
            return self.func(item)


def _init_worker(state):
    """Runs once in every worker process."""
    try:
        import cv2
        cv2.setNumThreads(1)          # one core per worker; the pool provides the parallelism
    except Exception:
        pass
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
    except Exception:
        pass
    _apply_state(state)
    try:
        from core import pressure as P
        P.warm_up()                   # colour lookup tables (disk cache, built once)
    except Exception:
        pass


def _noop(_):
    return os.getpid()


# ------------------------------------------------------------
# pool
# ------------------------------------------------------------

def _get_pool():
    global _POOL
    if _DISABLED["reason"] is not None or worker_count() <= 1:
        return None
    with _POOL_LOCK:
        if _POOL is None:
            try:
                ctx = multiprocessing.get_context("spawn")
                _POOL = ProcessPoolExecutor(max_workers=worker_count(), mp_context=ctx,
                                            initializer=_init_worker, initargs=(_export_state(),))
            except Exception as exc:                    # pragma: no cover - platform specific
                _DISABLED["reason"] = f"could not start worker processes: {exc}"
                _POOL = None
        return _POOL


def _drop_pool(reason=None):
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if reason:
        _DISABLED["reason"] = reason
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def prewarm():
    """Start the worker processes now (non-blocking) so the first real job does not pay the start-up."""
    def go():
        pool = _get_pool()
        if pool is None:
            return
        try:
            list(pool.map(_noop, range(worker_count())))
        except Exception:
            pass
    threading.Thread(target=go, daemon=True, name="pool-prewarm").start()


def shutdown():
    _drop_pool()


def _serial_or_threads(func, items, threads=True):
    if not threads or len(items) < 2:
        return [func(x) for x in items]
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2))) as ex:
        return list(ex.map(_ThreadTask(func), items))


def imap_ordered(func, items, *, chunksize=None, min_parallel=12, mode="auto"):
    """Generator version of map_ordered: yields func(item) one by one, IN ORDER, as they become ready.

    Use it when every result is big (e.g. a rendered video frame) and must not be kept in memory.
    """
    items = list(items)
    total = len(items)
    if total == 0:
        return
    check_cancel()
    pool = None if (mode != "auto" or total < min_parallel) else _get_pool()
    if pool is None:
        if mode == "serial" or total < 2:
            for n, item in enumerate(items, 1):
                res = func(item)
                check_cancel()
                _report(n, total)
                yield res
            return
        with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2))) as ex:
            results = ex.map(_ThreadTask(func), items)
            try:
                for n, res in enumerate(results, 1):
                    check_cancel()
                    _report(n, total)
                    yield res
            finally:
                results.close()            # a cancelled run drops the items not started yet
        return

    cs = chunksize or max(1, min(16, total // (worker_count() * 4) or 1))
    task = _Task(func, _export_state())
    done = 0
    results = None
    try:
        results = pool.map(task, items, chunksize=cs)
        for res in results:
            done += 1
            check_cancel()
            _report(done, total)
            yield res
    except (BrokenProcessPool, OSError, RuntimeError, EOFError) as exc:
        _drop_pool(f"worker pool failed: {exc!r}")
        for item in items[done:]:
            res = func(item)
            done += 1
            check_cancel()
            _report(done, total)
            yield res
    finally:
        if results is not None:
            try:
                results.close()            # cancels the chunks still waiting in the pool
            except Exception:
                pass


def map_ordered(func, items, *, chunksize=None, progress=None, min_parallel=12, mode="auto"):
    """[func(x) for x in items], computed on worker processes, results in input order.

    func        module-level (picklable) function of ONE argument
    progress    optional callable(done, total), called from the calling thread
    min_parallel  fewer items than this are simply run here (starting a pool costs more than it saves)
    mode        "auto" | "serial" | "threads"  (tests use "serial" as the reference)
    """
    items = list(items)
    total = len(items)
    results = []
    for res in imap_ordered(func, items, chunksize=chunksize, min_parallel=min_parallel, mode=mode):
        results.append(res)
        if progress is not None:
            try:
                progress(len(results), total)
            except Exception:
                pass
    return results
