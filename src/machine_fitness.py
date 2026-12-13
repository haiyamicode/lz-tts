"""What a rented machine has shown, on real jobs, that it cannot run.

The machine check (src/machine_check.py) measures a machine before its models download: its disk, its
RAM and the size of its GPU. It cannot tell how fast the machine renders H3, and a machine that passes
can still be useless for it: on 2026-12-13 a SaladCloud RTX 3090 that read its disk at 2.7 GB/s with
62.8 GB of RAM sampled an imagegen at 590-724 s a step (the home 3090: under a second). It stalled on
one avatar's still three times, and every retry went straight back to it while the home box sat idle.

So on a rented replica (``LZAI_MACHINE_CHECK=1``) an H3 job that stalls or runs out its whole budget
marks the machine unfit for H3. The worker stops pulling the H3 task types at once, so the retry goes
to another worker, and the machine check endpoint it serves answers ``fail`` with the job's words, so
maydeploy (``startup.machineCheck.recheckSeconds``) bans the machine and moves the replica. Until then
the machine keeps running what it has not failed at (speech, music). Our own boxes have no other
machine to move to: there a stalled job is retried, as before, and nothing is marked.

A rented H3 job is also held to a pace (``media.h3_pace``, src/api/media.py ``H3Pace``): one sampling far
slower than a healthy machine is cut off within a step's limit instead of the 10 min stall. And before
a rented worker pulls any H3 work it renders one still (``H3_TEST_STILL``, ``media.h3_fitness_test``)
the way a job would, under that pace: a machine too slow for H3 fails the still, not a customer's job.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any

from .machine_check import result_path

#: The task types the H3 model renders (src/api/server.py ``_render_h3``): one slow machine fails all of them.
H3_TASK_TYPES = frozenset({"imagegen", "videogen", "videogen-chain-decode", "lipsync"})

#: The still a rented worker renders before it takes H3 work: a job's own preset (the standard one, 50
#: steps, the slow avatar stills' of 2026-12-13), with nothing to fetch.
H3_TEST_STILL: dict[str, Any] = {
    "prompt": "A white ceramic mug on a wooden table by a window, soft morning light, photograph",
    "preset": "standard",
    "seed": 1,
}

_LOGGER = logging.getLogger(__name__)
_lock = threading.Lock()
_unfit: dict[str, str] = {}
#: The test still: "running", then "done" (passed, or failed on something not the machine's speed).
_h3_test: str | None = None
_h3_test_task: asyncio.Task | None = None


def replaceable() -> bool:
    """A rented replica: maydeploy can move it to another machine (its machine check is on)."""
    return os.environ.get("LZAI_MACHINE_CHECK", "0") == "1"


def mark_unfit(task_types: Iterable[str], reason: str) -> bool:
    """Records that this machine cannot run ``task_types``, for ``reason``. True when that is news; on a
    machine that cannot be replaced nothing is recorded (False)."""
    if not replaceable():
        return False
    with _lock:
        new = [task_type for task_type in task_types if task_type not in _unfit]
        for task_type in new:
            _unfit[task_type] = reason
    return bool(new)


def unfit_task_types() -> Mapping[str, str]:
    """The task types this machine has shown it cannot run, each with why."""
    with _lock:
        return dict(_unfit)


def verdict() -> dict[str, Any] | None:
    """The machine check answer the worker serves once it holds the port: ``fail`` once a job showed the
    machine unfit, else the startup check's own verdict; None where no check ran (our own boxes)."""
    with _lock:
        reasons = sorted(set(_unfit.values()))
    if reasons:
        return {"status": "fail", "reason": "; ".join(reasons)}
    if not replaceable():
        return None
    try:
        answer = json.loads(result_path().read_text())
    except (OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) and answer.get("status") in ("pass", "fail") else None


def h3_test_pending(enabled: bool) -> bool:
    """H3 work waits for the test still: a rented machine, the test on, and the still not yet done."""
    return enabled and replaceable() and _h3_test != "done"


def start_h3_test(render: Callable[[str, dict[str, Any]], Awaitable[Any]]) -> None:
    """Renders the test still once, on the running loop, with ``render(operation, request)`` (the
    worker's inference session, so it goes the way a job does: the engine load, the pace)."""
    global _h3_test, _h3_test_task  # pylint: disable=global-statement
    if _h3_test is not None:
        return
    _h3_test = "running"
    _h3_test_task = asyncio.get_running_loop().create_task(_run_h3_test(render))


async def _run_h3_test(render: Callable[[str, dict[str, Any]], Awaitable[Any]]) -> None:
    global _h3_test  # pylint: disable=global-statement
    started = time.monotonic()
    _LOGGER.info("Rendering a test still before taking H3 work")
    try:
        result = await render("imagegen", dict(H3_TEST_STILL))
    except Exception as error:  # pylint: disable=broad-exception-caught
        if "imagegen" in unfit_task_types():
            # Too slow, stalled or out of time: the render marked the machine itself, so it pulls no
            # H3 work and its machine check fails.
            _LOGGER.warning("The test still failed in %.0f s: %s", time.monotonic() - started, error)
        else:
            # Not the machine's speed (a bug of ours, a model that failed to load): a test that banned
            # every machine for it would take H3 down, so the machine takes H3 work as it would have.
            _LOGGER.exception("The test still failed, not for the machine's speed; taking H3 work anyway")
    else:
        _LOGGER.info("The test still rendered in %.0f s; taking H3 work", time.monotonic() - started)
        release = getattr(result, "release", None)
        if callable(release):
            release()
    finally:
        _h3_test = "done"


def _reset() -> None:
    """Forgets every mark and the test still (tests)."""
    global _h3_test, _h3_test_task  # pylint: disable=global-statement
    with _lock:
        _unfit.clear()
    _h3_test = None
    _h3_test_task = None
