"""One way to use several processes. Workers are started fresh ("spawn"), not forked: the Modal client and onnxruntime start
threads, and a process forked while threads run can hang."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

WORKERS = max(1, (os.cpu_count() or 2) - 2)


def starmap(fn, args: list[tuple], chunksize: int = 1) -> list:
    """[fn(*a) for a in args], in order, on several processes."""
    if not args:
        return []
    with ProcessPoolExecutor(min(WORKERS, len(args)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(fn, *zip(*args), chunksize=chunksize))
