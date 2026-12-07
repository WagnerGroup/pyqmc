# MIT License
#
# Copyright (c) 2019-2024 The PyQMC Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
"""Thread limits for BLAS and OpenMP while pyqmc samples.

pyqmc's linear algebra is on small matrices batched over walkers, so library
thread pools add little, and when several workers share a node they
oversubscribe the cores. pyqmc therefore runs its sampling workers with
``num_threads`` BLAS and OpenMP threads and restores the previous limits when
they return. Nothing changes on import, and code outside the workers (PySCF,
the parameter solve in the optimizer) keeps its thread pools.

Set ``pyqmc.threads.num_threads`` to change the limit, or to None to leave the
thread pools alone. The value in the process that submits the work is sent to
the workers with each task.

The BLAS limit is shared by the whole process, so it is counted: the first
entry sets it and the last exit restores it, which keeps concurrent Python
threads from undoing each other's limits. The OpenMP limit belongs to each
thread and is set and restored on every entry.
"""
import contextlib
import threading

from threadpoolctl import ThreadpoolController

num_threads = 1

_lock = threading.Lock()
_depth = 0
_blas_limiter = None


def limit():
    """Context manager that limits BLAS and OpenMP to ``num_threads`` threads."""
    return _limit(num_threads)


@contextlib.contextmanager
def _limit(n):
    global _depth, _blas_limiter
    if n is None:
        yield
        return
    # rebuilt on each entry (under a millisecond) so that libraries loaded
    # since the last call, such as PySCF's OpenMP runtime, are included
    controller = ThreadpoolController()
    with _lock:
        if _depth == 0:
            _blas_limiter = controller.limit(limits=n, user_api="blas")
        _depth += 1
    try:
        with controller.limit(limits=n, user_api="openmp"):
            yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                _blas_limiter.restore_original_limits()
                _blas_limiter = None


def call(n, fn, /, *args, **kwargs):
    """Run ``fn(*args, **kwargs)`` with BLAS and OpenMP limited to ``n`` threads."""
    with _limit(n):
        return fn(*args, **kwargs)


def submit(client, fn, /, *args, **kwargs):
    """``client.submit(fn, *args, **kwargs)``, run with this process's ``num_threads``."""
    return client.submit(call, num_threads, fn, *args, **kwargs)
