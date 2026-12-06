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
"""Thread limits in pyqmc/threads.py. Most tests replace threadpoolctl with a fake
that has one process-wide BLAS setting and one OpenMP setting per thread, since
which real libraries are loaded (if any can be controlled) depends on the build."""
import concurrent.futures
import operator
import threading

import pytest
import threadpoolctl

import pyqmc.threads as threads

DEFAULT = 8


class FakeLibraries:
    def __init__(self):
        self.blas = DEFAULT
        self._omp = threading.local()

    @property
    def omp(self):
        return getattr(self._omp, "n", DEFAULT)

    @omp.setter
    def omp(self, n):
        self._omp.n = n


class FakeLimiter:
    def __init__(self, libs, api, n):
        self.libs, self.api = libs, api
        self.original = getattr(libs, api)
        setattr(libs, api, n)

    def restore_original_limits(self):
        setattr(self.libs, self.api, self.original)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore_original_limits()


@pytest.fixture
def libs(monkeypatch):
    libs = FakeLibraries()
    names = {"blas": "blas", "openmp": "omp"}

    class FakeController:
        def limit(self, *, limits, user_api):
            return FakeLimiter(libs, names[user_api], limits)

    monkeypatch.setattr(threads, "ThreadpoolController", FakeController)
    monkeypatch.setattr(threads, "num_threads", 1)
    return libs


def test_limit_and_restore(libs):
    with threads.limit():
        assert (libs.blas, libs.omp) == (1, 1)
    assert (libs.blas, libs.omp) == (DEFAULT, DEFAULT)


def test_num_threads_setting(libs, monkeypatch):
    monkeypatch.setattr(threads, "num_threads", 3)
    with threads.limit():
        assert (libs.blas, libs.omp) == (3, 3)
    monkeypatch.setattr(threads, "num_threads", None)
    with threads.limit():
        assert (libs.blas, libs.omp) == (DEFAULT, DEFAULT)


def test_overlapping_threads(libs):
    """A enters, B enters, A exits, B exits: BLAS stays limited until B exits and
    is then restored, and each thread has its own OpenMP limit."""
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def a():
        with threads.limit():
            a_in.set()
            b_in.wait()
        a_out.set()

    def b():
        a_in.wait()
        with threads.limit():
            b_in.set()
            a_out.wait()
            seen["blas"], seen["omp"] = libs.blas, libs.omp

    ta, tb = threading.Thread(target=a), threading.Thread(target=b)
    ta.start(), tb.start()
    ta.join(), tb.join()
    assert seen == {"blas": 1, "omp": 1}
    assert libs.blas == DEFAULT
    assert threads._depth == 0


def test_restored_after_exception(libs):
    with pytest.raises(ValueError):
        with threads.limit():
            raise ValueError
    assert (libs.blas, libs.omp, threads._depth) == (DEFAULT, DEFAULT, 0)


def test_submit_sends_num_threads(monkeypatch):
    class RecordingClient:
        def submit(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    monkeypatch.setattr(threads, "num_threads", 4)
    client = RecordingClient()
    threads.submit(client, operator.add, 2, 3)
    assert client.args == (threads.call, 4, operator.add, 2, 3)


def test_process_pool():
    """call and its arguments pickle, and the result comes back."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as client:
        assert threads.submit(client, operator.add, 2, 3).result() == 5


def test_real_libraries():
    """With whatever BLAS/OpenMP libraries this build loads (none on Accelerate)."""
    import numpy  # noqa: F401  loads the BLAS library

    before = {i["filepath"]: i["num_threads"] for i in threadpoolctl.threadpool_info()}
    if not before:
        pytest.skip("no library that threadpoolctl can control")
    with threads._limit(1):
        assert all(i["num_threads"] == 1 for i in threadpoolctl.threadpool_info())
    after = {i["filepath"]: i["num_threads"] for i in threadpoolctl.threadpool_info()}
    assert after == before
