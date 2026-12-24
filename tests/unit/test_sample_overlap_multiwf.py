"""sample_overlap takes one multi-wf object; a list is wrapped in ConcatenateWF."""

import concurrent.futures
import copy

import numpy as np
import pytest

import pyqmc.api as pyq
from pyqmc.method.sample_many import compute_weights, sample_overlap
from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF
from pyqmc.wf.concatenatewf import ConcatenateWF, single_wfs
from pyqmc.wf.multiplywf import MultiplyWF
from pyqmc.wf.slater import Slater


class OpaqueMultiWF:
    """A multi-wf object that is not a ConcatenateWF: it exposes only the protocol,
    so accumulators must fall back to SelectWF views."""

    def __init__(self, wf):
        self._wf = wf
        self.nwf = wf.nwf
        self.parameters = wf.parameters
        self.dtype = wf.dtype

    def __getattr__(self, name):
        if name in ("recompute", "value", "updateinternals", "gradient", "gradient_value",
                    "gradient_laplacian", "testvalue", "testvalue_many"):
            return getattr(self._wf, name)
        raise AttributeError(name)


@pytest.fixture(scope="module")
def lih_states(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    jastrow = pyq.generate_jastrow(mol)[0]
    dets = [(1.0, [[0, 1], [0, 1]]), (1.0, [[0, 2], [0, 1]]), (1.0, [[0, 1], [0, 2]])]
    wfs = [MultiplyWF(Slater(mol, mf, determinants=[d]), copy.deepcopy(jastrow)) for d in dets]
    return mol, wfs


def run(wf, mol, client=None):
    configs = pyq.initial_guess(mol, 40, rng=1)
    energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
    kws = dict(nblocks=2, nsteps_per_block=3, rng=2)
    if client is not None:
        kws.update(client=client, npartitions=2)
    return sample_overlap(wf, configs, energy, **kws)


def assert_same(a, b):
    for x, y in zip(a[:2], b[:2]):
        assert set(x) == set(y)
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
    np.testing.assert_array_equal(a[2].configs, b[2].configs)


def test_list_concatenate_opaque_identical(lih_states):
    mol, wfs = lih_states
    ref = run(copy.deepcopy(wfs), mol)
    assert ref[0]["total"].shape == (2, 3, 3)
    assert_same(ref, run(ConcatenateWF(copy.deepcopy(wfs)), mol))
    assert_same(ref, run(OpaqueMultiWF(ConcatenateWF(copy.deepcopy(wfs))), mol))


def test_client(lih_states):
    mol, wfs = lih_states
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as client:
        a = run(copy.deepcopy(wfs), mol, client)
        b = run(ConcatenateWF(copy.deepcopy(wfs)), mol, client)
    assert_same(a, b)


def test_compute_weights_and_single_wfs(lih_states):
    mol, wfs = lih_states
    concat = ConcatenateWF(copy.deepcopy(wfs))
    configs = pyq.initial_guess(mol, 10, rng=3)
    concat.recompute(configs)
    for wf in wfs:
        wf.recompute(configs)
    np.testing.assert_array_equal(compute_weights(wfs), compute_weights(concat))
    assert single_wfs(concat) is concat.components
    assert single_wfs(wfs[0])[0] is wfs[0]
    views = single_wfs(OpaqueMultiWF(concat))
    assert [v.index for v in views] == [0, 1, 2]

