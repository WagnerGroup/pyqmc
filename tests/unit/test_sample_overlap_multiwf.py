"""sample_overlap takes one multi-wf object; a list is wrapped in ConcatenateWF.
It takes a dictionary of accumulators, or a single one."""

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


def test_accumulator_dict(lih_states):
    """A dictionary of accumulators prefixes each one's keys; a single accumulator
    keeps its keys unprefixed. Sampling does not depend on the accumulators."""
    mol, wfs = lih_states
    ref = run(copy.deepcopy(wfs), mol)
    energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
    weighted, unweighted, configs = sample_overlap(
        copy.deepcopy(wfs),
        pyq.initial_guess(mol, 40, rng=1),
        {"a": energy, "b": energy},
        nblocks=2,
        nsteps_per_block=3,
        rng=2,
    )
    assert set(weighted) == {p + k for p in "ab" for k in ref[0]}
    for k in ref[0]:
        np.testing.assert_array_equal(weighted["a" + k], ref[0][k])
        np.testing.assert_array_equal(weighted["b" + k], ref[0][k])
    for k in ref[1]:
        np.testing.assert_array_equal(unweighted[k], ref[1][k])
    np.testing.assert_array_equal(configs.configs, ref[2].configs)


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


def test_guide_drift():
    from pyqmc.method.sample_many import guide_drift

    rng = np.random.default_rng(0)
    grads = rng.normal(size=(3, 3, 5))  # (nwf, 3, nconf)
    # equal weights: the mean of the states' gradients
    np.testing.assert_allclose(guide_drift(grads, np.ones((3, 5))), grads.mean(axis=0).T)
    # weights |Psi_i|^2 / sum_j |Psi_j|^2, invariant to a factor per configuration
    psi2 = rng.random((3, 5))
    expected = np.einsum("wdc,wc->cd", grads, psi2) / psi2.sum(axis=0)[:, np.newaxis]
    np.testing.assert_allclose(guide_drift(grads, psi2), expected)
    np.testing.assert_allclose(guide_drift(grads, psi2 * rng.random(5)), expected)
    # one state dominates: its gradient
    psi2 = np.array([[1.0] * 5, [1e-30] * 5, [0.0] * 5])
    np.testing.assert_allclose(guide_drift(grads, psi2), grads[0].T)
    # every state zero: no drift rather than nan
    psi2[:, 2] = 0.0
    assert np.all(guide_drift(grads, psi2)[2] == 0)


def test_small_first_state_still_moves(lih_states):
    """A first state far smaller than the others must not stop the walk; the acceptance
    weights were once relative to state 0 and overflowed."""
    mol, wfs = lih_states
    wfs = copy.deepcopy(wfs)
    wfs[0].wf_factors[0].set_log_norm(400.0)  # Psi_0 scaled by e^-400
    with np.errstate(all="ignore"):
        _, unweighted, _ = sample_overlap(wfs, pyq.initial_guess(mol, 40, rng=1), None, nblocks=2, nsteps_per_block=3, rng=2)
    assert np.all(unweighted["acceptance"] > 0.3)
    assert np.all(np.isfinite(unweighted["overlap"]))
