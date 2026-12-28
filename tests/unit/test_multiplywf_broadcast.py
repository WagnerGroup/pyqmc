"""MultiplyWF with multi-wf factors: a single factor multiplies every state."""

import copy

import numpy as np
import pytest

import pyqmc.api as pyq
import pyqmc.wf.testwf as testwf
from pyqmc.method.sample_many import sample_overlap
from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF
from pyqmc.wf.addwf import AddWF
from pyqmc.wf.concatenatewf import ConcatenateWF, SelectWF, is_multiwf
from pyqmc.wf.multiplywf import MultiplyWF
from pyqmc.wf.norm import is_norm_key
from pyqmc.wf.slater import Slater


def randomize(wf, seed):
    rng = np.random.default_rng(seed)
    for k in list(wf.parameters.keys()):
        if "mo_coeff" not in k and "det_coeff" not in k and not is_norm_key(k):
            wf.parameters[k] = 0.1 * rng.random(wf.parameters[k].shape)
    return wf


@pytest.fixture(scope="module")
def lih(LiH_sto3g_rhf):
    """Three single-determinant Slaters and one Jastrow for LiH."""
    mol, mf = LiH_sto3g_rhf
    dets = [(1.0, [[0, 1], [0, 1]]), (1.0, [[0, 2], [0, 1]]), (1.0, [[0, 1], [0, 3]])]
    slaters = [Slater(mol, mf, determinants=[d]) for d in dets]
    jastrow = randomize(pyq.generate_jastrow(mol)[0], 1)
    return mol, slaters, jastrow


@pytest.fixture(scope="module")
def pbc(H_pbc_sto3g_krks):
    """Slaters at two twists (the second complex) and one Jastrow."""
    mol, mf = H_pbc_sto3g_krks
    supercell = pyq.get_supercell(mol, np.diag([2, 1, 1]))
    slaters = [Slater(supercell, mf, twist=t, eval_gto_precision=1e-6) for t in [0, 1]]
    jastrow = randomize(pyq.generate_jastrow(supercell)[0], 2)
    return supercell, slaters, jastrow


def shared(slaters, jastrow, jastrow_first=False):
    """One Jastrow multiplying a ConcatenateWF of Slaters."""
    factors = [ConcatenateWF(copy.deepcopy(slaters)), copy.deepcopy(jastrow)]
    return MultiplyWF(*(factors[::-1] if jastrow_first else factors))


def separate(slaters, jastrow):
    """The reference: one Slater-Jastrow per state, each with its own copy of the Jastrow."""
    return ConcatenateWF([MultiplyWF(copy.deepcopy(s), copy.deepcopy(jastrow)) for s in slaters])


def assert_same(a, b):
    """Two multi-wf results agree; tuples are compared element by element."""
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def check_same_states(mol, a, b, nconf=12, seed=4):
    """a and b give the same results for every method through a sweep of moves."""
    rng = np.random.default_rng(seed)
    configs = pyq.initial_guess(mol, nconf, rng=seed)
    assert_same(a.recompute(configs), b.recompute(configs))
    nelec = configs.configs.shape[1]
    points = rng.normal(size=(4, 3))
    for e in range(nelec):
        current = configs.electron(e)
        epos = configs.make_irreducible(e, configs.configs[:, e, :] + 0.3 * rng.normal(size=(nconf, 3)))
        mask = rng.random(nconf) < 0.5
        aip = configs.make_irreducible(e, configs.configs[:, e, np.newaxis, :] + 0.5 * points[np.newaxis])
        assert_same(a.gradient(e, current), b.gradient(e, current))
        assert_same(a.gradient_laplacian(e, current), b.gradient_laplacian(e, current))
        for args in [(e, epos), (e, epos, mask), (e, aip)]:
            assert_same(a.testvalue(*args)[0], b.testvalue(*args)[0])
        assert_same(a.testvalue_many(np.arange(nelec), epos), b.testvalue_many(np.arange(nelec), epos))
        ga, va, sa = a.gradient_value(e, epos)
        gb, vb, sb = b.gradient_value(e, epos)
        assert_same((ga, va), (gb, vb))
        accept = rng.random(nconf) < 0.5
        configs.move(e, epos, accept)
        a.updateinternals(e, epos, configs, mask=accept, saved_values=sa)
        b.updateinternals(e, epos, configs, mask=accept, saved_values=sb)
        assert_same(a.value(), b.value())


@pytest.mark.parametrize("case", ["lih", "pbc"])
@pytest.mark.parametrize("jastrow_first", [False, True])
def test_shared_jastrow_matches_separate(case, jastrow_first, request):
    mol, slaters, jastrow = request.getfixturevalue(case)
    a = shared(slaters, jastrow, jastrow_first)
    assert is_multiwf(a) and a.nwf == len(slaters)
    assert a.dtype == separate(slaters, jastrow).dtype
    check_same_states(mol, a, separate(slaters, jastrow))


def test_per_state_jastrows(lih):
    """Two multi-wf factors multiply state by state."""
    mol, slaters, jastrow = lih
    jastrows = [randomize(copy.deepcopy(jastrow), 10 + i) for i in range(len(slaters))]
    a = MultiplyWF(ConcatenateWF(copy.deepcopy(slaters)), ConcatenateWF(copy.deepcopy(jastrows)))
    b = ConcatenateWF([MultiplyWF(copy.deepcopy(s), copy.deepcopy(j)) for s, j in zip(slaters, jastrows)])
    check_same_states(mol, a, b)


def test_select_derivatives(lih):
    mol, slaters, jastrow = lih
    a = shared(slaters, jastrow)
    for i in range(a.nwf):
        wf = SelectWF(a, i)
        configs = pyq.initial_guess(mol, 10, rng=i)
        _, configs = pyq.vmc(wf, configs, nblocks=1, nsteps_per_block=2, tstep=1, verbose=False, rng=i)
        for k, v in testwf.test_updateinternals(wf, configs).items():
            assert v < 1e-5, k
        testwf.test_testvalue_many(wf, configs)
        assert min(testwf.test_wf_gradient(wf, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        assert min(testwf.test_wf_laplacian(wf, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        for func in [testwf.test_wf_gradient_value, testwf.test_wf_gradient_laplacian]:
            for k, v in func(wf, configs).items():
                assert v < 1e-10, (func.__name__, k, v)


def test_sample_overlap_shared_jastrow(LiH_ccecp_rhf):
    """sample_overlap with one shared Jastrow gives the results of one Jastrow per state."""
    mol, mf = LiH_ccecp_rhf
    dets = [(1.0, [[0], [0]]), (1.0, [[1], [0]]), (1.0, [[0], [2]])]
    slaters = [Slater(mol, mf, determinants=[d]) for d in dets]
    jastrow = randomize(pyq.generate_jastrow(mol)[0], 3)
    out = []
    for wf in [shared(slaters, jastrow), [MultiplyWF(copy.deepcopy(s), copy.deepcopy(jastrow)) for s in slaters]]:
        energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
        out.append(sample_overlap(wf, pyq.initial_guess(mol, 30, rng=1), energy, nblocks=2, nsteps_per_block=3, rng=2))
    for x, y in zip(out[0][:2], out[1][:2]):
        for k in y:
            np.testing.assert_allclose(x[k], y[k], rtol=1e-10, atol=1e-12, err_msg=k)
    np.testing.assert_allclose(out[0][2].configs, out[1][2].configs, rtol=1e-10)


def test_norm(lih):
    _, slaters, jastrow = lih
    a = shared(slaters, jastrow, jastrow_first=True)
    assert a.norm_factor == 1  # the multi-wf factor, not the Jastrow
    a.set_log_norm(np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(a.log_norm(), [0.1, 0.2, 0.3], atol=1e-14)
    np.testing.assert_allclose(a.wf_factors[1].log_norm(), [0.1, 0.2, 0.3], atol=1e-14)
    # a single factor cannot set the norms of several states
    single = copy.deepcopy(slaters[0])
    with pytest.raises(ValueError):
        MultiplyWF(ConcatenateWF(copy.deepcopy(slaters)), single, norm_factor=1)


def test_rejects(lih):
    _, slaters, jastrow = lih
    with pytest.raises(ValueError):
        MultiplyWF(ConcatenateWF(copy.deepcopy(slaters[:2])), ConcatenateWF(copy.deepcopy(slaters)))
    with pytest.raises(ValueError):
        AddWF([1.0, 1.0], [ConcatenateWF(copy.deepcopy(slaters)), copy.deepcopy(slaters[0])])
    with pytest.raises(NotImplementedError):
        shared(slaters, jastrow).pgradient()
    assert not is_multiwf(MultiplyWF(copy.deepcopy(slaters[0]), copy.deepcopy(jastrow)))
