"""Slater(states=...): several states sharing orbitals and spin determinants."""

import copy

import numpy as np
import pytest
import pyscf.pbc.scf

import pyqmc.api as pyq
import pyqmc.wf.testwf as testwf
from pyqmc.method.sample_many import sample_overlap
from pyqmc.pyscftools import single_determinant_from_mf
from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF
from pyqmc.wf.concatenatewf import ConcatenateWF, SelectWF, is_multiwf
from pyqmc.wf.determinant_tools import one_state_per_determinant
from pyqmc.wf.multiplywf import MultiplyWF
from pyqmc.wf.slater import Slater

HF = [[0, 1], [0, 1]]
UP12 = [[0, 2], [0, 1]]
DN13 = [[0, 1], [0, 3]]
DOUBLE = [[0, 2], [0, 2]]

#: LiH/STO-3G states; HF and UP12 appear in several states
STATES = [
    [(1.0, HF)],
    [(0.9, HF), (0.3, UP12)],
    [(1.0, DN13)],
    [(0.5, UP12), (-0.4, DOUBLE), (0.2, DN13)],
]


def separate(mol, mf, states, **kws):
    return ConcatenateWF([Slater(mol, mf, determinants=st, **kws) for st in states])


def assert_close(a, b):
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            assert_close(x, y)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def check_same_states(mol, a, b, nconf=15, seed=4):
    """a and b give the same results for every method through a sweep of moves."""
    rng = np.random.default_rng(seed)
    configs = pyq.initial_guess(mol, nconf, rng=seed)
    assert_close(a.recompute(configs), b.recompute(configs))
    nelec = configs.configs.shape[1]
    points = rng.normal(size=(4, 3))
    for e in range(nelec):
        current = configs.electron(e)
        epos = configs.make_irreducible(e, configs.configs[:, e, :] + 0.3 * rng.normal(size=(nconf, 3)))
        mask = rng.random(nconf) < 0.5
        aip = configs.make_irreducible(e, configs.configs[:, e, np.newaxis, :] + 0.5 * points[np.newaxis])
        assert_close(a.gradient(e, current), b.gradient(e, current))
        assert_close(a.gradient_laplacian(e, current), b.gradient_laplacian(e, current))
        for args in [(e, epos), (e, epos, mask), (e, aip)]:
            assert_close(a.testvalue(*args)[0], b.testvalue(*args)[0])
        assert_close(a.testvalue_many(np.arange(nelec), epos), b.testvalue_many(np.arange(nelec), epos))
        ga, va, sa = a.gradient_value(e, epos)
        gb, vb, sb = b.gradient_value(e, epos)
        assert_close((ga, va), (gb, vb))
        accept = rng.random(nconf) < 0.5
        configs.move(e, epos, accept)
        a.updateinternals(e, epos, configs, mask=accept, saved_values=sa)
        b.updateinternals(e, epos, configs, mask=accept, saved_values=sb)
        assert_close(a.value(), b.value())
    return configs


def test_states_match_separate_slaters(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    wf = Slater(mol, mf, states=STATES)
    assert is_multiwf(wf) and wf.nwf == len(STATES)
    assert not is_multiwf(Slater(mol, mf))
    assert wf.parameters["det_coeff"].shape == (sum(len(s) for s in STATES),)
    # 8 determinants, but only 2 distinct up and 3 distinct down spin determinants
    assert len(wf._det_occup[0]) == 2 and len(wf._det_occup[1]) == 3
    check_same_states(mol, wf, separate(mol, mf, STATES))


def test_shared_jastrow(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    jastrow, _ = pyq.generate_jastrow(mol)
    jastrow.parameters["bcoeff"][1:] += 0.05
    a = MultiplyWF(Slater(mol, mf, states=STATES), copy.deepcopy(jastrow))
    b = ConcatenateWF([MultiplyWF(Slater(mol, mf, determinants=st), copy.deepcopy(jastrow)) for st in STATES])
    check_same_states(mol, a, b)


def test_one_state(LiH_sto3g_rhf):
    """One state still has the wf axis."""
    mol, mf = LiH_sto3g_rhf
    wf = Slater(mol, mf, states=STATES[1:2])
    assert wf.nwf == 1
    configs = pyq.initial_guess(mol, 5, rng=1)
    phase, logval = wf.recompute(configs)
    assert logval.shape == (1, 5)
    assert wf.gradient(0, configs.electron(0)).shape == (1, 3, 5)


def test_select_derivatives(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    wf = Slater(mol, mf, states=STATES)
    for i in range(wf.nwf):
        view = SelectWF(wf, i)
        configs = pyq.initial_guess(mol, 10, rng=i)
        _, configs = pyq.vmc(view, configs, nblocks=1, nsteps_per_block=2, tstep=1, verbose=False, rng=i)
        for k, v in testwf.test_updateinternals(view, configs).items():
            assert v < 1e-5, k
        testwf.test_mask(view, 0, configs.electron(0), mask=np.arange(configs.configs.shape[0]) % 2 == 0)
        testwf.test_testvalue_many(view, configs)
        assert min(testwf.test_wf_gradient(view, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        assert min(testwf.test_wf_laplacian(view, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        for func in [testwf.test_wf_gradient_value, testwf.test_wf_gradient_laplacian]:
            for k, v in func(view, configs).items():
                assert v < 1e-10, (func.__name__, k, v)


def test_zero_state_leaves_others(LiH_sto3g_rhf):
    """A state that is zero everywhere gives non-finite results for that state only."""
    mol, mf = LiH_sto3g_rhf
    states = [[(1.0, HF)], [(1.0, UP12), (-1.0, UP12)], [(1.0, DN13)]]
    wf = Slater(mol, mf, states=states)
    ref = separate(mol, mf, [states[0], states[2]])
    configs = pyq.initial_guess(mol, 10, rng=2)
    with np.errstate(all="ignore"):
        phase, logval = wf.recompute(configs)
        grad = wf.gradient(0, configs.electron(0))
        lap = wf.gradient_laplacian(1, configs.electron(1))[1]
    keep = [0, 2]
    np.testing.assert_allclose(logval[keep], ref.recompute(configs)[1], rtol=1e-12)
    np.testing.assert_allclose(grad[keep], ref.gradient(0, configs.electron(0)), rtol=1e-10)
    np.testing.assert_allclose(lap[keep], ref.gradient_laplacian(1, configs.electron(1))[1], rtol=1e-10)
    assert np.all(phase[1] == 0)


def test_sample_overlap(LiH_ccecp_rhf):
    """sample_overlap on the multi-state Slater-Jastrow matches separate Slater-Jastrows."""
    mol, mf = LiH_ccecp_rhf
    dets = [(1.0, [[0], [0]]), (1.0, [[1], [0]]), (1.0, [[0], [1]]), (1.0, [[1], [1]])]
    states = one_state_per_determinant(dets)
    jastrow, _ = pyq.generate_jastrow(mol)
    wfs = {
        "multi": MultiplyWF(Slater(mol, mf, states=states), copy.deepcopy(jastrow)),
        "separate": [MultiplyWF(Slater(mol, mf, determinants=st), copy.deepcopy(jastrow)) for st in states],
    }
    out = {}
    for k, wf in wfs.items():
        energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
        out[k] = sample_overlap(wf, pyq.initial_guess(mol, 30, rng=1), energy, nblocks=2, nsteps_per_block=3, rng=2)
    for x, y in zip(out["multi"][:2], out["separate"][:2]):
        for k in y:
            np.testing.assert_allclose(x[k], y[k], rtol=1e-8, atol=1e-10, err_msg=k)


def test_norm(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    wf = Slater(mol, mf, states=STATES)
    configs = pyq.initial_guess(mol, 5, rng=3)
    before = wf.recompute(configs)[1]
    wf.set_log_norm([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_array_equal(wf.log_norm(), [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(wf.value()[1], before - np.array([0.1, 0.2, 0.3, 0.4])[:, np.newaxis])
    with pytest.raises(ValueError):
        wf.set_log_norm(0.1)
    # through MultiplyWF, which picks the Slater to set the norms
    prod = MultiplyWF(pyq.generate_jastrow(mol)[0], Slater(mol, mf, states=STATES))
    prod.set_log_norm(np.arange(4.0))
    np.testing.assert_allclose(prod.log_norm(), np.arange(4.0))


def test_rejects_and_helpers(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    with pytest.raises(ValueError):
        Slater(mol, mf, determinants=STATES[0], states=STATES)
    with pytest.raises(ValueError):
        Slater(mol, mf, states=[[(1.0, HF)], [(1e-4, UP12)]], tol=1e-3)
    wf = Slater(mol, mf, states=[[(1.0, HF)], [(1.0, UP12), (1e-4, DN13)]], tol=1e-3)
    assert wf.parameters["det_coeff"].shape == (2,)
    with pytest.raises(NotImplementedError):
        wf.pgradient()
    assert one_state_per_determinant([(0.3, HF), (-0.2, UP12)]) == [[(1.0, HF)], [(1.0, UP12)]]


# Periodic systems: 2x1x1 supercell, so each twist has 2 k-points; orbitals are complex.


def pbc_states(supercell, mf, twist):
    """Four states built from the HF determinant and excitations at this twist's k-points.
    Each occupation lists the orbitals of every primitive k-point; only the twist's are used."""
    umf = pyscf.pbc.scf.addons.convert_to_khf(mf).to_uhf()
    ((_, hf),) = single_determinant_from_mf(umf)
    kinds = pyq.create_supercell_twists(supercell, mf)["primitive_ks"][twist]

    def excite(*spin_k):
        occ = copy.deepcopy(hf)
        for s, k in spin_k:
            occ[s][k] = [1]
        return occ

    return [
        [(1.0, hf)],
        [(1.0, excite((0, kinds[0])))],
        [(0.7, hf), (0.3, excite((1, kinds[1])))],
        [(1.0, excite((0, kinds[1]))), (0.5, excite((1, kinds[0]))), (-0.2, excite((0, kinds[0]), (1, kinds[0])))],
    ]


@pytest.fixture(scope="module", params=["H_pbc_sto3g_krks", "H_pbc_sto3g_kuks"])
def h_pbc(request):
    mol, mf = request.getfixturevalue(request.param)
    return pyq.get_supercell(mol, np.diag([2, 1, 1])), mf


@pytest.mark.parametrize("twist", [0, 1])
def test_pbc_states_match_separate(h_pbc, twist):
    supercell, mf = h_pbc
    states = pbc_states(supercell, mf, twist)
    kws = dict(twist=twist, eval_gto_precision=1e-6)
    wf = Slater(supercell, mf, states=states, **kws)
    assert wf.dtype == complex and wf.nwf == 4
    check_same_states(supercell, wf, separate(supercell, mf, states, **kws))


def test_pbc_select_derivatives(h_pbc):
    supercell, mf = h_pbc
    wf = Slater(supercell, mf, states=pbc_states(supercell, mf, 1), twist=1, eval_gto_precision=1e-6)
    for i in range(wf.nwf):
        view = SelectWF(wf, i)
        configs = pyq.initial_guess(supercell, 10, rng=i)
        _, configs = pyq.vmc(view, configs, nblocks=1, nsteps_per_block=2, tstep=1, verbose=False, rng=i)
        for k, v in testwf.test_updateinternals(view, configs).items():
            assert v < 1e-5, k
        testwf.test_testvalue_many(view, configs)
        assert min(testwf.test_wf_gradient(view, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        assert min(testwf.test_wf_laplacian(view, configs, d) for d in [1e-4, 1e-5, 1e-6]) < 1e-5
        for func in [testwf.test_wf_gradient_value, testwf.test_wf_gradient_laplacian]:
            for k, v in func(view, configs).items():
                assert v < 1e-10, (func.__name__, k, v)


def test_pbc_sample_overlap(li_cubic_ccecp):
    """Periodic Li with an ECP and the Ewald sum: multi-state Slater-Jastrow against
    separate Slater-Jastrows, at a twist with complex orbitals."""
    cell, mf = li_cubic_ccecp
    supercell = pyq.get_supercell(cell, np.diag([2, 1, 1]))
    states = pbc_states(supercell, mf, 1)
    jastrow, _ = pyq.generate_jastrow(supercell)
    wfs = {
        "multi": MultiplyWF(Slater(supercell, mf, states=states, twist=1), copy.deepcopy(jastrow)),
        "separate": [MultiplyWF(Slater(supercell, mf, determinants=st, twist=1), copy.deepcopy(jastrow)) for st in states],
    }
    assert wfs["multi"].dtype == complex
    out = {}
    for k, wf in wfs.items():
        energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(supercell))
        out[k] = sample_overlap(wf, pyq.initial_guess(supercell, 20, rng=1), energy, nblocks=2, nsteps_per_block=2, rng=2)
    for x, y in zip(out["multi"][:2], out["separate"][:2]):
        for k in y:
            np.testing.assert_allclose(x[k], y[k], rtol=1e-8, atol=1e-10, err_msg=k)
