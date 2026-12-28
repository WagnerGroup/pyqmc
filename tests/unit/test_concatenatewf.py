import copy

import numpy as np
import pytest

import pyqmc.api as pyq
import pyqmc.wf.testwf as testwf
from pyqmc.wf.concatenatewf import ConcatenateWF, SelectWF, is_multiwf
from pyqmc.wf.multiplywf import MultiplyWF
from pyqmc.wf.slater import Slater


def randomize(wf, seed):
    """Random values for every parameter but the orbital coefficients."""
    rng = np.random.default_rng(seed)
    for k in list(wf.parameters.keys()):
        if "mo_coeff" not in k:
            wf.parameters[k] = rng.random(wf.parameters[k].shape)
    return wf


def molecule_components(mol, mf):
    """Three different single wave functions for LiH: a Slater-Jastrow, a
    two-determinant Slater-Jastrow, and a Slater alone."""
    hf = (1.0, [[0, 1], [0, 1]])
    single = (0.5, [[0, 2], [0, 1]])
    return [
        randomize(MultiplyWF(Slater(mol, mf, determinants=[hf]), pyq.generate_jastrow(mol)[0]), 1),
        randomize(MultiplyWF(Slater(mol, mf, determinants=[hf, single]), pyq.generate_jastrow(mol)[0]), 2),
        Slater(mol, mf, determinants=[single]),
    ]


def pbc_components(supercell, mf):
    """Slater-Jastrows at two twists; the second is complex."""
    return [
        randomize(
            MultiplyWF(Slater(supercell, mf, twist=t, eval_gto_precision=1e-6), pyq.generate_jastrow(supercell)[0]),
            t + 1,
        )
        for t in [0, 1]
    ]


@pytest.fixture(scope="module")
def lih_components(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    return mol, molecule_components(mol, mf)


@pytest.fixture(scope="module")
def pbc_case(H_pbc_sto3g_krks):
    mol, mf = H_pbc_sto3g_krks
    supercell = pyq.get_supercell(mol, np.diag([2, 1, 1]))
    return supercell, pbc_components(supercell, mf)


def assert_stacked(multi, singles):
    """The multi-wf result equals the single results stacked on a leading axis."""
    np.testing.assert_array_equal(multi, np.stack(singles))


def check_against_components(mol, components, nconf=12, seed=3):
    concat = ConcatenateWF(copy.deepcopy(components))
    refs = copy.deepcopy(components)
    rng = np.random.default_rng(seed)
    configs = pyq.initial_guess(mol, nconf, rng=seed)
    _, configs = pyq.vmc(refs[0], configs, nblocks=1, nsteps_per_block=2, verbose=False, rng=seed)
    nelec = configs.configs.shape[1]

    for a, b in zip(concat.recompute(configs), zip(*[r.recompute(configs) for r in refs])):
        assert_stacked(a, b)

    points = rng.normal(size=(5, 3))
    for e in range(nelec):
        current = configs.electron(e)
        epos = configs.make_irreducible(e, configs.configs[:, e, :] + 0.3 * rng.normal(size=(nconf, 3)))
        mask = rng.random(nconf) < 0.5
        aip = configs.make_irreducible(e, configs.configs[:, e, np.newaxis, :] + 0.5 * points[np.newaxis])

        assert_stacked(concat.gradient(e, current), [r.gradient(e, current) for r in refs])
        grad, lap = concat.gradient_laplacian(e, current)
        ref = [r.gradient_laplacian(e, current) for r in refs]
        assert_stacked(grad, [g for g, _ in ref])
        assert_stacked(lap, [l for _, l in ref])
        for args in [(e, epos), (e, epos, mask), (e, aip)]:
            assert_stacked(concat.testvalue(*args)[0], [r.testvalue(*args)[0] for r in refs])
        assert_stacked(
            concat.testvalue_many(np.arange(nelec), epos),
            [r.testvalue_many(np.arange(nelec), epos) for r in refs],
        )

        grad, val, saved = concat.gradient_value(e, epos)
        ref = [r.gradient_value(e, epos) for r in refs]
        assert_stacked(grad, [g for g, _, _ in ref])
        assert_stacked(val, [v for _, v, _ in ref])
        assert len(saved) == len(refs)

        accept = rng.random(nconf) < 0.5
        configs.move(e, epos, accept)
        concat.updateinternals(e, epos, configs, mask=accept, saved_values=saved)
        for r, (_, _, s) in zip(refs, ref):
            r.updateinternals(e, epos, configs, mask=accept, saved_values=s)
        for a, b in zip(concat.value(), zip(*[r.value() for r in refs])):
            assert_stacked(a, b)

    # updateinternals without saved values
    epos = configs.make_irreducible(0, configs.configs[:, 0, :] + 0.1)
    configs.move(0, epos, np.ones(nconf, dtype=bool))
    concat.updateinternals(0, epos, configs)
    for r in refs:
        r.updateinternals(0, epos, configs)
    for a, b in zip(concat.value(), zip(*[r.value() for r in refs])):
        assert_stacked(a, b)


def test_molecule_matches_components(lih_components):
    mol, components = lih_components
    check_against_components(mol, components)


def test_pbc_matches_components(pbc_case):
    supercell, components = pbc_case
    assert ConcatenateWF(components).dtype == complex
    check_against_components(supercell, components)


def check_single_wf(wf, configs, epsilon=1e-5):
    """The checks of test_wf_derivatives.run_tests, except pgradient."""
    for k, item in testwf.test_updateinternals(wf, configs).items():
        assert item < epsilon, k
    testwf.test_mask(wf, 0, configs.electron(0), mask=np.arange(configs.configs.shape[0]) % 2 == 0)
    testwf.test_testvalue_many(wf, configs)
    err = [testwf.test_wf_gradient(wf, configs, delta) for delta in [1e-4, 1e-5, 1e-6, 1e-7]]
    assert min(err) < epsilon
    err = [testwf.test_wf_laplacian(wf, configs, delta) for delta in [1e-4, 1e-5, 1e-6, 1e-7]]
    assert min(err) < epsilon
    for func in [testwf.test_wf_gradient_value, testwf.test_wf_gradient_laplacian]:
        for k, v in func(wf, configs).items():
            assert v < 1e-10, (func.__name__, k, v)


@pytest.mark.parametrize("case", ["lih_components", "pbc_case"])
def test_select_derivatives(case, request):
    mol, components = request.getfixturevalue(case)
    concat = ConcatenateWF(copy.deepcopy(components))
    for i in range(concat.nwf):
        wf = SelectWF(concat, i)
        configs = pyq.initial_guess(mol, 10, rng=i)
        _, configs = pyq.vmc(wf, configs, nblocks=1, nsteps_per_block=2, tstep=1, verbose=False, rng=i)
        check_single_wf(wf, configs)


def test_select_vmc_identical(LiH_sto3g_rhf, lih_components):
    """VMC on one state through SelectWF reproduces VMC on that state alone."""
    mol, _ = LiH_sto3g_rhf
    _, components = lih_components
    concat = ConcatenateWF(copy.deepcopy(components))
    single = copy.deepcopy(components[1])
    configs = pyq.initial_guess(mol, 20, rng=5)
    run = dict(nblocks=2, nsteps_per_block=3, verbose=False, rng=6)
    df1, c1 = pyq.vmc(SelectWF(concat, 1), configs.copy(), accumulators={"energy": pyq.EnergyAccumulator(mol)}, **run)
    df2, c2 = pyq.vmc(single, configs.copy(), accumulators={"energy": pyq.EnergyAccumulator(mol)}, **run)
    np.testing.assert_array_equal(c1.configs, c2.configs)
    for k in df2:
        if k.endswith("time"):
            continue
        np.testing.assert_array_equal(np.asarray(df1[k]), np.asarray(df2[k]))


def test_parameters_and_norm(lih_components):
    _, components = lih_components
    concat = ConcatenateWF(copy.deepcopy(components))
    assert is_multiwf(concat) and concat.nwf == 3
    assert not is_multiwf(components[0])
    assert "wf2wf1det_coeff" in list(concat.parameters.keys())
    concat.parameters["wf3det_coeff"] = np.array([2.0])
    assert concat.components[2].parameters["det_coeff"][0] == 2.0

    assert concat.can_set_norm()
    concat.set_log_norm([0.1, 0.2, 0.3])
    np.testing.assert_allclose(concat.log_norm(), [0.1, 0.2, 0.3], atol=1e-14)
    view = SelectWF(concat, -1)
    assert view.index == 2 and abs(view.log_norm() - 0.3) < 1e-14
    view.set_log_norm(0.7)
    np.testing.assert_allclose(concat.log_norm(), [0.1, 0.2, 0.7], atol=1e-14)
    with pytest.raises(ValueError):
        concat.set_log_norm([0.0, 0.0])


def test_rejects(lih_components):
    _, components = lih_components
    concat = ConcatenateWF(components)
    with pytest.raises(ValueError):
        ConcatenateWF([concat])
    with pytest.raises(ValueError):
        ConcatenateWF([])
    with pytest.raises(ValueError):
        SelectWF(components[0], 0)
    with pytest.raises(IndexError):
        SelectWF(concat, 3)
    with pytest.raises(NotImplementedError):
        concat.pgradient()
    with pytest.raises(NotImplementedError):
        SelectWF(concat, 0).pgradient()


def test_methods_reject_multiwf(lih_components):
    """Methods that take one wave function refuse a multi-wf object with a useful message."""
    from pyqmc.method.ensemble_optimization import optimize_ensemble
    from pyqmc.method.optvariance import optvariance

    mol, components = lih_components
    concat = ConcatenateWF(copy.deepcopy(components))
    configs = pyq.initial_guess(mol, 5, rng=0)
    for call in [lambda: pyq.vmc(concat, configs), lambda: pyq.rundmc(concat, configs)]:
        with pytest.raises(ValueError, match="SelectWF"):
            call()
    for call in [
        lambda: pyq.optimize(concat, configs, None),
        lambda: optvariance(None, concat, configs),
        lambda: optimize_ensemble([components[0], concat], configs, None, None),
    ]:
        with pytest.raises(ValueError, match="cannot be optimized"):
            call()
