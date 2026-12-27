"""The energy of a multi-wf object, evaluated once, equals the energies of its states."""

import copy

import numpy as np
import pytest

import pyqmc.api as pyq
from pyqmc.method.sample_many import compute_weights
from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF
from pyqmc.wf.concatenatewf import ConcatenateWF
from pyqmc.wf.multiplywf import MultiplyWF
from pyqmc.wf.slater import Slater

# ECP settings with no randomness, so that one evaluation of all states and one
# evaluation per state use the same quadrature points
DETERMINISTIC = {
    "threshold": dict(ecp_sampling="threshold", threshold=0, ecp_kws=dict(stochastic_rotation=False)),
    "fixed": dict(
        ecp_sampling="fixed",
        ecp_kws=dict(stochastic_rotation=False, nselect_deterministic=10**6, nselect_random=0),
    ),
}


@pytest.fixture(scope="module")
def lih_ecp(LiH_ccecp_rhf):
    mol, mf = LiH_ccecp_rhf
    jastrow = pyq.generate_jastrow(mol)[0]
    dets = [(1.0, [[0], [0]]), (1.0, [[1], [0]]), (1.0, [[0], [2]])]
    return mol, [MultiplyWF(Slater(mol, mf, determinants=[d]), copy.deepcopy(jastrow)) for d in dets]


@pytest.fixture(scope="module")
def li_pbc(li_cubic_ccecp):
    cell, mf = li_cubic_ccecp
    supercell = pyq.get_supercell(cell, np.diag([2, 1, 1]))
    jastrow = pyq.generate_jastrow(supercell)[0]
    return supercell, [
        MultiplyWF(Slater(supercell, mf, twist=t), copy.deepcopy(jastrow)) for t in [0, 1]
    ]


def configs_for(mol, wf, nconf=20):
    configs = pyq.initial_guess(mol, nconf, rng=1)
    _, configs = pyq.vmc(wf, configs, nblocks=1, nsteps_per_block=3, verbose=False, rng=2)
    return configs


@pytest.mark.parametrize("case", ["lih_ecp", "li_pbc"])
@pytest.mark.parametrize("sampling", list(DETERMINISTIC))
def test_energy_matches_states(case, sampling, request):
    mol, components = request.getfixturevalue(case)
    concat = ConcatenateWF(copy.deepcopy(components))
    refs = copy.deepcopy(components)
    configs = configs_for(mol, refs[0])
    concat.recompute(configs)
    for r in refs:
        r.recompute(configs)

    enacc = pyq.EnergyAccumulator(mol, **DETERMINISTIC[sampling])
    multi = enacc(configs, concat)
    single = [enacc(configs, r) for r in refs]
    nconf = configs.configs.shape[0]
    assert np.any(np.abs(multi["ecp"]) > 0)
    for k in single[0]:
        assert multi[k].shape == (concat.nwf, nconf), k
        np.testing.assert_allclose(multi[k], np.stack([s[k] for s in single]), rtol=1e-12, atol=1e-12, err_msg=k)

    averages = enacc.avg(configs, concat)
    np.testing.assert_allclose(averages["total"], [np.mean(s["total"]) for s in single], rtol=1e-12)

    # the multi-wf accumulator: H_ij = <E_j psi_i^* psi_j / rho>
    weights = compute_weights(concat)
    h = EnergyAccumulatorMultipleWF(enacc).avg(configs, concat, weights)["total"]
    ref = np.einsum("jc,ijc->ij", np.stack([s["total"] for s in single]), weights) / nconf
    np.testing.assert_allclose(h, ref, rtol=1e-12, atol=1e-12)


def test_single_wf_shapes_unchanged(lih_ecp):
    mol, components = lih_ecp
    wf = copy.deepcopy(components[0])
    configs = configs_for(mol, wf)
    out = pyq.EnergyAccumulator(mol)(configs, wf)
    for k, v in out.items():
        assert v.shape == (configs.configs.shape[0],), k
