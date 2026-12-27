"""End-to-end check of the multi-state Slater and sample_overlap.

With no Jastrow, the Hamiltonian and overlap sampled in a basis of single
determinants must reproduce the exact Hamiltonian in that basis and the identity.
Stretched H2 is used because its determinants couple strongly: the HF-double and
single-single elements are exchange integrals of about 0.13 Ha, so a wrong
off-diagonal element, including a wrong sign, is far outside the error bars.
"""

import numpy as np
import pyscf.ao2mo
import pyscf.fci

import pyqmc.api as pyq
from pyqmc.method.sample_many import sample_overlap
from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF
from pyqmc.wf.determinant_tools import one_state_per_determinant

# occupations [up, down]; orbitals 0 and 1 are sigma_g and sigma_u
DETERMINANTS = [
    (1.0, [[0], [0]]),  # HF
    (1.0, [[1], [0]]),  # single, up
    (1.0, [[0], [1]]),  # single, down
    (1.0, [[1], [1]]),  # double
    (1.0, [[0], [2]]),  # single to a higher orbital
]


def exact_hamiltonian(mol, mf, determinants):
    """<D_i|H|D_j> for two-electron determinants, from full CI vectors in the whole orbital space."""
    norb = mf.mo_coeff.shape[1]
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff  # includes the ECP
    h2 = pyscf.ao2mo.restore(1, pyscf.ao2mo.full(mol, mf.mo_coeff), norb)
    hop = pyscf.fci.direct_spin1.absorb_h1e(h1, h2, norb, (1, 1), 0.5)
    vectors = []
    for _, (up, down) in determinants:
        assert len(up) == 1 and len(down) == 1
        c = np.zeros((norb, norb))
        c[up[0], down[0]] = 1.0  # with one electron per spin, the string address is the orbital
        vectors.append(c)
    hvectors = [pyscf.fci.direct_spin1.contract_2e(hop, c, norb, (1, 1)) for c in vectors]
    h = np.array([[np.sum(ci * hj) for hj in hvectors] for ci in vectors])
    return h + mol.energy_nuc() * np.eye(len(determinants))


def sample_groups(mol, mf, determinants, ngroups=16, nconfig=125, nwarmup=30, nsteps=100, seed=0):
    """Normalized H_ij and S_ij from independent groups of walkers.

    The off-diagonal elements decorrelate slowly, so errors from consecutive blocks
    of one run are too small. Each group has its own walkers, warmup, and random
    stream, so the spread of the group estimates is an honest error.

    :returns: (ngroups, nwf, nwf) arrays H and S, each normalized by sqrt(S_ii S_jj)
    """
    H, S = [], []
    for g in range(ngroups):
        rng = np.random.default_rng([seed, g])
        wf = pyq.Slater(mol, mf, states=one_state_per_determinant(determinants))
        configs = pyq.initial_guess(mol, nconfig, rng=rng)
        _, _, configs = sample_overlap(wf, configs, None, nblocks=1, nsteps_per_block=nwarmup, rng=rng)
        energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
        weighted, unweighted, _ = sample_overlap(wf, configs, energy, nblocks=1, nsteps_per_block=nsteps, rng=rng)
        overlap = np.real(unweighted["overlap"][0])
        norm = np.sqrt(np.outer(overlap.diagonal(), overlap.diagonal()))
        H.append(np.real(weighted["total"][0]) / norm)
        S.append(overlap / norm)
    return np.array(H), np.array(S)


def mean_err(groups):
    return groups.mean(axis=0), groups.std(axis=0, ddof=1) / np.sqrt(groups.shape[0])


def test_ci_hamiltonian(H2_ccecp_rhf):
    mol, mf = H2_ccecp_rhf
    h_exact = exact_hamiltonian(mol, mf, DETERMINANTS)
    np.testing.assert_allclose(h_exact[0, 0], mf.e_tot, atol=1e-10)
    assert abs(h_exact[0, 3]) > 0.1 and abs(h_exact[1, 2]) > 0.1

    H, S = sample_groups(mol, mf, DETERMINANTS)
    (h, herr), (s, serr) = mean_err(H), mean_err(S)

    # The check is only as strong as the error bars on the large couplings: with
    # these limits, a sign error in either misses by more than 16 error bars.
    assert herr[0, 3] < abs(h_exact[0, 3]) / 8
    assert herr[1, 2] < abs(h_exact[1, 2]) / 8

    # With no Jastrow the local energy has heavy tails (the electron-electron cusp
    # is not cancelled), so z has heavier tails than a normal variable: over 10
    # seeds the largest z over these 45 elements was 4.1.
    z_h = np.abs(h - h_exact) / herr
    off = ~np.eye(len(DETERMINANTS), dtype=bool)
    z_s = np.abs(s[off]) / serr[off]
    assert np.max(z_h) < 6, f"H z-scores\n{z_h}"
    assert np.max(z_s) < 6, f"S z-scores\n{z_s}"
