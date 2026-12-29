"""SymmetryAccumulatorPBC returns the symmetry eigenvalue of a symmetric wave function."""

import numpy as np
import pytest

import pyqmc.api as pyq
import pyqmc.pbc.twists as twists
from pyqmc.observables.accumulators import SymmetryAccumulatorPBC
from pyqmc.pbc.supercell import get_supercell


def test_molecule_origin(H2_ccecp_rhf):
    """H2 along z with atoms at z=0 and z=r: the reflection through the bond center
    leaves the doubly occupied sigma_g orbital, and so the wave function, unchanged."""
    mol, mf = H2_ccecp_rhf
    wf, _ = pyq.generate_wf(mol, mf)
    configs = pyq.initial_guess(mol, 20, rng=1)
    wf.recompute(configs)
    center = mol.atom_coords().mean(axis=0)
    acc = SymmetryAccumulatorPBC(
        {"reflection_z": np.diag([1.0, 1.0, -1.0])}, {"reflection_z": center}
    )
    np.testing.assert_allclose(acc(configs, wf)["reflection_z"], 1.0, atol=1e-6)


def test_pbc_twists(H_pbc_sto3g_krks):
    """H at 0 and (1,1,1) in an fcc cell: inversion about (0.5,0.5,0.5) maps the
    crystal to itself, and each time-reversal-invariant k-point of the 2x2x2 mesh to
    itself, so Psi(I R) = Psi(R) at every twist. The walkers are given different
    wraps; at a nonzero twist, a result that depends on them has both signs."""
    cell, mf = H_pbc_sto3g_krks
    supercell = get_supercell(cell, np.eye(3))
    ntwists = len(twists.create_supercell_twists(supercell, mf)["twists"])
    acc = SymmetryAccumulatorPBC({"inversion": -np.eye(3)}, {"inversion": np.full(3, 0.5)})
    rng = np.random.default_rng(0)
    for twist in range(ntwists):
        wf, _ = pyq.generate_wf(supercell, mf, slater_kws=dict(twist=twist))
        configs = pyq.initial_guess(supercell, 20, rng=1)
        configs.wrap = rng.integers(-2, 3, size=configs.wrap.shape).astype(float)
        wf.recompute(configs)
        ratio = acc(configs, wf)["inversion"]
        np.testing.assert_allclose(ratio, 1.0, atol=1e-6, err_msg=f"twist {twist}")


def test_pbc_operator_not_in_lattice(H_pbc_sto3g_krks):
    cell, mf = H_pbc_sto3g_krks
    supercell = get_supercell(cell, np.eye(3))
    wf, _ = pyq.generate_wf(supercell, mf)
    configs = pyq.initial_guess(supercell, 5, rng=1)
    wf.recompute(configs)
    theta = np.pi / 5
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    acc = SymmetryAccumulatorPBC({"rotation": rotation}, {"rotation": np.zeros(3)})
    with pytest.raises(ValueError):
        acc(configs, wf)
