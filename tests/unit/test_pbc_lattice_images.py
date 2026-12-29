import itertools

import numpy as np
import pyscf.pbc.gto
import pyscf.pbc.gto.eval_gto
import pytest

from pyqmc.pbc.supercell import get_supercell
from pyqmc.wf.numba.pbcgto import PeriodicAtomicOrbitalEvaluator
from pyqmc.wf.orbitals import PBCOrbitalEvaluatorKpoints


@pytest.fixture(scope="module")
def large_cell():
    """A cell larger than the orbital cutoff radius, with one atom on a corner."""
    L = 13.26
    cell = pyscf.pbc.gto.Cell(
        atom=f"Li 0 0 0; Li {L / 4} {L / 4} {L / 4}",
        basis="ccecpccpvdz",
        ecp={"Li": "ccecp"},
        unit="B",
        verbose=0,
    )
    cell.exp_to_discard = 0.1
    cell.build(a=np.eye(3) * L)

    a = cell.lattice_vectors()
    frac = np.random.default_rng(0).random((1000, 3))
    corners = np.array(list(itertools.product([1e-6, 1 - 1e-6], repeat=3)))
    points = np.concatenate([frac, corners]) @ a
    n = np.array(list(itertools.product(range(-4, 5), repeat=3)))
    reference = pyscf.pbc.gto.eval_gto.eval_gto(
        cell, "GTOval_sph", points, kpts=np.zeros((1, 3)), Ls=n @ a
    )[0]
    return cell, points, reference


def test_pyscf_evaluator_lattice_sum(large_cell):
    """AOs at points anywhere in the cell, including next to every corner, match a
    lattice sum over all images within four cells."""
    cell, points, reference = large_cell
    orbitals = PBCOrbitalEvaluatorKpoints(get_supercell(cell, np.eye(3)))
    aos = orbitals.eval_gto("GTOval_sph", points)[0]
    assert np.max(np.abs(aos - reference)) < 1e-5


def test_numba_evaluator_lattice_sum(large_cell):
    cell, points, reference = large_cell
    orbitals = PeriodicAtomicOrbitalEvaluator(cell)
    aos = np.asarray(orbitals.eval_gto("GTOval_sph", points))[0]
    assert np.max(np.abs(aos - reference)) < 1e-5


@pytest.fixture(scope="module")
def skewed_cell():
    """A small cell with acute angles, where images beyond the nearest cells matter."""
    a = np.array([[3.0, 0.0, 0.0], [2.2, 2.0, 0.0], [1.8, 1.0, 2.0]])
    cell = pyscf.pbc.gto.Cell(
        atom="Li 0 0 0",
        basis="ccecpccpvdz",
        ecp={"Li": "ccecp"},
        a=a,
        unit="B",
        spin=1,
        verbose=0,
    )
    cell.exp_to_discard = 0.1
    cell.build()
    points = np.random.default_rng(0).random((300, 3)) @ a
    n = np.array(list(itertools.product(range(-8, 9), repeat=3)))
    reference = pyscf.pbc.gto.eval_gto.eval_gto(
        cell, "GTOval_sph", points, kpts=np.zeros((1, 3)), Ls=n @ a
    )[0]
    return cell, points, reference


def test_pyscf_evaluator_skewed_cell(skewed_cell):
    """At the default eval_gto_precision. Missing lattice images give errors of
    about 0.3 here."""
    cell, points, reference = skewed_cell
    orbitals = PBCOrbitalEvaluatorKpoints(get_supercell(cell, np.eye(3)))
    aos = orbitals.eval_gto("GTOval_sph", points)[0]
    assert np.max(np.abs(aos - reference)) < 1e-4


def test_numba_evaluator_skewed_cell(skewed_cell):
    cell, points, reference = skewed_cell
    orbitals = PeriodicAtomicOrbitalEvaluator(cell)
    aos = np.asarray(orbitals.eval_gto("GTOval_sph", points))[0]
    assert np.max(np.abs(aos - reference)) < 1e-4
