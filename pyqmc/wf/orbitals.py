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

import numpy as np
import pyscf.pbc.gto.eval_gto
import pyscf.pbc.gto.cell
import pyqmc.configurations.distance
import pyqmc.configurations.coord
import functools
import itertools

"""
The evaluators have the concept of a 'set' of atomic orbitals, that may apply to 
different sets of molecular orbitals

For example, for the PBC evaluator, each k-point is a set, since each molecular 
orbital is only a sum over the k-point of its type.

In the future, this could apply to orbitals of a given point group symmetry, for example.
"""


def get_wrapphase_real(x):
    return (-1) ** np.round(x / np.pi)


def get_wrapphase_complex(x):
    return np.exp(1j * x)


def get_complex_phase(x):
    return x / np.abs(x)


def mol_eval_gto(mol, evalstr, primcoords):
    aos = mol.eval_gto(evalstr, primcoords)
    if "deriv2" in evalstr:
        aos[4] += aos[7] + aos[9]
        aos = aos[:5]
    return aos


class MoleculeOrbitalEvaluator:
    def __init__(self, mol, mo_coeff, evaluate_orbitals_with="pyscf"):
        self.parameters = {
            "mo_coeff_alpha": np.asarray(mo_coeff[0]),
            "mo_coeff_beta": np.asarray(mo_coeff[1]),
        }
        self.parm_names = ["mo_coeff_alpha", "mo_coeff_beta"]
        iscomplex = bool(sum(map(np.iscomplexobj, self.parameters.values())))

        self._mol = mol
        self.ao_dtype = float  # evaluator.dtype
        self.mo_dtype = complex if iscomplex else self.ao_dtype
        if evaluate_orbitals_with == "pyscf":
            self.eval_gto = functools.partial(mol_eval_gto, self._mol)
        elif evaluate_orbitals_with == "numba":
            import pyqmc.wf.numba.gto

            evaluator = pyqmc.wf.numba.gto.AtomicOrbitalEvaluator(mol)

            self.eval_gto = evaluator.eval_gto
        else:
            raise ValueError(
                f"{evaluate_orbitals_with} not recognized; evaluate_orbitals_with must be 'pyscf' or 'numba'"
            )

    def nmo(self):
        return [
            self.parameters["mo_coeff_alpha"].shape[-1],
            self.parameters["mo_coeff_beta"].shape[-1],
        ]

    def aos(self, eval_str, configs, mask=None):
        """"""
        mycoords = configs.configs if mask is None else configs.configs[mask]
        mycoords = mycoords.reshape((-1, mycoords.shape[-1]))
        aos = np.asarray(self.eval_gto(eval_str, mycoords))[np.newaxis]
        if len(aos.shape) == 4:  # if derivatives are included
            return aos.reshape((1, aos.shape[1], *mycoords.shape[:-1], aos.shape[-1]))
        else:
            return aos.reshape((1, *mycoords.shape[:-1], aos.shape[-1]))

    def mos(self, ao, spin):
        return ao[0].dot(self.parameters[self.parm_names[spin]])

    def pgradient(self, ao, spin):
        nelec = [self.parameters[self.parm_names[spin]].shape[1]]
        return (np.array(nelec), ao)


def cell_eval_gto(orb_evaluator, evalstr, primcoords):
    aos = pyscf.pbc.gto.eval_gto.eval_gto(
        orb_evaluator._cell,
        evalstr,
        primcoords,
        kpts=orb_evaluator._kpts,
        Ls=orb_evaluator.Ls,
    )
    aos = np.asarray(aos)
    if "deriv2" in evalstr:
        aos[:, 4] += aos[:, 7] + aos[:, 9]
        aos = aos[:, :5]
    return aos


class PBCOrbitalEvaluatorKpoints:
    """
    Evaluate orbitals from a PBC object.
    cell is expected to be one made with make_supercell().
    mo_coeff should be in [spin][k][ao,mo] order
    kpts should be a list of the k-points corresponding to mo_coeff

    """

    def __init__(
        self,
        cell,
        mo_coeff=None,
        kpts=None,
        eval_gto_precision=None,
        evaluate_orbitals_with="pyscf",
    ):
        """
        :parameter cell: PyQMC supercell object (from get_supercell)
        :parameter mo_coeff: (2, nk, nao, nelec) array. MO coefficients for all kpts of primitive cell. If None, this object can't evaluate mos(), but can still evaluate aos().
        :parameter kpts: list of kpts to evaluate AOs
        :eval_gto_precision: desired value of orbital at rcut, used for determining rcut for periodic system. Default value = 0.01
        """
        self._cell = cell.original_cell
        self.S = cell.S
        self.Lprim = self._cell.lattice_vectors()

        self._kpts = (
            np.zeros((1, 3)) if kpts is None else np.asarray(kpts).reshape((-1, 3))
        )
        self.isgamma = np.abs(self._kpts).sum() < 1e-9

        eval_gto_precision = 1e-2 if eval_gto_precision is None else eval_gto_precision

        if mo_coeff is not None:
            nelec_per_kpt = [np.asarray([m.shape[1] for m in mo]) for mo in mo_coeff]
            self.param_split = [np.cumsum(nelec_per_kpt[spin]) for spin in [0, 1]]
            self.parm_names = ["mo_coeff_alpha", "mo_coeff_beta"]
            self.parameters = {
                "mo_coeff_alpha": np.asarray(np.concatenate(mo_coeff[0], axis=1)),
                "mo_coeff_beta": np.asarray(np.concatenate(mo_coeff[1], axis=1)),
            }
            iscomplex = bool(sum(map(np.iscomplexobj, self.parameters.values())))
        else:
            iscomplex = False  # Is this right??

        self.mo_dtype = complex if iscomplex else float
        self.get_wrapphase = get_wrapphase_complex if iscomplex else get_wrapphase_real

        self.rcut = _estimate_rcut(self._cell, eval_gto_precision)
        self.Ls = lattice_images(self._cell, self.rcut.max())
        if evaluate_orbitals_with == "pyscf":
            self.eval_gto = functools.partial(cell_eval_gto, self)
        elif evaluate_orbitals_with == "numba":
            import pyqmc.wf.numba.pbcgto

            evaluator = pyqmc.wf.numba.pbcgto.PeriodicAtomicOrbitalEvaluator(
                cell.original_cell,
                kpts=self._kpts,
                eval_gto_precision=eval_gto_precision,
            )
            self.eval_gto = evaluator.eval_gto
        else:
            raise ValueError(
                f"{evaluate_orbitals_with} not recognized; evaluate_orbitals_with must be 'pyscf' or 'numba'"
            )

    def nmo(self):
        return [
            self.parameters["mo_coeff_alpha"].shape[-1],
            self.parameters["mo_coeff_beta"].shape[-1],
        ]

    def aos(self, eval_str, configs, mask=None):
        """
        Returns an ndarray in order [k,..., orbital] of the ao's if value is requested

        if a derivative is requested, will instead return [k,d,...,orbital].

        The ... is the total length of mycoords. You'll need to reshape if you want the original shape
        """
        mycoords = configs.configs if mask is None else configs.configs[mask]
        mycoords = mycoords.reshape((-1, mycoords.shape[-1]))
        primcoords, primwrap = pyqmc.pbc.pbc.enforce_pbc(self.Lprim, mycoords)
        ao = np.asarray(self.eval_gto(eval_str, primcoords))
        if not self.isgamma:
            wrap = configs.wrap if mask is None else configs.wrap[mask]
            wrap = np.dot(wrap, self.S)
            wrap = wrap.reshape((-1, wrap.shape[-1])) + primwrap
            kdotR = np.linalg.multi_dot(
                (self._kpts, self._cell.lattice_vectors().T, wrap.T)
            )
            # k, coordinate
            wrap_phase = self.get_wrapphase(kdotR)
            # ao is (k, [d,] coordinate, orbital); broadcast the phase over d and orbital
            wrap_phase = wrap_phase.reshape(
                (wrap_phase.shape[0],) + (1,) * (ao.ndim - 3) + (wrap_phase.shape[1], 1)
            )
            if np.iscomplexobj(ao) or not np.iscomplexobj(wrap_phase):
                ao *= wrap_phase  # in place: ao is a fresh array from eval_gto
            else:
                ao = ao * wrap_phase
        if len(ao.shape) == 4:  # if derivatives are included
            return ao.reshape(
                (ao.shape[0], ao.shape[1], *mycoords.shape[:-1], ao.shape[-1])
            )
        else:
            return ao.reshape((ao.shape[0], *mycoords.shape[:-1], ao.shape[-1]))

    def mos(self, ao, spin):
        """ao should be [k,[d],...,ao].
        Returns a concatenated list of all molecular orbitals in form [..., mo]

        In the derivative case, returns [d,..., mo]
        """
        p = np.split(
            self.parameters[self.parm_names[spin]],
            self.param_split[spin],
            axis=-1,
        )
        ps = [0] + list(self.param_split[spin])
        nelec = self.parameters[self.parm_names[spin]].shape[1]
        out = np.zeros([nelec, *ao[0].shape[:-1]], dtype=self.mo_dtype)
        for i, ak, mok in zip(range(len(ao)), ao, p[:-1]):
            np.einsum(
                "...a,an->n...", ak, mok, out=out[ps[i] : ps[i + 1]], optimize="greedy"
            )
        return out.transpose([*np.arange(1, len(out.shape)), 0])

    def pgradient(self, ao, spin):
        """
        returns:
        N sets of atomic orbitals
        split: which molecular orbitals correspond to which set

        You can construct the determinant by doing, for example:
        split, aos = pgradient(self.aos)
        mos = np.split(range(nmo),split)
        for ao, mo in zip(aos,mos):
            for i in mo:
                pgrad[:,:,i] = self._testcol(i,spin,ao)

        """
        return self.param_split[spin], ao


def cell_circumsphere(cell):
    """Center and radius of the smallest sphere centered on the cell center that
    contains the cell."""
    a = cell.lattice_vectors()
    center = a.sum(axis=0) / 2
    corners = np.array(list(itertools.product([0, 1], repeat=3))) @ a
    return center, np.linalg.norm(corners - center, axis=1).max()


def lattice_images(cell, rcut):
    """Lattice vectors L, sorted by length, for which some point in the cell is
    within rcut of an atom image R_a + L.

    Orbitals are evaluated at points wrapped into the cell, not at atoms, so this
    differs from cell.get_lattice_Ls(rcut), which keeps L by atom-atom distance.
    Uses the bound |R_a + L - center| <= rcut + circumradius, which every needed L
    satisfies.

    :parameter rcut: scalar, or (natom,) cutoff radius for each atom
    """
    a = cell.lattice_vectors()
    center, radius = cell_circumsphere(cell)
    offsets = cell.atom_coords() - center
    reach = np.broadcast_to(rcut, len(offsets)) + radius
    # |n_i| = |L . b_i| <= |L| |b_i| with b_i the rows of inv(a).T
    lmax = (reach + np.linalg.norm(offsets, axis=1)).max()
    nmax = np.ceil(lmax * np.linalg.norm(np.linalg.inv(a), axis=0)).astype(int)
    n = itertools.product(*[range(-m, m + 1) for m in nmax])
    Ls = np.array(list(n)) @ a
    dist = np.linalg.norm(offsets[:, np.newaxis] + Ls[np.newaxis], axis=-1)
    Ls = Ls[np.any(dist <= reach[:, np.newaxis], axis=0)]
    return Ls[np.argsort(np.linalg.norm(Ls, axis=1), kind="stable")]


def _estimate_rcut(cell, eval_gto_precision):
    """
    Returns the cutoff raidus, above which each shell decays to a value less than the
    required precsion
    """
    vol = cell.vol
    weight_penalty = vol  # ~ V[r] * (vol/ngrids) * ngrids
    init_rcut = pyscf.pbc.gto.cell.estimate_rcut(cell, precision=eval_gto_precision)
    precision = eval_gto_precision / max(weight_penalty, 1)
    rcut = []
    for ib in range(cell.nbas):
        l = cell.bas_angular(ib)
        es = cell.bas_exp(ib)
        cs = abs(cell._libcint_ctr_coeff(ib)).max(axis=1)
        norm_ang = ((2 * l + 1) / (4 * np.pi)) ** 0.5
        fac = 2 * np.pi / vol * cs * norm_ang / es / precision
        r = init_rcut
        for _ in range(2):
            r = (np.log(fac * r ** (l + 1) + 1.0) / es) ** 0.5
        rcut.append(r.max())
    return np.array(rcut)
