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
import pyqmc.observables.energy as energy
import pyqmc.observables.ewald as ewald
import pyqmc.observables.ewald2d as ewald2d
import pyqmc.observables.ewald1d as ewald1d
import pyqmc.observables.ecp as ecp
from pyqmc.observables.stochastic_reconfiguration import StochasticReconfiguration
import copy
from pyqmc.wf.norm import is_norm_key
from pyqmc.wf.concatenatewf import is_multiwf
import time
from pyqmc.pbc.pbc import enforce_pbc


def gradient_generator(
    mol,
    wf,
    to_opt=None,
    nodal_cutoff=1e-3,
    eps=1e-3,
    inverse_strategy="regularized_inverse",
    **ewald_kwargs,
):
    return StochasticReconfiguration(
        EnergyAccumulator(mol, **ewald_kwargs),
        LinearTransform(wf.parameters, to_opt),
        nodal_cutoff=nodal_cutoff,
        eps=eps,
        inverse_strategy=inverse_strategy,
    )


def default_coulomb(mol, **kwargs):
    """The Coulomb evaluator for a molecule, or the Ewald sum for a cell's periodicity."""
    if not hasattr(mol, "a"):
        return energy.OpenCoulomb(mol, **kwargs)
    dimension = getattr(mol, "dimension", 3)
    if dimension == 3:
        return ewald.Ewald(mol, **kwargs)
    if dimension == 2:
        if "ewald_gmax" in kwargs:
            kwargs["gmax"] = kwargs.pop("ewald_gmax")
        return ewald2d.Ewald(mol, **kwargs)
    if dimension == 1:
        kwargs.pop("ewald_gmax", None)  # the 1D sum has no reciprocal lattice cutoff to set
        return ewald1d.Ewald(mol, axis=0, **kwargs)
    raise NotImplementedError(f"no Ewald sum for a cell with dimension {dimension}")


class EnergyAccumulator:
    """Returns local energy of each configuration in a dictionary.

    The keys are the energy terms ke, ee, ei, ecp and their sum total, plus grad2
    (the squared gradient of ln Psi, used by DMC) and total_sq (the squared modulus
    of the local energy). Since total_sq averages like any other key, the variance
    of the local energy is ``<total_sq> - |<total>|^2``;
    :func:`pyqmc.recipes.read_mc_output` reports it.

    :parameter ecp_sampling: how the nonlocal ECP is sampled: 'threshold'
        (:class:`pyqmc.observables.ecp.ThresholdECP`) or 'fixed'
        (:class:`pyqmc.observables.ecp.FixedBudgetECP`). Which is faster
        depends on the system and the wave function backend.
    :parameter threshold: used by 'threshold' sampling only.
    :parameter naip: number of quadrature points; see
        :func:`pyqmc.observables.ecp.default_naip`.
    :parameter ecp_kws: further keyword arguments for the ECP evaluator, such as
        nselect_deterministic and nselect_random for 'fixed' sampling.
    :parameter coulomb: an object with ``energy(configs) -> (ee, ei, ii)``. If None, it is
        built from `mol`: :class:`pyqmc.observables.energy.OpenCoulomb` for a molecule, and for
        a cell the Ewald sum that matches ``mol.dimension`` (3:
        :class:`pyqmc.observables.ewald.Ewald`, 2: :class:`pyqmc.observables.ewald2d.Ewald`,
        1: :class:`pyqmc.observables.ewald1d.Ewald`, periodic along the first lattice vector).
    :parameter kwargs: passed to the Coulomb (Ewald) evaluator when `coulomb` is None.
    """

    def __init__(
        self,
        mol,
        threshold=10,
        naip=None,
        ecp_sampling="threshold",
        ecp_kws=None,
        coulomb=None,
        **kwargs,
    ):
        self.mol = mol
        if coulomb is not None:
            self.coulomb = coulomb
        else:
            self.coulomb = default_coulomb(mol, **kwargs)
        self.ecp = ecp.make_ecp(
            mol, ecp_sampling, threshold=threshold, naip=naip, **(ecp_kws or {})
        )

    def __call__(self, configs, wf):
        """:returns: dictionary of (nconf,) arrays, or (nwf, nconf) for a multi-wf object"""
        ee, ei, ii = self.coulomb.energy(configs)
        ecp_val = self.ecp(configs, wf)
        ke, grad2 = energy.kinetic(configs, wf)
        if is_multiwf(wf):  # the Coulomb terms do not depend on the state
            ee = np.broadcast_to(ee, ke.shape).copy()
            ei = np.broadcast_to(ei, ke.shape).copy()

        total = np.asarray(ke + ee + ei + ecp_val + ii)
        return {
            "ke": np.asarray(ke),
            "ee": ee,
            "ei": ei,
            "ecp": ecp_val,
            "grad2": grad2,
            "total": total,
            "total_sq": np.abs(total) ** 2,
        }

    def avg(self, configs, wf):
        return {k: np.mean(it, axis=-1) for k, it in self(configs, wf).items()}

    def nonlocal_tmoves(self, configs, wf, e, tau):
        return self.ecp.nonlocal_tmoves(configs, wf, e, tau)

    def has_nonlocal_moves(self):
        return self.ecp.has_nonlocal_moves()

    def keys(self):
        return set(["ke", "ee", "ei", "ecp", "total", "grad2", "total_sq"])

    def shapes(self):
        return {"ke": (), "ee": (), "ei": (), "ecp": (), "total": (), "grad2": (), "total_sq": ()}


class LinearTransform:
    """
    Linearize a dictionary of wf parameters.

    :parameter dict parameters: the wave function parameters
    :parameter dict to_opt: is a dictionary with the keys to optimize, and its values are boolean arrays indicating which specific elements to optimize. None optimizes every parameter except log_norm (see pyqmc.wf.norm).

    Note:

    * to_opt[k] can't be boolean scalar; it has to be an array with the same dimension as parameters[k].
    * to_opt doesn't have to have all the keys of parameters, but all keys of to_opt must be keys of parameters.
    * If you change wf.parameters, then all serializations will be out of date.
    For example, if you serialize, then change wf.paramaters, then deserialize, the deserialization will be incorrect.
    """

    def __init__(self, parameters, to_opt=None):
        parameters = dict(parameters)
        if to_opt is None:  # every parameter but log_norm, which is not optimized
            to_opt = {
                k: np.ones(p.shape, dtype=bool) for k, p in parameters.items() if not is_norm_key(k)
            }
        self.to_opt = {k: o for k, o in to_opt.items() if np.any(o)}

        self.shapes = {k: parameters[k].shape for k in self.to_opt}
        self.slices = {k: np.prod(s) for k, s in self.shapes.items()}
        self.dtypes = {k: parameters[k].dtype for k in self.to_opt}
        self.complex = {k: d == complex for k, d in self.dtypes.items()}
        self.nimag = {k: to_opt[k].sum() if c else 0 for k, c in self.complex.items()}
        if any(self.nimag.values()):
            self.complex_inds = np.concatenate(
                [
                    np.ones(to_opt[k].sum(), dtype=bool) * c
                    for k, c in self.complex.items()
                ]
            )
        else:
            self.complex_inds = np.asarray([], dtype=bool)
        self.nparams = np.sum([v.sum() for v in self.to_opt.values()])

    def serialize_parameters(self, parameters):
        """Convert the dictionary to a linear list of gradients"""
        if len(self.to_opt) == 0:
            return np.zeros((0))
        params = np.concatenate(
            [parameters[k][opt] for k, opt in self.to_opt.items()]
        )
        return np.concatenate((params.real, params[self.complex_inds].imag))

    def serialize_pgradient(self, wf):
        """The parameter gradients of `wf` in the current configurations, serialized. Only the
        gradients of optimized parameters are requested, so that, for example, a Slater
        determinant whose orbitals are not optimized skips the orbital derivatives."""
        return self.serialize_gradients(wf.pgradient(self.to_opt.keys()))

    def serialize_gradients(self, pgrad):
        """Convert the dictionary to a linear list of gradients, mask allows for certain fixed parameters"""
        grads = []
        for k, opt in self.to_opt.items():
            mask = ~np.repeat(opt[np.newaxis, :], pgrad[k].shape[0], axis=0)
            # print(k, "mask", mask.shape, pgrad[k].shape, self.to_opt[k].shape)
            mask_grads = np.ma.array(pgrad[k], mask=mask).reshape(pgrad[k].shape[0], -1)
            grads.append(np.ma.compress_cols(mask_grads))
        if len(grads) == 0:
            return np.zeros((0))
        grads = np.concatenate(grads, axis=1)
        return np.concatenate((grads, grads[:, self.complex_inds] * 1j), axis=1)

    def deserialize(self, wf, parameters):
        """Convert serialized parameters to dictionary.
        Inputs:
        wf object (this is needed to fill in the frozen parameters)
        serialized parameters

        output: dictionary with the unserialized parameters.
        """
        n = 0
        m = self.nparams
        d = {}
        frozen_parms = {
            k: wf.parameters[k][~opt] for k, opt in self.to_opt.items()
        }

        for k, opt in self.to_opt.items():
            opt_ = opt.flatten()
            n_p = np.sum(opt_)

            flat_parms = np.zeros(self.slices[k], dtype=self.dtypes[k])
            flat_parms[~opt_] = frozen_parms[k]
            flat_parms[opt_] = np.real(parameters[n : n + n_p])
            if self.complex[k]:
                m_p = self.nimag[k]
                flat_parms[opt_] += parameters[m : m + m_p] * 1j
                m += m_p
            d[k] = np.asarray(flat_parms.reshape(self.shapes[k]))
            n += n_p
        return d


PGradTransform = StochasticReconfiguration


class SqAccumulator:
    r"""
    Accumulates structure factor

    .. math:: S(\vec{q}) = \langle \rho_{\vec{q}} \rho_{-\vec{q}} \rangle
                         = \langle \left| \sum_{j=1}^{N_e} e^{i\vec{q}\cdot\vec{r}_j} \right|^2 \rangle
    .. math:: S_{\rm spin}(\vec{q}) = \langle \left| \sum_{j=1}^{N_e} s_j e^{i\vec{q}\cdot\vec{r}_j} \right|^2 \rangle

    """

    def __init__(self, cell, nq=4, qlist=None):
        """
        Inputs:
            cell: pyscf Cell object
            nq: int. If qlist is nonzero, use a uniform grid of shape (nq, nq, nq)
            qlist: (n, 3) array-like. If qlist is provided, nq is ignored
        """
        if qlist is not None:
            self.qlist = qlist
        else:
            recvec = np.linalg.inv(cell.lattice_vectors()).T
            self.qlist = ewald.generate_positive_gpoints(nq, recvec)
        nup = cell.nelec[0]
        self.nelec = sum(cell.nelec)
        self.spins = np.ones((2, self.nelec))
        self.spins[1, nup:] = -1

    def __call__(self, configs, wf):
        exp_iqr = np.exp(1j * np.inner(configs.configs, self.qlist))
        sum_exp_iqr = np.einsum("ijk,sj->sik", exp_iqr, self.spins)
        Sq = (sum_exp_iqr.real**2 + sum_exp_iqr.imag**2) / self.nelec
        return {"Sq": Sq[0], "spinSq": Sq[1]}

    def avg(self, configs, wf):
        exp_iqr = np.exp(1j * np.inner(configs.configs, self.qlist))
        sum_exp_iqr = np.einsum("ijk,sj->sik", exp_iqr, self.spins)
        Sq = (sum_exp_iqr.real**2 + sum_exp_iqr.imag**2).mean(axis=1) / self.nelec
        return {"Sq": Sq[0], "spinSq": Sq[1]}

    def keys(self):
        return set(["Sq", "spinSq"])

    def shapes(self):
        return {"Sq": (len(self.qlist),), "spinSq": (len(self.qlist),)}


class SymmetryAccumulator:
    """
    Evaluates S * Psi(R) / Psi(R) for each many-body symmetry operator S given in a dictionary
    Makes use of the equivariance property S * Psi(R) = Psi(S * R) by transforming all electron coordinates R and recomputing the wf
    When defining a SymmetryAccumulator object, pass in a dictionary of symmetry operator names and their respective 3x3 unitary matrices
    For example, to evaluate a rotation of angle theta about the z-axis and mirror reflection about the yz plane, use the code

    rotation_z = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    reflection_yz = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    symmetry_operators = {"rotation_z": rotation_z, "reflection_yz": reflection_yz}
    acc = {"symmetry": SymmetryAccumulator(symmetry_operators=symmetry_operators)}
    """

    def __init__(self, symmetry_operators):
        """
        Inputs:
            symmetry_operators: dictionary of symmetry operator names and their respective unitary transformation matrices of shape (3,3)
        """
        self.symmetry_operators = symmetry_operators

    def __call__(self, configs, wf):
        symmetry_observables = {}
        original_wf_value = wf.value()
        configs_copy = copy.deepcopy(configs)
        for S_name, S_matrix in self.symmetry_operators.items():
            configs_copy.configs = np.einsum("ijk,kl->ijl", configs.configs, S_matrix)
            transformed_wf_value = wf.recompute(configs_copy)
            symmetry_observables[S_name] = (
                transformed_wf_value[0] / original_wf_value[0]
            ) * np.exp(transformed_wf_value[1] - original_wf_value[1])
        wf.recompute(configs)
        return symmetry_observables

    def avg(self, configs, wf):
        return {k: np.mean(it, axis=0) for k, it in self(configs, wf).items()}

    def keys(self):
        return self.shapes().keys()

    def shapes(self):
        return {S: () for S in self.symmetry_operators.keys()}


class SymmetryAccumulatorPBC:
    """
    Evaluates S * Psi(R) / Psi(R) for each many-body symmetry operator S given in a dictionary
    Makes use of the equivariance property S * Psi(R) = Psi(S * R) by transforming all electron coordinates R and recomputing the wf
    When defining a SymmetryAccumulator object, pass in a dictionary of symmetry operator names and their respective 3x3 unitary matrices
    For example, to evaluate a rotation of angle theta about the z-axis and mirror reflection about the yz plane, use the code

    rotation_z = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    reflection_yz = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    symmetry_operators = {"rotation_z": rotation_z, "reflection_yz": reflection_yz}
    acc = {"symmetry": SymmetryAccumulator(symmetry_operators=symmetry_operators)}
    """

    def __init__(self, symmetry_operators, origins):
        """
        Inputs:
            symmetry_operators: dictionary of symmetry operator names and their respective unitary transformation matrices of shape (3,3)
            origins: dictionary with the same keys as symmetry_operators with shape (3,);
                each operator acts as R -> (R - origin) @ S + origin

        For periodic configurations, the transformed electrons are wrapped back into
        the cell, and each S must map the simulation cell lattice to itself.
        """
        self.symmetry_operators = symmetry_operators
        self.origins = origins

    def __call__(self, configs, wf):
        symmetry_observables = {}
        original_wf_value = wf.value()
        for S_name, S_matrix in self.symmetry_operators.items():
            configs_copy = copy.deepcopy(configs)
            # walkers, electrons, dimension
            configs_copy.configs -= self.origins[S_name][np.newaxis, np.newaxis,:]
            configs_copy.configs = np.einsum("ijk,kl->ijl", configs_copy.configs, S_matrix)
            configs_copy.configs += self.origins[S_name][np.newaxis, np.newaxis,:]
            if hasattr(configs, 'wrap') and hasattr(configs, 'lvecs'):
                configs_copy.configs, wrap = enforce_pbc(configs_copy.lvecs, configs_copy.configs)
                # The absolute positions are configs + wrap @ lvecs, so S also acts on
                # the lattice vectors each walker has already wrapped by. Dropping
                # them makes the ratio depend on that history at nonzero twists.
                configs_copy.wrap = wrap + self._transform_wrap(configs.wrap, configs.lvecs, S_matrix)
            transformed_wf_value = wf.recompute(configs_copy)
            symmetry_observables[S_name] = (
                transformed_wf_value[0] / original_wf_value[0]
            ) * np.exp(transformed_wf_value[1] - original_wf_value[1])
        wf.recompute(configs)
        return symmetry_observables

    @staticmethod
    def _transform_wrap(wrap, lvecs, S_matrix):
        """wrap @ lvecs @ S in lattice coordinates; an integer array when S maps the
        lattice to itself."""
        M = lvecs @ S_matrix @ np.linalg.inv(lvecs)
        if not np.allclose(M, np.rint(M), atol=1e-8):
            raise ValueError("Symmetry operator does not map the simulation cell lattice to itself")
        return wrap @ np.rint(M)

    def avg(self, configs, wf):
        return {k: np.mean(it, axis=0) for k, it in self(configs, wf).items()}

    def keys(self):
        return self.shapes().keys()

    def shapes(self):
        return {S: () for S in self.symmetry_operators.keys()}

