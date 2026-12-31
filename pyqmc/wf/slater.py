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
import pyqmc.wf.determinant_tools as determinant_tools
import pyqmc.wf.orbitals
import pyqmc.pyscftools
import warnings
from pyqmc.wf.norm import NORM_KEY, SettableNorm, new_norm_parameter


def sherman_morrison_row(e, inv, vec):
    tmp = np.einsum("ek,ekj->ej", vec, inv)
    ratio = tmp[:, e]
    inv_ratio = inv[:, :, e] / ratio[:, np.newaxis]
    invnew = inv - np.einsum("ki,kj->kij", inv_ratio, tmp)
    invnew[:, :, e] = inv_ratio
    return ratio, invnew


def get_complex_phase(x):
    return x / np.abs(x)


class JoinParameters:
    """
    This class provides a dict-like interface that actually references
    other dictionaries in the background.
    If keys collide, then the first dictionary that matches the key will be returned.
    However, some bad things may happen if you have colliding keys.
    """

    def __init__(self, dicts):
        self.data = {}
        self.data = dicts

    def find_i(self, idx):
        for i, d in enumerate(self.data):
            if idx in d:
                return i

    def __setitem__(self, idx, value):
        i = self.find_i(idx)
        self.data[i][idx] = value

    def __getitem__(self, idx):
        i = self.find_i(idx)
        return self.data[i][idx]

    def __delitem__(self, idx):
        i = self.find_i(idx)
        del self.data[i][idx]

    def __iter__(self):
        for d in self.data:
            yield from d.keys()

    def __len__(self):
        return sum(len(i) for i in self.data)

    def items(self):
        for d in self.data:
            yield from d.items()

    def __repr__(self):
        return self.data.__repr__()

    def keys(self):
        for d in self.data:
            yield from d.keys()

    def values(self):
        for d in self.data:
            yield from d.values()


def sherman_morrison_ms(e, inv, vec):
    if inv.shape[-1] == 1:
        ratio = vec[:, :, 0] * inv[:, :, 0, 0]
        invnew = (inv[:, :, 0, 0] / ratio)[:, :, np.newaxis, np.newaxis]
        return ratio, invnew
    tmp = np.einsum("edk,edkj->edj", vec, inv)
    ratio = tmp[:, :, e]
    inv_ratio = inv[:, :, :, e] / ratio[:, :, np.newaxis]
    invnew = inv - np.einsum("kdi,kdj->kdij", inv_ratio, tmp)
    invnew[:, :, :, e] = inv_ratio
    return ratio, invnew


class Slater(SettableNorm):
    r"""
    A multi-determinant wave function object initialized
    via an SCF calculation.

    How to use with hci

    .. code-block:: python

        cisolver = pyscf.hci.SCI(mol)
        cisolver.select_cutoff=0.1
        nmo = mf.mo_coeff.shape[1]
        nelec = mol.nelec
        h1 = mf.mo_coeff.T.dot(mf.get_hcore()).dot(mf.mo_coeff)
        h2 = pyscf.ao2mo.full(mol, mf.mo_coeff)
        e, civec = cisolver.kernel(h1, h2, nmo, nelec, verbose=4)
        cisolver.ci = civec[0]
        wf = pyqmc.slater.Slater(mol, mf, cisolver, tol=0.1)

    How to use with CASCI/CASSCF

    .. code-block:: python

        cell, mf = pyq.recover_pyscf(scf_checkfile, cancel_outputs=False)
        mc = mcscf.CASCI(mf, 2, 2)
        mc.kernel()
        wf = pyqmc.slater.Slater(mol, mf, mc, tol=0.1)

    To use saved results, attributes of CASCI/CASSCF objects need to be saved

    .. code-block:: python

        cell, mf = pyq.recover_pyscf(scf_checkfile, cancel_outputs=False)

        mc = mcscf.CASCI(mf, 2, 2)
        mc.kernel()
        with h5py.File(casci_checkfile, "a") as f:
            f.create_group("ci")
            f["ci/nelecas"] = list(mc.nelecas)
            f["ci/ci"] = mc.ci
            f["ci/ncas"] = mc.ncas
            f["ci/mo_coeff"] = mc.mo_coeff

        mc = mcscf.CASSCF(mf, 2, 2)
        mc.chkfile = casscf_checkfile # only CASSCF saves results
        mc.kernel()
        with h5py.File(casscf_checkfile, "a") as f:
            f["mcscf/nelecas"] = list(mc.nelecas)
            f["mcscf/ci"] = mc.ci

    Note that when using CASCI/CASSCF, the ``mc`` object needs to have these four attributes:
        * ``nelecas``: list of 2 ints
        * ``ci``: :math:`(N_{\rm det}, N_{\rm det})` matrix of ci coefficients
        * ``ncas``: int
        * ``mo_coeff``: :math:`(N_{\rm AO}, N_{\rm AO})` array

    Several states at once

    Passing ``states``, a list of determinant lists, makes a multi-wf object (see
    :mod:`pyqmc.wf.concatenatewf`) with one state per list. The orbitals are
    evaluated once for all states, and a spin determinant shared by several
    states is computed once. For a Jastrow-CI basis of single determinants:

    .. code-block:: python

        states = determinant_tools.one_state_per_determinant(determinants)
        wf = MultiplyWF(Slater(mol, mf, states=states), jastrow)

    ``det_coeff`` holds the coefficients of all states, concatenated in order, and
    ``log_norm`` has one entry per state. ``pgradient`` is not yet available for
    several states.
    """

    def __init__(
        self,
        mol,
        mf,
        mc=None,
        tol=None,
        twist=0,
        determinants=None,
        eval_gto_precision=None,
        evaluate_orbitals_with="pyscf",
        states=None,
    ):
        """
        For molecules, determinants should be a list of tuples, for example
        [ (1.0, [0,1],[0,1]),
          (-0.2, [0,2],[0,2]) ]
        would be a two-determinant wave function with a doubles excitation in the second one.

        For solids, each spin gets an extra k-point index. So for example,
        [ (1.0, [[0,1]],[[0,1]]),
          (-0.2, [[0,2]],[[0,2]]) ]
        for a gammma-point only calculation.

               

        determinants overrides any information in mc, if passed.

        states is a list of determinant lists in the same format, one list per state;
        it makes this a multi-wf object. Pass determinants or states, not both.
        """
        self.tol = -1 if tol is None else tol
        orbital_tol = self.tol
        self._det_state = None
        if states is not None:
            if determinants is not None:
                raise ValueError("pass determinants or states, not both")
            determinants, self._det_state = determinant_tools.flatten_states(states, self.tol)
            # index of the first determinant of each state
            self._state_starts = np.searchsorted(self._det_state, np.arange(len(states)))
            orbital_tol = -1  # flatten_states has applied tol
            self.nwf = len(states)
        self._mol = mol
        if hasattr(mc, "nelecas"):
            # In case nelecas overrode the information from the molecule object.
            ncore = mc.ncore
            if not hasattr(ncore, "__len__"):
                ncore = [ncore, ncore]
            self._nelec = (mc.nelecas[0] + ncore[0], mc.nelecas[1] + ncore[1])
        else:
            self._nelec = mol.nelec

        self.eval_gto_precision = eval_gto_precision
        self.myparameters = {}
        (
            self.myparameters["det_coeff"],
            self._det_occup,
            self._det_map,
            self.orbitals,
        ) = pyqmc.pyscftools.orbital_evaluator_from_pyscf(
            mol,
            mf,
            mc,
            twist=twist,
            determinants=determinants,
            tol=orbital_tol,
            eval_gto_precision=self.eval_gto_precision,
            evaluate_orbitals_with=evaluate_orbitals_with,
        )

        self.myparameters[NORM_KEY] = new_norm_parameter()  # see pyqmc.wf.norm
        if self._multi:
            self.myparameters[NORM_KEY] = np.zeros(self.nwf)
        self.parameters = JoinParameters([self.myparameters, self.orbitals.parameters])

        iscomplex = self.orbitals.mo_dtype == complex or bool(
            sum(map(np.iscomplexobj, self.parameters.values()))
        )
        self.dtype = complex if iscomplex else float
        self.get_phase = get_complex_phase if iscomplex else np.sign

        if mol.cart:
            self._gtoval = "GTOval_cart"
            self._gtoval_deriv1 = "GTOval_cart_deriv1"
            self._gtoval_deriv2 = "GTOval_cart_deriv2"
        else:
            self._gtoval = "GTOval_sph"
            self._gtoval_deriv1 = "GTOval_sph_deriv1"
            self._gtoval_deriv2 = "GTOval_sph_deriv2"

        self._det_array = None
        # Electrons per AO evaluation in recompute(); None evaluates a whole spin at once.
        # Blocks of 8 keep the peak memory at that of one electron at a time with no measurable
        # extra time (216 electrons, 27 k-points); small systems use one block per spin.
        self._ao_block = 8

    @property
    def _multi(self):
        """Whether this Slater holds several states (constructed with states=)."""
        return self._det_state is not None

    def _sum_states(self, terms):
        """Sum terms (..., ndet) over the determinants of each state: (nstates, ...)."""
        return determinant_tools.sum_states(terms, self._state_starts)

    def _public(self, x):
        """Internal results carry a leading state axis; a single-state Slater drops it."""
        return x if self._multi else x[0]

    def log_norm(self):
        if not self._multi:
            return super().log_norm()
        return np.array(self.parameters[NORM_KEY], dtype=float)

    def set_log_norm(self, log_norm):
        """Divide the wave function by exp(log_norm); for several states, (nwf,) values."""
        if not self._multi:
            return super().set_log_norm(log_norm)
        log_norm = np.array(log_norm, dtype=float)
        if log_norm.shape != (self.nwf,):
            raise ValueError(f"expected {self.nwf} values, got shape {log_norm.shape}")
        self.parameters[NORM_KEY] = log_norm

    def _mo_values(self, configs, s):
        """MO values (nconf, nelec_s, nmo) of the electrons of spin s, evaluating the AOs of
        self._ao_block electrons at a time to bound the memory."""
        nconf = configs.configs.shape[0]
        electrons = np.arange(self._nelec[0] * s, self._nelec[0] + self._nelec[1] * s)
        block = len(electrons) if self._ao_block is None else self._ao_block
        starts = range(0, len(electrons), block) if len(electrons) > 0 else [0]
        mo = None
        for start in starts:
            es = electrons[start : start + block]
            ao = self.orbitals.aos(self._gtoval, configs.select_electrons(es))
            # (n_k, npts, n_ao); explicit shape so that a block with no electrons also works
            ao = ao.reshape(ao.shape[0], nconf, len(es), ao.shape[-1])
            mo_block = self.orbitals.mos(ao, s)
            del ao
            if block >= len(electrons):
                return mo_block
            if mo is None:
                mo = np.empty((nconf, len(electrons), mo_block.shape[-1]), dtype=mo_block.dtype)
            mo[:, start : start + block] = mo_block
        return mo

    def recompute(self, configs):
        """This computes the value from scratch. Returns the logarithm of the wave function as
        (phase,logdet). If the wf is real, phase will be +/- 1."""

        nconf, nelec, ndim = configs.configs.shape
        # Keep the electron positions, not the AO values: pgradient() recomputes the AOs from
        # them, which costs far less memory, (nconf, nelec, 3) instead of (n_k, nconf, nelec, n_ao).
        self._configs = configs.copy()
        self._dets = []
        self._inverse = []
        for s in [0, 1]:
            mo = self._mo_values(configs, s)
            mo_vals = np.swapaxes(mo[:, :, self._det_occup[s]], 1, 2)
            del mo  # only the occupied columns are needed from here on
            assert mo_vals.shape[-2] == mo_vals.shape[-1], f"disagreement between number of electrons and number of orbitals: {mo_vals.shape[-2]} electrons and {mo_vals.shape[-1]} orbitals"
            self._dets.append(
                np.asarray(np.linalg.slogdet(mo_vals))
            )  # Spin, (sign, val), nconf, [ndet_up, ndet_dn]

            is_zero = np.sum(np.abs(self._dets[s][0]) < 1e-16)
            compute = np.isfinite(self._dets[s][1])
            if is_zero > 0:
                warnings.warn(
                    f"A wave function is zero. Found this proportion: {is_zero / nconf}"
                )
                # print(configs.configs[])
                print(f"zero {is_zero / np.prod(compute.shape)}")
            if np.all(compute):
                # The usual case: invert in one call, with no buffer and no masked copies.
                self._inverse.append(np.linalg.inv(mo_vals))
            else:
                # Leave the inverse zero for determinants that are zero.
                self._inverse.append(np.zeros(mo_vals.shape, dtype=mo_vals.dtype))
                for d in range(compute.shape[1]):
                    self._inverse[s][compute[:, d], d, :, :] = np.linalg.inv(
                        mo_vals[compute[:, d], d, :, :]
                    )
            del mo_vals  # otherwise it stays alive through the next spin
            # spin, Nconf, [ndet_up, ndet_dn], nelec, nelec
        self._det_array = None
        return self.value()

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        """Update any internals given that electron e moved to epos. mask is a Boolean array
        which allows us to update only certain walkers"""

        s = int(e >= self._nelec[0])
        if mask is None:
            mask = np.ones(epos.configs.shape[0], dtype=bool)
        is_zero = np.isinf(self._dets[s][1]).any()
        if is_zero:
            warnings.warn(
                "Found a zero in the wave function. Recomputing everything. This should not happen often."
            )
            self.recompute(configs)
            return

        eeff = e - s * self._nelec[0]
        self._configs.move(e, epos, mask)
        if saved_values is None:
            ao = self.orbitals.aos(self._gtoval, epos, mask)
            mo = self.orbitals.mos(ao, s)
        else:
            ao, mo = saved_values
            mo = mo[mask]
        mo_vals = mo[:, self._det_occup[s]]
        det_ratio, self._inverse[s][mask, :, :, :] = sherman_morrison_ms(
            eeff, self._inverse[s][mask, :, :, :], mo_vals
        )
        self._dets[s][0, mask, :] *= self.get_phase(det_ratio)
        self._dets[s][1, mask, :] += np.log(np.abs(det_ratio))
        self._det_array = None

    def value(self):
        """Return logarithm of the wave function as noted in recompute(), divided by
        exp(log_norm); see pyqmc.wf.norm"""
        sign, logval = self._unnormalized_value()
        logval = logval - np.asarray(self.parameters[NORM_KEY])[:, np.newaxis]
        return self._public(sign), self._public(logval)

    def _unnormalized_value(self):
        """(phase, log value), each (nstates, nconf); nstates is 1 for a single state."""
        updets = self._dets[0][:, :, self._det_map[0]]
        dndets = self._dets[1][:, :, self._det_map[1]]
        if self._multi:
            return determinant_tools.compute_value(
                updets, dndets, self.parameters["det_coeff"], self._state_starts
            )
        sign, logval = determinant_tools.compute_value(
            updets, dndets, self.parameters["det_coeff"]
        )
        return sign[np.newaxis], logval[np.newaxis]

    def _testrow(self, e, vec, mask=None, spin=None):
        """vec is a nconfig,nmo vector which replaces row e.

        :returns: ratios with a leading state axis, (nstates, nconfig, ...)"""
        s = int(e >= self._nelec[0]) if spin is None else spin
        eeff = e - s * self._nelec[0]
        inv_col = (
            self._inverse[s][..., eeff]
            if mask is None
            else self._inverse[s][mask][..., eeff]
        )
        if len(self.parameters["det_coeff"]) == 1:
            if inv_col.ndim == 3:
                if vec.ndim == 3:
                    if inv_col.shape[-1] == 1:
                        return vec[:, 0, 0] * inv_col[:, 0, 0]
                    return (vec[:, 0, :] * inv_col[:, 0, :]).sum(axis=-1)
                return (vec[..., 0, :] * inv_col[:, np.newaxis, 0, :]).sum(axis=-1)
            if vec.ndim == 3:
                return np.einsum("ij,ijk->ik", vec[:, 0, :], inv_col[:, 0, :, :])

        if mask is None:
            mask = [True] * vec.shape[0]
        ratios = np.einsum("i...dj,idj...->i...d", vec, inv_col)

        upref = np.amax(self._dets[0][1]).real
        dnref = np.amax(self._dets[1][1]).real

        det_array = (
            self._dets[0][0, mask][:, self._det_map[0]]
            * self._dets[1][0, mask][:, self._det_map[1]]
            * np.exp(
                self._dets[0][1, mask][:, self._det_map[0]]
                + self._dets[1][1, mask][:, self._det_map[1]]
                - upref
                - dnref
            )
        ).T
        if self._multi:
            weighted = self.parameters["det_coeff"] * det_array.T  # (nconfig, ndet)
            extra = (1,) * (ratios.ndim - 2)
            numer = self._sum_states(ratios[..., self._det_map[s]] * weighted.reshape(weighted.shape[:1] + extra + weighted.shape[1:]))
            denom = self._sum_states(weighted)
            return numer / denom.reshape(denom.shape + extra)
        numer = np.einsum(
            "i...d,d,di->i...",
            ratios[..., self._det_map[s]],
            self.parameters["det_coeff"],
            det_array,
        )
        denom = np.einsum(
            "d,di->i...",
            self.parameters["det_coeff"],
            det_array,
        )

        if len(numer.shape) == 2:
            denom = denom[:, np.newaxis]
        return (numer / denom)[np.newaxis]

    def _det_array_cached(self):
        """The determinant prefactor used by _testrowderiv.

        It depends only on self._dets and self._det_map, so it is invariant
        across the many _testrowderiv calls between two updates of the
        internals. Recomputing it per call costs about half the time spent in
        _testrowderiv; cache it and invalidate wherever self._dets changes.
        """
        if self._det_array is None:
            upref = np.amax(self._dets[0][1]).real
            dnref = np.amax(self._dets[1][1]).real
            self._det_array = (
                self._dets[0][0, :, self._det_map[0]]
                * self._dets[1][0, :, self._det_map[1]]
                * np.exp(
                    self._dets[0][1, :, self._det_map[0]]
                    + self._dets[1][1, :, self._det_map[1]]
                    - upref
                    - dnref
                )
            )
        return self._det_array

    def _testrowderiv(self, e, vec, spin=None):
        """vec is a nconfig,nmo vector which replaces row e.

        :returns: ratios with a leading state axis, (nstates, ncomponents, nconfig, ...)"""
        s = int(e >= self._nelec[0]) if spin is None else spin
        inv_col = self._inverse[s][..., e - s * self._nelec[0]]

        if len(self.parameters["det_coeff"]) == 1:
            if vec.ndim == 4:
                if inv_col.shape[-1] == 1:
                    return vec[:, :, 0, 0] * inv_col[:, 0, 0]
                return (vec[:, :, 0, :] * inv_col[:, 0, :]).sum(axis=-1)
            return (vec[..., 0, :] * inv_col[np.newaxis, :, np.newaxis, 0, :]).sum(axis=-1)

        ratios = np.einsum("ei...dj,idj...->ei...d", vec, inv_col)

        det_array = self._det_array_cached()
        if self._multi:
            weighted = self.parameters["det_coeff"] * det_array.T  # (nconfig, ndet)
            extra = (1,) * (ratios.ndim - 3)
            numer = self._sum_states(ratios[..., self._det_map[s]] * weighted.reshape((1,) + weighted.shape[:1] + extra + weighted.shape[1:]))
            denom = self._sum_states(weighted)[:, np.newaxis]
            return numer / denom.reshape(denom.shape + extra)
        numer = np.einsum(
            "ei...d,d,di->ei...",
            ratios[..., self._det_map[s]],
            self.parameters["det_coeff"],
            det_array,
        )
        denom = np.einsum(
            "d,di->i...",
            self.parameters["det_coeff"],
            det_array,
        )
        # curr_val = self.value()

        if len(numer.shape) == 3:
            denom = denom[np.newaxis, :, np.newaxis]
        return (numer / denom)[np.newaxis]

    def _testcol(self, det, i, s, vec):
        """vec is a nconfig,nmo vector which replaces column i
        of spin s in determinant det"""

        return np.einsum(
            "ij...,ij->i...", vec, self._inverse[s][:, det, i, :], optimize="greedy"
        )

    def gradient(self, e, epos):
        """Compute the gradient of the log wave function
        Note that this can be called even if the internals have not been updated for electron e,
        if epos differs from the current position of electron e."""
        s = int(e >= self._nelec[0])
        aograd = self.orbitals.aos(self._gtoval_deriv1, epos)
        mograd = self.orbitals.mos(aograd, s)

        mograd_vals = mograd[:, :, self._det_occup[s]]

        ratios = self._testrowderiv(e, mograd_vals)
        return self._public(ratios[:, 1:] / ratios[:, :1])

    def gradient_value(self, e, epos):
        """Compute the gradient of the log wave function
        Note that this can be called even if the internals have not been updated for electron e,
        if epos differs from the current position of electron e."""
        s = int(e >= self._nelec[0])
        aograd = self.orbitals.aos(self._gtoval_deriv1, epos)
        mograd = self.orbitals.mos(aograd, s)

        mograd_vals = mograd[:, :, self._det_occup[s]]

        ratios = self._testrowderiv(e, mograd_vals)
        derivatives = ratios[:, 1:] / ratios[:, :1]
        derivatives[~np.isfinite(derivatives)] = 0.0
        values = ratios[:, 0]
        values[~np.isfinite(values)] = 1.0
        return self._public(derivatives), self._public(values), (aograd[:, 0], mograd[0])

    def gradient_laplacian(self, e, epos):
        s = int(e >= self._nelec[0])
        ao = self.orbitals.aos(self._gtoval_deriv2, epos)
        mo = self.orbitals.mos(ao, s)
        mo_vals = mo[:, :, self._det_occup[s]]
        ratios = self._testrowderiv(e, mo_vals)
        ratios = ratios / ratios[:, :1]
        return self._public(ratios[:, 1:-1]), self._public(ratios[:, -1])

    def testvalue(self, e, epos, mask=None):
        """
        :parameter int e: fixed electron index
        :parameter epos: positions (nconfig[, naip], 3) for electron e
        :type epos: Electron object
        :parameter ndarray mask: boolean array-like to select the configs to evaluate.
        :return ratio: `newPsi/currentPsi`, ratio between the current wave function and the wave function if electron e's position is replaced by epos
        :rtype ratio: ndarray (nconfig[, naip])
        """
        s = int(e >= self._nelec[0])
        ao = self.orbitals.aos(self._gtoval, epos, mask)
        mo = self.orbitals.mos(ao, s)
        mo_vals = mo[..., self._det_occup[s]]
        if len(epos.configs.shape) > 2:
            mo_vals = mo_vals.reshape(
                -1, epos.configs.shape[1], mo_vals.shape[1], mo_vals.shape[2]
            )
        return self._public(self._testrow(e, mo_vals, mask)), (ao, mo)

    def testvalue_many(self, e, epos, mask=None):
        """return the ratio between the current wave function and the wave function if
        electron e's position is replaced by epos for each electron"""
        s = (e >= self._nelec[0]).astype(int)
        ao = self.orbitals.aos(self._gtoval, epos, mask)
        nstates = self.nwf if self._multi else 1
        ratios = np.zeros((nstates, epos.configs.shape[0], e.shape[0]), dtype=self.dtype)
        for spin in [0, 1]:
            ind = s == spin
            mo = self.orbitals.mos(ao, spin)
            mo_vals = mo[..., self._det_occup[spin]]
            ratios[:, :, ind] = self._testrow(e[ind], mo_vals, mask, spin=spin)

        return self._public(ratios)

    def pgradient(self, keys=None):
        r"""Compute the parameter gradient of Psi.
        Returns :math:`\partial_p \Psi/\Psi` as a dictionary of numpy arrays,
        which correspond to the parameter dictionary.

        The wave function is given by ci Di, with an implicit sum

        We have two sets of parameters:

        Determinant coefficients:
        di psi/psi = Dui Ddi/psi

        Orbital coefficients:
        dj psi/psi = ci dj (Dui Ddi)/psi

        Let's suppose that j corresponds to an up orbital coefficient. Then
        dj (Dui Ddi) = (dj Dui)/Dui Dui Ddi/psi = (dj Dui)/Dui di psi/psi
        where di psi/psi is the derivative defined above.

        :parameter keys: the parameter names whose gradients are needed, or None for all. The
            orbital-coefficient derivatives, which require evaluating the AOs of every electron,
            are computed only if requested.
        """
        if self._multi:
            raise NotImplementedError("pgradient is not defined for a Slater with several states yet")
        d = {}

        # Det coeff
        curr_val = [x[0] for x in self._unnormalized_value()]
        nonzero = curr_val[0] != 0.0

        # dets[spin][ (phase,log), configuration, determinant]
        dets = (
            self._dets[0][:, :, self._det_map[0]],
            self._dets[1][:, :, self._det_map[1]],
        )

        d["det_coeff"] = np.zeros(dets[0].shape[1:], dtype=dets[0].dtype)
        d["det_coeff"][nonzero, :] = (
            dets[0][0, nonzero, :]
            * dets[1][0, nonzero, :]
            * np.exp(
                dets[0][1, nonzero, :]
                + dets[1][1, nonzero, :]
                - np.array(curr_val[1][nonzero, np.newaxis])
            )
            / np.array(curr_val[0][nonzero, np.newaxis])
        )

        orbital_keys = ["mo_coeff_alpha", "mo_coeff_beta"]
        if keys is not None:
            keys = set(keys)
            orbital_keys = [k for k in orbital_keys if k in keys]
        if len(orbital_keys) == 0:
            return {k: v for k, v in d.items() if np.prod(v.shape) > 0}

        nconf = self._configs.configs.shape[0]
        for s, parm in zip([0, 1], ["mo_coeff_alpha", "mo_coeff_beta"]):
            if parm not in orbital_keys:
                continue
            electrons = np.arange(s * self._nelec[0], self._nelec[s] + s * self._nelec[0])
            ao = self.orbitals.aos(self._gtoval, self._configs.select_electrons(electrons))
            # (n_k, npts, n_ao); explicit shape so that a spin with no electrons also works
            ao = ao.reshape(ao.shape[0], nconf, len(electrons), ao.shape[-1])

            split, aos = self.orbitals.pgradient(ao, s)
            mos = np.split(np.arange(split[-1]), split.astype(int))
            # Compute dj Diu/Diu
            nao = aos[0].shape[-1]
            nconf = aos[0].shape[0]
            nmo = int(split[-1])
            deriv = np.zeros(
                (len(self._det_occup[s]), nconf, nao, nmo), dtype=curr_val[0].dtype
            )
            for det, occ in enumerate(self._det_occup[s]):
                for ao, mo in zip(aos, mos):
                    for i in mo:
                        if i in occ:
                            col = occ.index(i)
                            deriv[det, :, :, i] = self._testcol(det, col, s, ao)

            # now we reduce over determinants
            d[parm] = np.zeros(deriv.shape[1:], dtype=curr_val[0].dtype)
            for di, coeff in enumerate(self.parameters["det_coeff"]):
                whichdet = self._det_map[s][di]
                d[parm] += (
                    deriv[whichdet]
                    * coeff
                    * d["det_coeff"][:, di, np.newaxis, np.newaxis]
                )

        for k, v in d.items():
            d[k] = v

        for k in list(d.keys()):
            if np.prod(d[k].shape) == 0:
                del d[k]
        return d
