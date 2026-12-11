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


def _norm3(d):
    dx = d[..., 0]
    dy = d[..., 1]
    dz = d[..., 2]
    return np.sqrt(dx * dx + dy * dy + dz * dz)
import pyqmc.wf.func3d as func3d
from pyqmc.wf.norm import NORM_KEY, SettableNorm, new_norm_parameter


def _common_rcut(basis):
    """The cutoff shared by the functions of a basis; an empty basis has none."""
    return basis[0].parameters["rcut"] if len(basis) > 0 else np.inf


class JastrowSpin(SettableNorm):
    r"""
    1 body and 2 body jastrow factor

            The Jastrow form is :math:`e^{U(R)}`, where

        .. math::  U(R) = \sum_{I, i, k} c^{a}_{Ik\sigma(i)} a_{k}(r_{Ii}) + \sum_{i,j,l} c^{b}_{l\sigma(i)\sigma(j)} b_{l}(r_{ij})


    """

    def __init__(self, mol, a_basis, b_basis):
        r"""
        Args:

        mol : a pyscf molecule object

        a_basis : list of func3d objects that comprise the electron-ion basis (may be empty)

        b_basis : list of func3d objects that comprise the electron-electron basis (may be empty)

        """
        self.a_basis = func3d.CutoffFunc3dEvaluator(a_basis, _common_rcut(a_basis))
        self.b_basis = func3d.CutoffFunc3dEvaluator(b_basis, _common_rcut(b_basis))
        self.parameters = {}
        self._nelec = np.sum(mol.nelec)
        self._mol = mol
        self.atom_coords = mol.atom_coords()[np.newaxis]
        self.parameters["bcoeff"] = np.zeros((len(b_basis), 3))
        self.parameters["acoeff"] = np.zeros((self._mol.natm, len(a_basis), 2))
        self.parameters[NORM_KEY] = new_norm_parameter()  # see pyqmc.wf.norm
        self.dtype = float

    def recompute(self, configs):
        r"""

        _avalues is the array for current configurations :math:`A_{Iks} = \sum_s a_{k}(r_{Is})` where :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums.
        _bvalues is the array for current configurations :math:`B_{ls} = \sum_s b_{l}(r_{s})` where :math:`s` indexes over :math:`\uparrow\uparrow` (:math:`\alpha_1 < \alpha_2`), :math:`\uparrow\downarrow` (:math:`\alpha, \beta`), and :math:`\downarrow\downarrow` (:math:`\beta_1 < \beta_2`)  sums.

        the partial sums store values before summing over electrons
        _a_partial is the array :math:`A^p_{eIk} = a_k(r_{Ie}`, where :math:`e` is any electron
        _b_partial is the array :math:`B^p_{els} = \sum_s b_l(r_{es}`, where :math:`e` is any electron, :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums, not including :math:`e`.
        """
        self._configscurrent = configs.copy()
        nconf, nelec = configs.configs.shape[:2]
        nexpand = len(self.b_basis)
        aexpand = len(self.a_basis)
        self._bvalues = np.zeros((nconf, nexpand, 3))
        self._avalues = np.zeros((nconf, self._mol.natm, aexpand, 2))
        self._a_partial = np.zeros((nelec, nconf, self._mol.natm, aexpand))
        self._b_partial = np.zeros((nelec, nconf, nexpand, 2))
        notmask = np.ones(nconf, dtype=bool)
        for e in range(nelec):
            epos = configs.electron(e)
            self._a_partial[e] = self._a_update(e, epos, notmask)
            self._b_partial[e], _ = self._b_update(e, epos, notmask)

        # electron-electron distances
        nup = self._mol.nelec[0]
        d_upup, ij = configs.dist.dist_matrix(configs.configs[:, :nup])
        d_updown = configs.dist.pairwise(
            configs.configs[:, :nup], configs.configs[:, nup:]
        ).reshape(nconf, -1, 3)
        d_downdown, ij = configs.dist.dist_matrix(configs.configs[:, nup:])

        # Update bvalues according to spin case
        for j, d in enumerate([d_upup, d_updown, d_downdown]):
            d = np.asarray(d)
            r = _norm3(d)
            self._bvalues[:, :, j] = np.sum(self.b_basis.value(d, r), axis=1)

        # electron-ion distances
        di = np.zeros((nelec, nconf, self._mol.natm, 3))
        for e in range(nelec):
            di[e] = np.asarray(
                configs.dist.dist_i(self.atom_coords, configs.configs[:, e, :])
            )
        ri = np.linalg.norm(di, axis=-1)

        # Update avalues according to spin case
        avals = self.a_basis.value(di, ri)
        self._avalues[:, :, :, 0] = np.sum(avals[:nup], axis=0)
        self._avalues[:, :, :, 1] = np.sum(avals[nup:], axis=0)

        return self.value()

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        r"""Update a and b sums.
        _avalues is the array for current configurations
        :math:`A_{Iks} = \sum_s a_{k}(r_{Is})`
        where :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums.
        _bvalues is the array for current configurations :math:`B_{ls} = \sum_s b_{l}(r_{s})`
        where :math:`s` indexes over :math:`\uparrow\uparrow` (:math:`\alpha_1 < \alpha_2`),
        :math:`\uparrow\downarrow` (:math:`\alpha, \beta`), and :math:`\downarrow\downarrow` (:math:`\beta_1 < \beta_2`)
        sums.
        The update for _avalues and _b_values from moving one electron only requires computing the new sum for
        that electron. The sums for the electron in the current configuration are stored in _a_partial and _b_partial
        """
        if mask is None:
            mask = [True] * self._configscurrent.configs.shape[0]
        edown = int(e >= self._mol.nelec[0])
        if saved_values is None:
            aupdate = self._a_update(e, epos, mask)
            bupdate, bvals = self._b_update(e, epos, mask)
        else:
            aupdate, bupdate, bvals = [s[mask] for s in saved_values]
        self._avalues[mask, :, :, edown] += aupdate - self._a_partial[e, mask]
        self._bvalues[mask, :, edown : edown + 2] += bupdate - self._b_partial[e, mask]
        self._a_partial[e, mask] = aupdate
        self._update_b_partial(e, epos, mask, bvals, bupdate)
        self._configscurrent.move(e, epos, mask)

    def _a_update(self, e, epos, mask):
        r"""
          Calculate a (e-ion) partial sum for electron e
        _a_partial_e is the array :math:`A^p_{iIk} = a_k(r^i_{Ie}` with e fixed
        i is the configuration index

        :parameter int e: fixed electron index
        :parameter epos: positions (nconfig,[ naip,] 3) for electron e
        :type epos: Electron object
        :parameter ndarray mask: boolean array-like to select the configs to evaluate.
        :return a_partial_e: partial electron-ion sum for electron e. Only returns values for configs where mask==True.
        :rtype a_partial_e: ndarray (sum(mask),[ naip,] 3)
        """
        if len(epos.configs.shape) == 2:
            d = np.asarray(epos.dist.dist_i(self.atom_coords, epos.configs[mask]))
        else:
            d = np.asarray(epos.dist.pairwise(self.atom_coords, epos.configs[mask]))
            d = np.moveaxis(d, 2, 0)
        r = _norm3(d)
        a_partial_e = self.a_basis.value(d, r)
        return a_partial_e

    def _b_update(self, e, epos, mask):
        r"""
          Calculate b (e-e) partial sums for electron e
        _b_partial_e is the array :math:`B^p_{ils} = \sum_s b_l(r^i_{es}`, with e fixed; :math:`s` indexes over
        :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums, not including electron e.
          :math:`i` is the configuration index.
        :parameter int e: fixed electron index
        :parameter epos: positions (nconfig,[ naip,] 3) for electron e
        :type epos: Electron object
        :parameter ndarray mask: boolean array-like to select the configs to evaluate.
        :return b_partial_e: partial electron-electron sum for electron e. Only returns values for configs
        where mask==True.
        :rtype b_partial_e: ndarray (sum(mask),[ naip,] 3)
        """
        nup = self._mol.nelec[0]
        sep = nup - int(e < nup)
        not_e = np.arange(self._nelec) != e
        current = self._configscurrent.configs[mask][:, not_e]
        if len(epos.configs.shape) == 2:
            d = np.asarray(epos.dist.dist_i(current, epos.configs[mask]))
        else:
            d = np.asarray(epos.dist.pairwise(current, epos.configs[mask]))
            d = np.moveaxis(d, 2, 0)
        r = _norm3(d)
        b_partial_e = np.zeros((*r.shape[:-1], *self._b_partial.shape[2:]))

        bvals = self.b_basis.value(d, r)
        b_partial_e[..., 0] = bvals[..., :sep, :].sum(axis=-2)
        b_partial_e[..., 1] = bvals[..., sep:, :].sum(axis=-2)

        return b_partial_e, bvals

    def _b_update_many(self, e, epos, mask, spin):
        r"""
        Compute the update to b for each electron moving to epos.

          Calculate b (e-e) partial sums for electron e
        _b_partial_e is the array :math:`B^p_{ils} = \sum_s b_l(r^i_{es}`, with e fixed; :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums, not including electron e.
          :math:`i` is the configuration index.
          Args:
              e: fixed electron index
              epos: configs object for electron e
              mask: mask over configs axis, only return values for configs where mask==True. b_partial_e might have a smaller configs axis than epos, _configscurrent, and _b_partial because of the mask.
        """
        nup = self._mol.nelec[0]
        d = np.asarray(
            epos.dist.dist_i(self._configscurrent.configs[mask], epos.configs[mask])
        )
        r = _norm3(d)
        b_partial_e = np.zeros(
            (e.shape[0], *r.shape[:-1], *self._b_partial.shape[2:])
        )

        bval = self.b_basis.value(d, r)
        b_partial_e[..., 0] = bval[..., :nup, :].sum(axis=-2)
        b_partial_e[..., 1] = bval[..., nup:, :].sum(axis=-2)
        b_partial_e[..., spin] -= np.moveaxis(bval[..., e, :], -2, 0)

        return b_partial_e

    def _get_not_e(self, e, nelec):
        cache = getattr(self, "_not_e_cache", None)
        if cache is None or len(cache) != nelec:
            cache = [np.arange(nelec) != i for i in range(nelec)]
            self._not_e_cache = cache
        return cache[e]

    def _update_b_partial(self, e, epos, mask, savedbvals, bupdate=None):
        r"""
          Calculate b (e-e) partial sum contributions from electron e
        _b_partial_e is the array :math:`B^p_{ils} = \sum_s b_l(r^i_{es}`, with e fixed; :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums, not including electron e.
          Since :math:`B^p_{ils}` is summed over other electrons, moving electron e will affect other partial sums. This function updates all the necessary partial sums instead of just evaluating the one for electron e.
          :math:`i` is the configuration index.
          Args:
              e: fixed electron index
              epos: configs object for electron e
              mask: mask over configs axis, only return values for configs where mask==True. b_partial_e might have a smaller configs axis than epos, _configscurrent, and _b_partial because of the mask.
        """
        nup = self._mol.nelec[0]
        not_e = self._get_not_e(e, self._nelec)
        edown = int(e >= nup)
        cur_masked = self._configscurrent.configs[mask]
        dold = epos.dist.dist_i(cur_masked[:, not_e], cur_masked[:, e])
        rold = _norm3(dold)
        eind, mind = np.ix_(not_e, mask)

        oldbvals = self.b_basis.value(dold, rold)
        bdiff = savedbvals - oldbvals
        self._b_partial[eind, mind, :, edown] += np.moveaxis(bdiff, 1, 0)
        if bupdate is not None:
            self._b_partial[e, mask] = bupdate
        else:
            sep = nup - int(e < nup)
            self._b_partial[e, mask, :, 0] = savedbvals[..., :sep, :].sum(axis=-2)
            self._b_partial[e, mask, :, 1] = savedbvals[..., sep:, :].sum(axis=-2)

    def value(self):
        """Compute the current log value of the wavefunction, divided by exp(log_norm);
        see pyqmc.wf.norm"""
        u = np.sum(self._bvalues * self.parameters["bcoeff"], axis=(2, 1))
        u += np.einsum("ijkl,jkl->i", self._avalues, self.parameters["acoeff"])
        return (np.ones(len(u)), u - self.parameters[NORM_KEY][0])

    def gradient(self, e, epos):
        r"""We compute the gradient for electron e as
        :math:`\nabla_e \ln \Psi_J = \sum_l c_l \left(\sum_{j > e} \nabla_e b_l(r_{ej}) + \sum_{i < e} \nabla_e b_l(r_{ie})\right)`
        So we need to compute the gradient of the b's for these indices.
        Note that we need to compute distances between electron position given and the current electron distances.
        We will need this for laplacian() as well"""
        nconf, nelec = self._configscurrent.configs.shape[:2]
        nup = self._mol.nelec[0]

        not_e = self._get_not_e(e, nelec)
        dnew = np.asarray(
            epos.dist.dist_i(self._configscurrent.configs[:, not_e], epos.configs)
        )
        dinew = np.asarray(epos.dist.dist_i(self.atom_coords, epos.configs))
        rnew = _norm3(dnew)
        rinew = _norm3(dinew)

        eup = int(e < nup)
        edown = int(e >= nup)
        sep = nup - eup

        bgrad = self.b_basis.gradient(dnew, rnew)  # (configs, electrons, basis, xyz)
        bcoeff = self.parameters["bcoeff"]
        grad_c = (
            np.matmul(bcoeff[:, edown], bgrad[:, :sep].sum(axis=1))
            + np.matmul(bcoeff[:, 1 + edown], bgrad[:, sep:].sum(axis=1))
        )

        agrad = self.a_basis.gradient(dinew, rinew)  # (configs, atoms, basis, xyz)
        acoeff = self.parameters["acoeff"][:, :, edown]
        grad_c += np.matmul(acoeff.ravel(), agrad.reshape(nconf, -1, 3))

        return grad_c.T

    def gradient_value(self, e, epos):
        r""""""
        nconf, nelec = self._configscurrent.configs.shape[:2]
        nup = self._mol.nelec[0]

        not_e = self._get_not_e(e, nelec)
        dnew = np.asarray(
            epos.dist.dist_i(self._configscurrent.configs[:, not_e], epos.configs)
        )
        dinew = np.asarray(epos.dist.dist_i(self.atom_coords, epos.configs))
        rnew = _norm3(dnew)
        rinew = _norm3(dinew)

        eup = int(e < nup)
        edown = int(e >= nup)
        sep = nup - eup

        b_partial_e = np.empty((*rnew.shape[:-1], *self._b_partial.shape[2:]))
        bgrad, bval = self.b_basis.gradient_value(
            dnew, rnew
        )  # (configs, electrons, basis, xyz)
        bcoeff = self.parameters["bcoeff"]
        n_other = nelec - 1
        if sep == 0:
            b1 = bgrad[:, 0] if n_other == 1 else bgrad.sum(axis=1)
            grad_c = np.matmul(bcoeff[:, 1 + edown], b1)
            b_partial_e[..., 0] = 0.0
            b_partial_e[..., 1] = bval[:, 0, :] if n_other == 1 else bval.sum(axis=-2)
        elif sep == n_other:
            b0 = bgrad[:, 0] if n_other == 1 else bgrad.sum(axis=1)
            grad_c = np.matmul(bcoeff[:, edown], b0)
            b_partial_e[..., 0] = bval[:, 0, :] if n_other == 1 else bval.sum(axis=-2)
            b_partial_e[..., 1] = 0.0
        else:
            b0 = bgrad[:, 0] if sep == 1 else bgrad[:, :sep].sum(axis=1)
            b1 = bgrad[:, sep] if (n_other - sep) == 1 else bgrad[:, sep:].sum(axis=1)
            grad_c = np.matmul(bcoeff[:, edown], b0) + np.matmul(bcoeff[:, 1 + edown], b1)
            b_partial_e[..., 0] = bval[:, 0, :] if sep == 1 else bval[:, :sep, :].sum(axis=-2)
            b_partial_e[..., 1] = bval[:, sep, :] if (n_other - sep) == 1 else bval[:, sep:, :].sum(axis=-2)

        agrad, a_partial_e = self.a_basis.gradient_value(dinew, rinew)
        acoeff = self.parameters["acoeff"][:, :, edown]
        grad_c += np.matmul(acoeff.ravel(), agrad.reshape(nconf, -1, 3))

        deltaa = a_partial_e - self._a_partial[e]
        a_val = deltaa.reshape(nconf, -1) @ acoeff.ravel()
        deltab = b_partial_e - self._b_partial[e]
        b_val = deltab.reshape(nconf, -1) @ bcoeff[:, edown : edown + 2].ravel()
        val = np.exp(b_val + a_val)
        return grad_c.T, val, (a_partial_e, b_partial_e, bval)

    def gradient_laplacian(self, e, epos):
        """ """
        nconf, nelec = self._configscurrent.configs.shape[:2]
        nup = self._mol.nelec[0]

        not_e = self._get_not_e(e, nelec)
        dnew = np.asarray(
            epos.dist.dist_i(self._configscurrent.configs[:, not_e], epos.configs)
        )
        dinew = np.asarray(epos.dist.dist_i(self.atom_coords, epos.configs))
        rnew = _norm3(dnew)
        rinew = _norm3(dinew)

        eup = int(e < nup)
        edown = int(e >= nup)
        sep = nup - eup

        # a-value component
        agrad, alap = self.a_basis.gradient_laplacian(dinew, rinew)
        acoeff_flat = self.parameters["acoeff"][:, :, edown].ravel()
        grad_c = np.matmul(acoeff_flat, agrad.reshape(nconf, -1, 3))
        lap = alap.reshape(nconf, -1) @ acoeff_flat

        # b-value component
        bgrad, blap = self.b_basis.gradient_laplacian(
            dnew, rnew
        )  # (configs, electrons, basis, xyz)
        bcoeff = self.parameters["bcoeff"]
        bc0 = bcoeff[:, edown]
        bc1 = bcoeff[:, 1 + edown]
        n_other = nelec - 1
        if sep > 0:
            b0 = bgrad[:, 0] if sep == 1 else bgrad[:, :sep].sum(axis=1)
            l0 = blap[:, 0, :, 0] if sep == 1 else blap[:, :sep, :, 0].sum(axis=1)
            grad_c += np.matmul(bc0, b0)
            lap += l0 @ bc0
        if sep < n_other:
            b1 = bgrad[:, sep] if (n_other - sep) == 1 else bgrad[:, sep:].sum(axis=1)
            l1 = blap[:, sep, :, 0] if (n_other - sep) == 1 else blap[:, sep:, :, 0].sum(axis=1)
            grad_c += np.matmul(bc1, b1)
            lap += l1 @ bc1

        grad = grad_c.T
        return grad, lap + (grad * grad).sum(axis=0)

    def testvalue(self, e, epos, mask=None):
        r"""
        Compute the ratio :math:`\Psi_{\rm new}/\Psi_{\rm old}` for moving electron e to epos.
        _avalues is the array for current configurations :math:`A_{Iks} = \sum_s a_{k}(r_{Is})` where :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums.
        _bvalues is the array for current configurations :math:`B_{ls} = \sum_s b_{l}(r_{s})` where :math:`s` indexes over :math:`\uparrow\uparrow` (:math:`\alpha_1 < \alpha_2`), :math:`\uparrow\downarrow` (:math:`\alpha, \beta`), and :math:`\downarrow\downarrow` (:math:`\beta_1 < \beta_2`)  sums.
        The update for _avalues and _b_values from moving one electron only requires computing the new sum for that electron. The sums for the electron in the current configuration are stored in _a_partial and _b_partial.
        deltaa = :math:`a_{k}(r_{Ie})`, indexing (atom, a_basis)
        deltab = :math:`\sum_s b_{l}(r_{se})`, indexing (b_basis, spin s)

        :parameter int e: electron index
        :parameter epos: (nconfig, 3) positions or (nconfig, naip, 3) auxiliary positions for electron e
        :type epos: OpenElectron or PeriodicElectron
        :parameter ndarray mask: boolean array-like to select the walkers to evaluate
        :return: ratio newPsi/oldPsi for moving electron e and arrays of saved internal values
        :rtype: ndarray (nconf,) or (nconf, naip), tuple(ndarray, ndarray, ndarray)
        """
        if mask is None:
            mask = [True] * epos.configs.shape[0]
        edown = int(e >= self._mol.nelec[0])
        aupdate = self._a_update(e, epos, mask)
        deltaa = aupdate - self._a_partial[e][mask]
        a_val = np.einsum(
            "...jk,jk->...", deltaa, self.parameters["acoeff"][..., edown]
        )
        bupdate, savedbvals = self._b_update(e, epos, mask)
        deltab = bupdate - self._b_partial[e][mask]
        b_val = np.einsum(
            "...jk,jk->...", deltab, self.parameters["bcoeff"][:, edown : edown + 2]
        )
        val = np.exp(b_val + a_val)
        if len(val.shape) == 2:
            val = val.T
        return val, (aupdate, bupdate, savedbvals)

    def testvalue_many(self, e, epos, mask=None):
        r"""
        Compute the ratio :math:`\Psi_{\rm new}/\Psi_{\rm old}` for moving electrons in e to epos.

        _avalues is the array for current configurations :math:`A_{Iks} = \sum_s a_{k}(r_{Is})` where :math:`s` indexes over :math:`\uparrow` (:math:`\alpha`) and :math:`\downarrow` (:math:`\beta`) sums.
        _bvalues is the array for current configurations :math:`B_{ls} = \sum_s b_{l}(r_{s})` where :math:`s` indexes over :math:`\uparrow\uparrow` (:math:`\alpha_1 < \alpha_2`), :math:`\uparrow\downarrow` (:math:`\alpha, \beta`), and :math:`\downarrow\downarrow` (:math:`\beta_1 < \beta_2`)  sums.
        The update for _avalues and _b_values from moving one electron only requires computing the new sum for that electron. The sums for the electron in the current configuration are stored in _a_partial and _b_partial.
        deltaa = :math:`a_{k}(r_{Ie})`, indexing (atom, a_basis)
        deltab = :math:`\sum_s b_{l}(r_{se})`, indexing (b_basis, spin s)
        """
        s = (e >= self._mol.nelec[0]).astype(int)
        if mask is None:
            mask = [True] * epos.configs.shape[0]

        ratios = np.zeros((epos.configs.shape[0], e.shape[0]))
        for spin in [0, 1]:
            ind = s == spin
            deltaa = (
                self._a_update(e[ind], epos, mask) - self._a_partial[e[ind]][:, mask]
            )
            deltab = (
                self._b_update_many(e[ind], epos, mask, spin)
                - self._b_partial[e[ind]][:, mask]
            )
            a_val = np.einsum(
                "...jk,jk->...", deltaa, self.parameters["acoeff"][..., spin]
            )
            b_val = np.einsum(
                "...jk,jk->...", deltab, self.parameters["bcoeff"][:, spin : spin + 2]
            )
            val = np.exp(b_val + a_val)
            if len(val.shape) == 2:
                val = val.T
            ratios[:, ind] = val
        return ratios

    def pgradient(self, keys=None):
        """Given the b sums, this is pretty trivial for the coefficient derivatives.
        For the derivatives of basis functions, we will have to compute the derivative
        of all the b's and redo the sums, similar to recompute()"""
        grads = {"bcoeff": self._bvalues, "acoeff": self._avalues}
        return {k: v for k, v in grads.items() if v.size > 0}  # an empty basis has no gradient

    def u_components(self, rvec, r):
        """Given positions rvec and their magnitudes r, returns
        dictionaries of the one-body and two-body Jastrow components.
        Dictionaries are the spin components of U summed across the basis;
        one-body also returns U for different atoms."""
        u_onebody = {"up": [], "dn": []}
        rvec = np.asarray(rvec)
        r = np.asarray(r)
        a_value = self.a_basis.value(rvec, r)
        acoeff = self.parameters["acoeff"]
        # abc = atom, basis, config
        u_onebody["up"], u_onebody["dn"] = np.einsum("abs,cb->sca", acoeff, a_value)

        u_twobody = {"upup": [], "updn": [], "dndn": []}
        b_value = self.b_basis.value(rvec, r)
        bcoeff = self.parameters["bcoeff"][1:]
        tmp = np.einsum("bs,cb->sc", bcoeff, b_value)
        u_twobody["upup"] = tmp[0]
        u_twobody["updn"] = tmp[1]
        u_twobody["dndn"] = tmp[2]

        return u_onebody, u_twobody
