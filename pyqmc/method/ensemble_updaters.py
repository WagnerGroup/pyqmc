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

r"""Per-state updaters for ensemble (excited state) optimization.

Each state i is optimized on

.. math:: E_i + \sum_{j<i} \lambda_{ij} |S_{ij}|^2,

where :math:`S_{ij}` is the normalized overlap with a lower state and
:math:`\lambda` is the overlap penalty. The SR step solves

.. math:: (S + \epsilon I)\, v = f_{\rm energy} + g_{\rm overlap}

where :math:`f_{\rm energy}` is the energy gradient and :math:`g_{\rm overlap}`
the gradient of the penalty. :class:`EnsembleUpdater` samples the overlap and
computes :math:`g_{\rm overlap}`; the energy sampling and the solve come from a
single-state updater (:class:`~pyqmc.method.optimize.SRUpdate`,
:class:`~pyqmc.method.optimize.MinSRUpdate`, or
:class:`~pyqmc.method.optimize.CGSRUpdate`), which takes
:math:`g_{\rm overlap}` as its extra gradient term. That term comes from separate
sampling, so it need not lie in the row space of the sampled derivatives; each
solver handles that exactly (see :func:`pyqmc.method.minsr.sr_solve`).
"""

import numpy as np
import scipy.stats

import pyqmc.method.sample_many
import pyqmc.rng
import pyqmc.threads
from pyqmc.method.optimize import CGSRUpdate, MinSRUpdate, SRUpdate
from pyqmc.wf.concatenatewf import as_multiwf, single_wfs


def _block_sem(blocks):
    """Standard error over the leading (block) axis.

    scipy.stats.sem warns and returns nan for a single block, which is a common
    setting for the per-sample methods; return nan quietly instead.
    """
    if blocks.shape[0] < 2:
        return np.full(blocks.shape[1:], np.nan)
    return scipy.stats.sem(blocks, axis=0)


class _OverlapDerivativeAccumulator:
    """Weighted parameter derivatives of the last wave function, accumulated at
    every step of the overlap sampling."""

    def __init__(self, transform):
        self.transform = transform

    def avg(self, configs, wf, weights):
        """:parameter wf: a ConcatenateWF or list of wave functions, the last of which is this state"""
        dp = self.transform.serialize_pgradient(single_wfs(wf)[-1])
        nconfig = weights.shape[-1]
        return {"wtdp": np.einsum("cp,jkc->pjk", dp, weights, optimize=True) / nconfig}


def overlap_derivatives_worker(wfs, configs, transform):
    """Weighted parameter derivatives of the last wave function, summed over the
    configurations of one snapshot.

    :returns: ((nparameters, nwf, nwf) sum over configurations, number of configurations)
    """
    wf = as_multiwf(wfs)
    wf.recompute(configs)
    dp = transform.serialize_pgradient(single_wfs(wf)[-1])
    weights = pyqmc.method.sample_many.compute_weights(wf)
    return np.einsum("cp,jkc->pjk", dp, weights, optimize=True), weights.shape[-1]


def sample_overlap_derivatives(wfs, configs, transform, client=None, npartitions=None):
    """Average of :func:`overlap_derivatives_worker` over all configurations,
    distributed over a client if one is given.

    :returns: (nparameters, nwf, nwf) weighted derivatives averaged over configurations
    """
    if client is None:
        with pyqmc.threads.limit():
            total, nconfig = overlap_derivatives_worker(wfs, configs, transform)
        return total / nconfig
    runs = [
        pyqmc.threads.submit(client, overlap_derivatives_worker, wfs, conf, transform)
        for conf in configs.split(npartitions)
    ]
    results = [r.result() for r in runs]
    return sum(r[0] for r in results) / sum(r[1] for r in results)


def _sample_overlap_snapshots(
    wfs, configs, transform, client=None, npartitions=None, nblocks=10, nsteps_per_block=10, tstep=0.5, rng=None
):
    """Sample the overlap distribution, evaluating the weighted derivatives on
    one snapshot per block rather than at every step.

    Both this and the every-step accumulation are unbiased averages of the same
    per-configuration quantity; this calls pgradient nblocks times instead of
    nblocks * nsteps_per_block times. The overlap matrix itself needs only
    wf.value() and is still accumulated at every step.

    :returns: (weighted, unweighted, configs), matching
        :func:`pyqmc.method.sample_many.sample_overlap`
    """
    rng = pyqmc.rng.get_rng(rng)
    wtdp = []
    unweighted = []
    for _ in range(nblocks):
        _, block_unweighted, configs = pyqmc.method.sample_many.sample_overlap(
            wfs,
            configs,
            None,
            nblocks=1,
            nsteps_per_block=nsteps_per_block,
            tstep=tstep,
            client=client,
            npartitions=npartitions,
            rng=rng,
        )
        unweighted.append(block_unweighted)
        wtdp.append(sample_overlap_derivatives(wfs, configs, transform, client, npartitions))
    weighted = {"wtdp": np.asarray(wtdp)}
    unweighted = {k: np.concatenate([u[k] for u in unweighted], axis=0) for k in unweighted[0]}
    return weighted, unweighted, configs


class EnsembleUpdater:
    """Updater for one state of an ensemble.

    :parameter single: a single-state updater (SRUpdate, MinSRUpdate, or
        CGSRUpdate) that samples the energy and solves the SR equations
    :parameter boolean conserve_norm: constrain each step so that, to first order,
        it does not change ln <psi|psi>; see :meth:`_conserve_norm`

    With SRUpdate, the overlap derivatives are accumulated at every step of the
    overlap sampling, as SRUpdate does for the energy. With the per-sample
    updaters, they are evaluated on one snapshot per block.
    """

    def __init__(self, single, conserve_norm=True):
        self.single = single
        self.conserve_norm = conserve_norm

    @property
    def transform(self):
        return self.single.transform

    @property
    def enacc(self):
        return self.single.enacc

    @property
    def eps(self):
        return self.single.eps

    def sample_energy(self, wf, configs, client=None, npartitions=None, verbose=True, rng=None, **kwargs):
        """Sample this state on its own. :returns: (data, configs)"""
        return self.single.sample(
            wf, configs, client=client, npartitions=npartitions, rng=rng, verbose=verbose, **kwargs
        )

    def sample_overlap(self, wfs, configs, client=None, npartitions=None, **kwargs):
        """Sample the overlap distribution of wfs, the last of which is this
        state. :returns: (weighted, unweighted, configs)"""
        if isinstance(self.single, SRUpdate):
            return pyqmc.method.sample_many.sample_overlap(
                wfs,
                configs,
                _OverlapDerivativeAccumulator(self.transform),
                client=client,
                npartitions=npartitions,
                **kwargs,
            )
        return _sample_overlap_snapshots(
            wfs, configs, self.transform, client=client, npartitions=npartitions, **kwargs
        )

    def block_average(self, energy_data, overlap_weighted, overlap_weights):
        """Combine the two samplings.

        :parameter energy_data: output of sample_energy
        :parameter overlap_weighted: weighted output of sample_overlap, or None
            for the lowest state, which has no overlap penalty
        :parameter overlap_weights: (nblocks, nwf, nwf) overlap from sample_overlap, or None
        :returns: (avg, error)
        """
        if overlap_weighted is None:
            # a single wave function's normalized overlap with itself
            avg = {
                "wtdp": None,
                "overlap": np.ones((1, 1)),
                "energy": energy_data["energy"],
                "energy_data": energy_data,
            }
            return avg, {"wtdp": None, "energy": energy_data["energy_error"]}
        it = overlap_weighted["wtdp"]
        avg = {
            "wtdp": np.mean(it, axis=0),
            "overlap": np.mean(overlap_weights, axis=0),
            "energy": energy_data["energy"],
            "energy_data": energy_data,
        }
        error = {"wtdp": _block_sem(it), "energy": energy_data["energy_error"]}
        return avg, error

    def _conserve_norm(self, energy_data, v, report):
        r"""Remove from v its first-order effect on the norm.

        A step :math:`dp` changes :math:`\ln\langle\psi|\psi\rangle` by
        :math:`a \cdot dp` to first order, with :math:`a = 2{\rm Re}\langle O\rangle`.
        Minimizing the SR objective subject to :math:`a \cdot v = 0` gives

        .. math:: v - (S + \epsilon)^{-1} a \, \frac{a \cdot v}{a \cdot (S + \epsilon)^{-1} a}.

        The Jastrow parameters dominate a: their derivatives are sums over electron
        pairs, so for a large system an unconstrained step changes the norm of one
        state by much more than another's, and the renormalization has to put the
        difference into the determinant coefficients. Costs one more solve.
        """
        if not self.conserve_norm:
            return v
        a = self.single.norm_gradient(energy_data)
        report["dlnN_per_tau"] = -float(a @ v)  # the norm change the step would have made
        if len(a) == 0:
            return v
        w = self.single.apply_inverse(energy_data, a)
        aw = a @ w
        if not aw > 0:  # a is zero, or not resolved by the solve
            return v
        return v - w * (a @ v) / aw

    def delta_p(self, steps, data, overlap_penalty, verbose=False):
        """Parameter changes -step * v for each step.

        :parameter steps: list of step sizes
        :parameter data: output of block_average
        :parameter overlap_penalty: (nwf, nwf) penalty matrix
        :returns: (list of parameter changes, report dictionary)
        """
        S = data["overlap"]
        wfi = S.shape[0] - 1
        if wfi == 0:  # no lower states, so no penalty
            v, report = self.single.solve(data["energy_data"])
            v = self._conserve_norm(data["energy_data"], v, report)
            report["overlap_cost"] = 0.0
            return [-step * v for step in steps], report
        wtdp = data["wtdp"]
        N = np.abs(S.diagonal())
        # wtdp[p, j, k] = <O_p psi_j^* psi_k / rho>, with O_p = d ln psi_wfi / dp,
        # so for real parameters dS_{wfi,wfi} = 2 Re wtdp[:, wfi, wfi] and
        # dS_{wfi,i} = conj(wtdp[:, i, wfi]).
        dN = 2.0 * np.real(wtdp[:, wfi, wfi])
        overlap_cost = 0.0
        ovlp = np.zeros(wtdp.shape[0])
        for i in range(wfi):
            norm = np.sqrt(N[i] * N[wfi])
            Sn = S[wfi, i] / norm  # normalized overlap
            dSn = (np.conj(wtdp[:, i, wfi]) - 0.5 * S[wfi, i] * dN / N[wfi]) / norm
            overlap_cost += overlap_penalty[wfi, i] * np.abs(Sn) ** 2
            ovlp += 2.0 * overlap_penalty[wfi, i] * np.real(np.conj(Sn) * dSn)

        v, report = self.single.solve(data["energy_data"], g=ovlp)
        v = self._conserve_norm(data["energy_data"], v, report)
        report["overlap_cost"] = overlap_cost
        if verbose:
            print("Overlap cost", overlap_cost)
            print("overlap gradient norm", np.linalg.norm(ovlp))
            print("Gradient norm: ", report["pgrad"])
            print("Dot product between gradient and SR step: ", report["SRdot"])
        return [-step * v for step in steps], report


#: algorithms optimize_ensemble can be asked for by name, and the regularization
#: each one wants by default
UPDATERS = {
    "sr": (SRUpdate, 1e-3),
    "minsr": (MinSRUpdate, 1e-2),
    "cgsr": (CGSRUpdate, 1e-2),
}


def make_updater(transform, enacc, method="sr", eps=None, nodal_cutoff=1e-3, conserve_norm=True):
    """Build the per-state updater for one algorithm.

    :parameter transform: a LinearTransform for this state's parameters
    :parameter enacc: an EnergyAccumulator-like object
    :parameter str method: 'sr' (explicit S matrix), 'minsr' (sample-space
        solve), or 'cgsr' (conjugate gradient)
    :parameter float eps: regularization of the solve; defaults to 1e-3 for sr
        and 1e-2 for minsr and cgsr
    :parameter float nodal_cutoff: regularization distance for the nodal divergence of the derivatives
    :parameter boolean conserve_norm: see :class:`EnsembleUpdater`
    """
    if method not in UPDATERS:
        raise ValueError(f"Unknown method {method!r}; choose one of {sorted(UPDATERS)}.")
    cls, default_eps = UPDATERS[method]
    return EnsembleUpdater(
        cls(enacc, transform, eps=default_eps if eps is None else eps, nodal_cutoff=nodal_cutoff),
        conserve_norm=conserve_norm,
    )


def build_updaters(transforms, enacc=None, method="sr", eps=None, nodal_cutoff=1e-3, conserve_norm=True):
    """Turn parameter transforms into the nested list of updaters the driver uses.

    :parameter transforms: one transform per state, or a nested list indexed by
        state then sub-iteration. Objects that are already updaters (anything
        with delta_p) are passed through, so a hand-built updater still works.
    :parameter enacc: an EnergyAccumulator-like object shared by every state, or
        a list with one per state
    :returns: nested list of updaters indexed by state then sub-iteration
    """
    nested = [t if isinstance(t, (list, tuple)) else [t] for t in transforms]
    if all(hasattr(t, "delta_p") for state in nested for t in state):
        return [list(state) for state in nested]
    if enacc is None:
        raise ValueError(
            "enacc is required to build updaters from transforms; pass an "
            "EnergyAccumulator, or pass updater objects instead of transforms."
        )
    enaccs = enacc if isinstance(enacc, (list, tuple)) else [enacc] * len(nested)
    if len(enaccs) != len(nested):
        raise ValueError(f"got {len(enaccs)} energy accumulators for {len(nested)} states")
    return [
        [make_updater(t, e, method, eps, nodal_cutoff, conserve_norm) for t in state]
        for state, e in zip(nested, enaccs)
    ]
