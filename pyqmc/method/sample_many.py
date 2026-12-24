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
import pyqmc.method.mc as mc
import scipy.stats
#import pyqmc.method.linemin as linemin
import os
import h5py
import pyqmc.method.hdftools as hdftools
import pyqmc.rng
import pyqmc.threads
from pyqmc.wf.concatenatewf import as_multiwf




def hdf_save(hdf_file, weighted, unweighted, attr, configs):

    if hdf_file is not None:
        fulldata = dict(weighted=weighted, unweighted=unweighted)
        with h5py.File(hdf_file, "a") as hdf:
            if "configs" not in hdf.keys():
                hdftools.setup_hdf(hdf, {}, attr)
                configs.initialize_hdf(hdf)
                for label, data in fulldata.items():
                    hdf.create_group(label)
            for label, data in fulldata.items():
                hdftools.append_hdf(hdf[label], data)
            configs.to_hdf(hdf)


def compute_weights(wf):
    """
    computes psi_i* psi_j / rho for all i,j and for each configuration.

    :parameter wf: a multi-wf object, or a list of wave functions (see
        :func:`pyqmc.wf.concatenatewf.as_multiwf`)
    Returns:
      weights[wfi, wfj, config]
    """
    phase, log_vals = [np.nan_to_num(np.array(x)) for x in as_multiwf(wf).value()]
    ref = np.max(log_vals, axis=0)  # for numerical stability
    rho = np.mean(np.nan_to_num(np.exp(2 * (log_vals - ref))), axis=0)
    psi = phase * np.nan_to_num(np.exp(log_vals - ref))
    weights = np.einsum("ic,jc->ijc", psi.conj(), psi / rho)
    return weights


def invert_list_of_dicts(A, asarray=True):
    """
    if we have a list [ {'A':1,'B':2}, {'A':3, 'B':5}], invert the structure to
    {'A':[1,3], 'B':[2,5]}.
    If not all keys are present in all lists, error.
    """
    if asarray:
        return {k: np.asarray([a[k] for a in A]) for k in A[0].keys()}
    else:
        return {k: [a[k] for a in A] for k in A[0].keys()}


def sample_overlap_run(wf, configs, tstep, nsteps_per_block, nblocks, energy,
                          hdf_file=None, client=None, npartitions=None, verbose=False,
                          rng=None):
    """
    Use a single core to sample over blocks
    """
    rng = pyqmc.rng.get_rng(rng)
    nconf, nelec, _ = configs.configs.shape
    # weighted and unweighted are dictionaries of arrays, accessed as
    # weighted[quantity][block, ...]. Each block is written straight into them,
    # rather than collected into a list and stacked at the end, which would keep
    # the list and the stacked copy live at once.
    weighted, unweighted = {}, {}
    allocated = False
    for block in range(nblocks):
        if verbose:
            print("-", end="", flush=True)
        if client is None:
            with pyqmc.threads.limit():
                w, u, configs = sample_overlap_worker(wf, configs, tstep, nsteps_per_block, energy, rng=rng)
        else:
            w, u, configs = sample_overlap_client(wf, configs, tstep, nsteps_per_block, energy, client, npartitions, rng=rng)
        hdf_save(hdf_file, w, u, dict(tstep=tstep), configs)

        if not allocated:
            weighted = mc._allocate_blocks(w, nblocks)
            unweighted = mc._allocate_blocks(u, nblocks)
            allocated = True
        for k, out in weighted.items():
            out[block] = w[k]
        for k, out in unweighted.items():
            out[block] = u[k]
        del w, u
    return weighted, unweighted, configs

def sample_overlap_client(
    wf, configs, tstep, nsteps, energy, client, npartitions, rng=None
):
    """
    Sample nblocks, saving every block.
    wf: multi-wf object
    configs: pyqmc.config.Config
    tstep: float
    nsteps: int
    energy: Accumulator object
    client: futures client
    npartitions: number of jobs to submit to the client.
    rng: anything accepted by pyqmc.rng.get_rng; each partition gets a child of it.
    """
    config = configs.split(npartitions)
    children = pyqmc.rng.get_rng(rng).spawn(len(config))
    runs = [
        pyqmc.threads.submit(client, sample_overlap_worker, wf, conf, tstep, nsteps, energy, rng=child)
        for conf, child in zip(config, children)
    ]
    confweight = np.array([len(c.configs) for c in config], dtype=float)
    confweight /= np.mean(confweight) * npartitions

    # accumulate as results arrive and drop each one; holding all npartitions
    # results and then a weighted copy of each is what makes the receiving node
    # the memory bottleneck
    weighted_block, unweighted_block = {}, {}
    newconfigs = []
    for i, weight in enumerate(confweight):
        w, u, conf = runs[i].result()
        runs[i] = None  # the future caches its result; drop it before the next
        mc._accumulate_weighted(weighted_block, w, weight)
        mc._accumulate_weighted(unweighted_block, u, weight)
        newconfigs.append(conf)
        del w, u
    configs.join(newconfigs)
    return weighted_block, unweighted_block, configs



@pyqmc.rng.worker
def sample_overlap_worker(wf, configs, tstep, nsteps, energy, *, rng=None):
    r"""Run nstep Metropolis steps to sample a distribution proportional to
    :math:`\sum_i |\Psi_i|^2`, where :math:`\Psi_i` is state i of the multi-wf object wf
    """
    wf = as_multiwf(wf)
    wf.recompute(configs)
    weighted_block = {}
    unweighted_block = {"acceptance": 0.0}
    nconf, nelec = configs.configs.shape[:2]

    for n in range(nsteps):
        acc = 0.0
        for e in range(nelec):  # a sweep
            # Propose move
            grads = np.real(wf.gradient(e, configs.electron(e)))  # (nwf, 3, nconf)
            grad = mc.limdrift(np.mean(grads, axis=0).T)
            gauss = rng.normal(scale=np.sqrt(tstep), size=(nconf, 3))
            newcoorde = configs.configs[:, e, :] + gauss + grad * tstep
            newcoorde = configs.make_irreducible(e, newcoorde)
            # print(configs.wrap)

            # Compute reverse move
            grads, vals, saved_values = wf.gradient_value(e, newcoorde)
            new_grad = mc.limdrift(np.mean(np.real(grads), axis=0).T)
            forward = np.sum(gauss**2, axis=1)
            backward = np.sum((gauss + tstep * (grad + new_grad)) ** 2, axis=1)

            # Acceptance
            t_prob = np.exp(1 / (2 * tstep) * (forward - backward))
            wf_ratios = np.abs(vals) ** 2
            log_values = np.real(wf.value()[1])
            weights = np.exp(2 * (log_values - log_values[0]))

            ratio = t_prob * np.sum(wf_ratios * weights, axis=0) / weights.sum(axis=0)
            accept = ratio > rng.random(nconf)

            # Update wave function
            configs.move(e, newcoorde, accept)
            wf.updateinternals(e, newcoorde, configs, mask=accept, saved_values=saved_values)
            acc += np.mean(accept) / nelec

        weights = compute_weights(wf)
        unweighted_dat = {}
        unweighted_dat["overlap"] = np.mean(weights, axis=-1)
        unweighted_dat["acceptance"] = acc
        rolling_average(unweighted_block, unweighted_dat, nsteps)
        # Collect rolling average
        if energy is not None:
            weighted_dat = energy.avg(configs, wf, weights)
            rolling_average(weighted_block, weighted_dat, nsteps)

    return weighted_block, unweighted_block, configs


def rolling_average(block, data, nsteps):
    for k, it in data.items():
        if k not in block:
            block[k] = it / nsteps
        else:
            block[k] += it / nsteps


def sample_overlap(
    wfs,
    configs,
    energy,
    nsteps_per_block=10,
    nblocks=10,
    tstep=0.5,
    hdf_file=None,
    client=None,
    npartitions=None,
    verbose=False,
    rng=None,
):
    """Sample nblocks of the distribution proportional to sum_i |Psi_i|^2.

    `wfs` is a multi-wf object whose states are the Psi_i, or a list of single
    wave functions, which is wrapped in :class:`pyqmc.wf.concatenatewf.ConcatenateWF`.
    `energy` is an accumulator whose ``avg(configs, wf, weights)`` receives that
    multi-wf object.

    `verbose` prints one character per block, matching pyqmc.method.mc.vmc. It is
    off by default because callers that run several of these at once in threads
    get unreadable interleaved output.

    `rng` is anything accepted by :func:`pyqmc.rng.get_rng`.
    """
    if hdf_file is not None and os.path.isfile(hdf_file):
        with h5py.File(hdf_file, "r") as f:
            with h5py.File(hdf_file, "r") as hdf:
                print("Restarting")
                if "configs" in hdf.keys():
                    configs.load_hdf(hdf)

    wf = as_multiwf(wfs)
    return sample_overlap_run(wf, configs, tstep, nsteps_per_block, nblocks, energy, hdf_file, client, npartitions, verbose, rng=rng)

def normalize(weighted, unweighted):
    """
    (more or less) correctly average the output from sample_overlap
    Returns the average and error as dictionaries.

    TODO: use a more accurate formula for weighted uncertainties
    """
    avg = {}
    error = {}
    for k, it in unweighted.items():
        avg[k] = np.mean(it, axis=0)
        error[k] = scipy.stats.sem(it, axis=0)

    N = np.abs(avg["overlap"].diagonal())
    Nij = np.sqrt(np.outer(N, N))

    for k, it in weighted.items():
        avg[k] = np.mean(it, axis=0) / Nij
        error[k] = scipy.stats.sem(it, axis=0) / Nij
    return avg, error
