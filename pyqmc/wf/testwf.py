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

import copy
import time
import numpy as np


def test_mask(wf, e, epos, mask=None, tolerance=1e-6):
    # testvalue
    if mask is None:
        nconf = len(wf.value()[1])
        mask = np.arange(nconf) % 2 == 0
    ratio, _ = wf.testvalue(e, epos, mask)
    ratio_ref = wf.testvalue(e, epos)[0]  # [mask]
    print("testvalue with mask", ratio, ratio_ref)
    ratio_ref = ratio_ref[mask]
    error = np.abs((ratio - ratio_ref) / np.abs(np.max(ratio)))
    assert np.all(error < tolerance)
    print("testcase for test_value() with mask passed")


def test_testvalue_many(wf, configs, tol=1e-6):
    """
    :parameter wf: a wave function object to be tested
    :parameter configs: electron positions
    :type configs: (nconf, nelec, 3) array
    :returns: max abs errors
    :rtype: dictionary

    """
    nconf, ne, ndim = configs.configs.shape
    wfcopy = copy.copy(wf)

    delta = 1e-2
    tval = np.zeros((nconf, ne), dtype=wf.dtype)
    epos = configs.make_irreducible(0, configs.configs[:, 0, :] + delta)
    for e in range(ne):
        tval[:, e], savedvals = wf.testvalue(e, epos)

    e_all = np.arange(ne)

    tmany = wfcopy.testvalue_many(e_all, epos)
    terr = tmany / tval - 1
    maxerr = np.max(np.abs(terr))
    nfail = np.count_nonzero(np.abs(terr) > tol)
    wherefail = np.where(np.abs(terr) > tol)
    if nfail > 0:
        print("failed electron pos")
        for i, j in zip(*wherefail):
            print(configs.configs[i, j])
            print(tmany[i, j], tval[i, j], terr[i, j])
    assert maxerr < tol, f"tol {tol}, maxerr {maxerr}, nfail {nfail} \n{terr}"


def test_testvalue_aux(wf, configs, aux, tol=1e-6):
    """
    :parameter wf: a wave function object to be tested
    :parameter configs: aux positions
    :type configs: (nconf, naux, 3) array
    :returns: max abs errors
    :rtype: dictionary

    """
    nconf, naux, ndim = aux.configs.shape
    wfcopy = copy.copy(wf)
    wf.recompute(configs)
    wfcopy.recompute(configs)
    print(dir(wfcopy))

    tval = np.zeros((nconf, naux), dtype=wf.dtype)
    e = 0
    for a in range(naux):
        tval[:, a], _ = wf.testvalue(e, aux.select_electrons(a))

    tmany, _ = wfcopy.testvalue(e, aux)
    terr = tmany - tval
    assert np.max(np.abs(terr)) < tol


def test_updateinternals(wf, configs):
    """
    :parameter wf: a wave function object to be tested
    :parameter configs: electron positions
    :type configs: (nconf, nelec, 3) array
    :returns: max abs errors
    :rtype: dictionary

    """

    nconf, ne, ndim = configs.configs.shape
    delta = 1e-2

    updatevstest = np.zeros((ne, nconf), dtype=wf.dtype)
    recomputevstest = np.zeros((ne, nconf), dtype=wf.dtype)
    recomputevsupdate = np.zeros((ne, nconf), dtype=wf.dtype)
    wfcopy = copy.copy(wf)
    val1 = wf.recompute(configs)
    for e in range(ne):
        print("#### Electron", e)
        # val1 = wf.recompute(configs)
        epos = configs.make_irreducible(e, configs.configs[:, e, :] + delta)
        ratio, savedvals = wf.testvalue(e, epos)
        print("*****updateinternals")
        wf.updateinternals(e, epos, configs, saved_values=savedvals)
        print("*****value")
        update = wf.value()
        configs.move(e, epos, [True] * nconf)
        print("*****copy recompute")
        recompute = wfcopy.recompute(configs)
        updatevstest[e, :] = update[0] / val1[0] * np.exp(update[1] - val1[1]) - ratio
        recomputevsupdate[e, :] = update[0] / val1[0] * np.exp(
            update[1] - val1[1]
        ) - recompute[0] / val1[0] * np.exp(recompute[1] - val1[1])
        recomputevstest[e, :] = (
            recompute[0] / val1[0] * np.exp(recompute[1] - val1[1]) - ratio
        )
        val1 = recompute

    # Test mask and pgrad
    # _, configs = mc.vmc(wf, configs, nblocks=1, nsteps_per_block=1, tstep=2)
    # pgradupdate = wf.pgradient()
    # wf.recompute(configs)
    # pgrad = wf.pgradient()
    # pgdict = {
    #    k: np.max(np.abs(pgu - pgrad[k]))
    #    for k, pgu in pgradupdate.items()
    #    if np.prod(pgu.shape) > 0
    # }
    return {
        "updatevstest": np.max(np.abs(updatevstest)),
        "recomputevstest": np.max(np.abs(recomputevstest)),
        "recomputevsupdate": np.max(np.abs(recomputevsupdate)),
        #    **pgdict,
    }


def test_wf_gradient(wf, configs, delta=1e-5):
    """Tests wf.gradient(e,configs) against numerical derivatives of wf.testvalue(e,configs)

    :parameter wf: a wavefunction object with functions wf.recompute(configs), wf.testvalue(e,configs) and wf.gradient(e,configs)
    :parameter configs: positions to set the wf object
    :type configs: (nconf, nelec, 3) array
    :parameter float delta: the finite difference step; 1e-5 to 1e-6 seem to be the best compromise between accuracy and machine precision

    For gradient and testvalue:
        e is the electron index
        epos is nconf x 3 positions of electron e

    wf.testvalue(e,epos) should return a ratio: the wf value at the position where electron e is moved to epos divided by the current value
    wf.gradient(e,epos) should return grad ln Psi(epos), while keeping all the other electrons at current position. epos may be different from the current position of electron e

    :returns: max abs errors
    :rtype: dictionary
    """
    nconf, nelec = configs.configs.shape[0:2]
    wf.recompute(configs)
    maxerror = 0
    grad = np.zeros(configs.configs.shape, dtype=wf.dtype)
    numeric = np.zeros(configs.configs.shape, dtype=wf.dtype)
    for e in range(nelec):
        grad[:, e, :] = wf.gradient(e, configs.electron(e)).T
        for d in range(0, 3):
            epos = configs.make_irreducible(
                e, configs.configs[:, e, :] + delta * np.eye(3)[d]
            )
            plusval, _ = wf.testvalue(e, epos)
            epos = configs.make_irreducible(
                e, configs.configs[:, e, :] - delta * np.eye(3)[d]
            )
            minuval, _ = wf.testvalue(e, epos)
            numeric[:, e, d] = (plusval - minuval) / (2 * delta)
    maxerror = np.amax(np.abs(grad - numeric))
    return maxerror


def test_wf_pgradient(wf, configs, delta=1e-5):
    baseval = wf.recompute(configs)
    gradient = wf.pgradient()
    error = {}
    for k in gradient.keys():  # We only check the gradients that are exposed.
        flt = wf.parameters[k].reshape(-1)
        print(k, flt.shape, wf.parameters[k].shape, gradient[k].shape)
        assert wf.parameters[k].shape == gradient[k].shape[1:]
        nparms = len(flt)
        numgrad = np.zeros((configs.configs.shape[0], nparms), dtype=wf.dtype)
        for i, c in enumerate(flt):
            flt[i] += delta
            wf.parameters[k] = flt.reshape(wf.parameters[k].shape)
            plusval = wf.recompute(configs)
            flt[i] -= 2 * delta
            wf.parameters[k] = flt.reshape(wf.parameters[k].shape)
            minuval = wf.recompute(configs)
            numgrad[:, i] = (
                plusval[0] / baseval[0] * np.exp(plusval[1] - baseval[1])
                - minuval[0] / baseval[0] * np.exp(minuval[1] - baseval[1])
            ) / (2 * delta)
            flt[i] += delta
            wf.parameters[k] = flt.reshape(wf.parameters[k].shape)

        pgerr = np.abs(gradient[k].reshape((-1, nparms)) - numgrad)
        error[k] = np.amax(pgerr)

    if len(error) == 0:
        return (0, 0)
    return max(error.values())  # Return maximum coefficient error



def test_wf_laplacian(wf, configs, delta=1e-5):
    """Tests the Laplacian from wf.gradient_laplacian(e, epos) against central
    differences of wf.gradient(e, epos) times wf.testvalue(e, epos).

    gradient_laplacian should return grad ln Psi and lap(Psi)/Psi at epos, with the other
    electrons at their current positions.

    :returns: max abs error
    """
    nconf, nelec = configs.configs.shape[0:2]
    wf.recompute(configs)
    lap = np.zeros((nconf, nelec), dtype=wf.dtype)
    numeric = np.zeros((nconf, nelec), dtype=wf.dtype)
    for e in range(nelec):
        lap[:, e] = wf.gradient_laplacian(e, configs.electron(e))[1]
        for d in range(3):
            shift = delta * np.eye(3)[d]
            epos = configs.make_irreducible(e, configs.configs[:, e, :] + shift)
            plusgrad = wf.gradient(e, epos)[d] * wf.testvalue(e, epos)[0]
            epos = configs.make_irreducible(e, configs.configs[:, e, :] - shift)
            minugrad = wf.gradient(e, epos)[d] * wf.testvalue(e, epos)[0]
            numeric[:, e] += (plusgrad - minugrad) / (2 * delta)
    return np.amax(np.abs(lap - numeric))


def relative_error(computed, reference):
    """Relative difference between two arrays, falling back to the absolute
    difference where the reference is exactly zero. Jastrow gradients are
    exactly zero when an electron is out of range of every basis function,
    which would otherwise give 0/0 = nan."""
    denominator = np.abs(reference)
    return np.abs(computed - reference) / np.where(denominator > 0, denominator, 1.0)


def test_wf_gradient_laplacian(wf, configs):
    nconf, nelec = configs.configs.shape[0:2]
    wf.recompute(configs)
    grad = np.zeros(configs.configs.shape, dtype=wf.dtype).transpose((1, 2, 0))
    andlap = np.zeros(configs.configs.shape[:2], dtype=wf.dtype)
    andgrad = np.zeros(configs.configs.shape, dtype=wf.dtype).transpose((1, 2, 0))

    tsep = 0
    ttog = 0
    for e in range(nelec):
        ts0 = time.perf_counter()
        grad[e] = wf.gradient(e, configs.electron(e))
        ts1 = time.perf_counter()
        tt0 = time.perf_counter()
        andgrad[e], andlap[:, e] = wf.gradient_laplacian(e, configs.electron(e))
        tt1 = time.perf_counter()
        tsep += ts1 - ts0
        ttog += tt1 - tt0
    rel_grad = relative_error(andgrad, grad)
    rmax_grad = np.max(rel_grad)

    print("time evaluated separately", tsep)
    print("time evaluated together", ttog)

    return {"grad": rmax_grad}

def compare_nested_saved_vals(saved1, saved2):
    if saved1 is None:
        assert saved2 is None
        return 0.0
    if hasattr(saved1, "shape"):
        if saved1.size == 0:
            return 0.0
        return np.amax(np.abs(saved1 - saved2))
    else:
        a = [compare_nested_saved_vals(s1, s2) for s1, s2 in zip(saved1, saved2)]
        return np.amax(np.abs(a))


def test_wf_gradient_value(wf, configs):
    nconf, nelec = configs.configs.shape[0:2]
    wf.recompute(configs)
    val = np.zeros(configs.configs.shape[:2], dtype=wf.dtype)
    grad = np.zeros(configs.configs.shape, dtype=wf.dtype).transpose((1, 2, 0))
    andval = np.zeros(configs.configs.shape[:2], dtype=wf.dtype)
    andgrad = np.zeros(configs.configs.shape, dtype=wf.dtype).transpose((1, 2, 0))
    saved_diff = np.zeros(configs.configs.shape[0], dtype=wf.dtype)

    tsep = 0
    ttog = 0
    for e in range(nelec):
        ts0 = time.perf_counter()
        val[:, e], savedv = wf.testvalue(e, configs.electron(e))
        grad[e] = wf.gradient(e, configs.electron(e))
        ts1 = time.perf_counter()
        tt0 = time.perf_counter()
        andgrad[e], andval[:, e], savedg = wf.gradient_value(e, configs.electron(e))
        saved_diff[e] = compare_nested_saved_vals(savedv, savedg)
        tt1 = time.perf_counter()
        tsep += ts1 - ts0
        ttog += tt1 - tt0
    rel_grad = relative_error(andgrad, grad)
    rel_val = relative_error(andval, val)
    rmax_grad = np.max(rel_grad)
    rmax_val = np.max(rel_val)
    max_saved = np.max(saved_diff)

    print("separate", tsep)
    print("together", ttog)

    return {"grad": rmax_grad, "val": rmax_val, "saved": max_saved}
