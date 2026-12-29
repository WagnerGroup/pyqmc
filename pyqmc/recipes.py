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

import pyqmc.observables.obdm as obdm
import pyqmc.wftools as wftools
import pyqmc.pyscftools as pyscftools
import pyqmc.pbc.supercell as supercell
import pyqmc.method.optimize as optimize
import pyqmc.method.ensemble_optimization as ensemble_optimization
import pyqmc.method.dmc as dmc
import pyqmc.method.mc
import pyqmc.rng
import pyqmc.reblock
import numpy as np
import h5py
import scipy.stats
import pandas as pd
import pyqmc.observables.accumulators
import os


def OPTIMIZE(
    dft_checkfile,
    output,
    nconfig=1000,
    ci_checkfile=None,
    load_parameters=None,
    S=None,
    jastrow_kws=None,
    slater_kws=None,
    nodal_cutoff=1e-3,
    method="sr",
    updater_kws=None,
    rng=None,
    **optimize_kws,
):
    """Optimize a ground-state wave function. If ci_checkfile holds several
    roots, the first is used; use ENSEMBLE_OPTIMIZE for excited states.

    method selects how the SR equations are solved: 'sr' with the explicit S
    matrix, 'minsr' in sample space, or 'cgsr' by conjugate gradient; see
    :mod:`pyqmc.method.optimize`. updater_kws are passed to the updater, for
    example eps. Remaining keyword arguments are passed to
    :func:`pyqmc.method.optimize.optimize`, for example tstep, line_search,
    max_iterations, and vmc_kwargs. rng is anything accepted by
    pyqmc.rng.get_rng; it seeds the initial configurations and the driver."""
    rng = pyqmc.rng.get_rng(rng)
    if load_parameters is not None and output is not None and os.path.isfile(output):
        raise RuntimeError(
            "load_parameters is not None and output={0} already exists! Delete or rename {0} and try again.".format(
                output
            )
        )

    wf, configs, acc = initialize_qmc_objects(
        dft_checkfile,
        opt_wf=True,
        nconfig=nconfig,
        ci_checkfile=ci_checkfile,
        load_parameters=load_parameters,
        S=S,
        jastrow_kws=jastrow_kws,
        slater_kws=slater_kws,
        nodal_cutoff=nodal_cutoff,
        rng=rng,
    )
    updater = optimize.make_updater(
        acc.transform, acc.enacc, method, nodal_cutoff=nodal_cutoff, **(updater_kws or {})
    )
    return optimize.optimize(wf, configs, updater, hdf_file=output, rng=rng, **optimize_kws)


def ENSEMBLE_OPTIMIZE(
    dft_checkfile,
    output,
    ci_checkfile,
    nstates,
    nconfig=1000,
    load_parameters=None,
    S=None,
    jastrow_kws=None,
    slater_kws=None,
    nodal_cutoff=1e-3,
    method="sr",
    client=None,
    npartitions=None,
    rng=None,
    **ensemble_kws,
):
    """Optimize the lowest nstates states together with ensemble VMC.

    State i starts from CI root i in ci_checkfile. Each state is written to
    output under wf/{i}/; read it back with VMC or DMC by passing
    load_parameters=output and target_root=i. Use the same ci_checkfile and
    determinant cutoff (slater_kws tol) so that the determinant list matches.

    load_parameters is usually the output of a ground-state OPTIMIZE. Only its
    Jastrow parameters are read, and every state starts from that Jastrow. The
    Slater part of each state, including any orbital coefficients optimized in
    the ground-state run, comes from its CI root.

    slater_kws defaults to optimize_determinants=True, so the determinant
    coefficients of each state are optimized; pass
    slater_kws=dict(optimize_determinants=False) to keep them fixed.

    method selects the update: 'sr', 'minsr', or 'cgsr'. Remaining keyword
    arguments are passed to optimize_ensemble. If output already exists, the
    optimization restarts from it.
    """
    rng = pyqmc.rng.get_rng(rng)
    if load_parameters is not None and output is not None and os.path.isfile(output):
        raise RuntimeError(
            "load_parameters is not None and output={0} already exists! Delete or rename {0} and try again.".format(
                output
            )
        )
    slater_kws = {"optimize_determinants": True, **(slater_kws or {})}

    wfs, transforms = [], []
    for i in range(nstates):
        wf, state_configs, acc = initialize_qmc_objects(
            dft_checkfile,
            opt_wf=True,
            nconfig=nconfig,
            ci_checkfile=ci_checkfile,
            load_parameters=load_parameters,
            S=S,
            jastrow_kws=jastrow_kws,
            slater_kws=slater_kws,
            target_root=i,
            load_jastrow_only=True,
            nodal_cutoff=nodal_cutoff,
            rng=rng,
        )
        if i == 0:
            configs, enacc = state_configs, acc.enacc
        wfs.append(wf)
        transforms.append(acc.transform)

    return ensemble_optimization.optimize_ensemble(
        wfs,
        configs,
        transforms,
        hdf_file=output,
        enacc=enacc,
        method=method,
        nodal_cutoff=nodal_cutoff,
        client=client,
        npartitions=npartitions,
        rng=rng,
        **ensemble_kws,
    )


def generate_accumulators(
    mol, mf, energy=True, rdm1=False, extra_accumulators=None, twist=0
):
    acc = {} if extra_accumulators is None else extra_accumulators

    if hasattr(mf, "kpts") and len(mf.mo_coeff[0][0].shape) < 2:
        mo_coeff = [mf.mo_coeff, mf.mo_coeff]
    elif hasattr(mf.mo_coeff, "shape") and len(mf.mo_coeff.shape) == 2:
        mo_coeff = [mf.mo_coeff, mf.mo_coeff]
    else:
        mo_coeff = mf.mo_coeff

    if energy:
        if "energy" in acc.keys():
            raise Exception("Found energy in extra_accumulators and energy is True")
        acc["energy"] = pyqmc.observables.accumulators.EnergyAccumulator(mol)
    if rdm1:
        if hasattr(mol, "a"):
            from pyqmc.pbc.twists import create_supercell_twists

            kinds = create_supercell_twists(mol, mf)["primitive_ks"][twist]
            kpts = mf.kpts[kinds]
            mo_coeff = [
                [mo_coeff[0][k] for k in kinds],
                [mo_coeff[1][k] for k in kinds],
            ]
        else:
            kpts = None

        if "rdm1_up" in acc.keys() or "rdm1_down" in acc.keys():
            raise Exception(
                "Found rdm1_up or rdm1_down in extra_accumulators and rdm1 is True"
            )
        acc["rdm1_up"] = obdm.OBDMAccumulator(
            mol, orb_coeff=mo_coeff[0], spin=0, kpts=kpts
        )
        acc["rdm1_down"] = obdm.OBDMAccumulator(
            mol, orb_coeff=mo_coeff[1], spin=1, kpts=kpts
        )

    return acc


def VMC(
    dft_checkfile,
    output,
    nconfig=1000,
    ci_checkfile=None,
    load_parameters=None,
    S=None,
    jastrow_kws=None,
    slater_kws=None,
    accumulators=None,
    target_root=0,
    rng=None,
    **vmc_kws,
):
    """target_root selects the CI root in ci_checkfile. If load_parameters came
    from ENSEMBLE_OPTIMIZE, it also selects which state's parameters are read."""
    rng = pyqmc.rng.get_rng(rng)
    vmc_kws["hdf_file"] = output
    wf, configs, acc = initialize_qmc_objects(
        dft_checkfile,
        nconfig=nconfig,
        ci_checkfile=ci_checkfile,
        load_parameters=load_parameters,
        S=S,
        jastrow_kws=jastrow_kws,
        slater_kws=slater_kws,
        accumulators=accumulators,
        target_root=target_root,
        rng=rng,
    )

    pyqmc.method.mc.vmc(wf, configs, accumulators=acc, rng=rng, **vmc_kws)


def DMC(
    dft_checkfile,
    output,
    nconfig=1000,
    ci_checkfile=None,
    load_parameters=None,
    S=None,
    jastrow_kws=None,
    slater_kws=None,
    accumulators=None,
    target_root=0,
    rng=None,
    **dmc_kws,
):
    """target_root selects the CI root in ci_checkfile. If load_parameters came
    from ENSEMBLE_OPTIMIZE, it also selects which state's parameters are read."""
    rng = pyqmc.rng.get_rng(rng)
    dmc_kws["hdf_file"] = output
    wf, configs, acc = initialize_qmc_objects(
        dft_checkfile,
        nconfig=nconfig,
        ci_checkfile=ci_checkfile,
        load_parameters=load_parameters,
        S=S,
        jastrow_kws=jastrow_kws,
        slater_kws=slater_kws,
        accumulators=accumulators,
        target_root=target_root,
        rng=rng,
    )

    dmc.rundmc(wf, configs, accumulators=acc, rng=rng, **dmc_kws)


def initialize_qmc_objects(
    dft_checkfile,
    nconfig=1000,
    load_parameters=None,
    ci_checkfile=None,
    S=None,
    jastrow_kws=None,
    slater_kws=None,
    accumulators=None,
    opt_wf=False,
    target_root=0,
    load_jastrow_only=False,
    nodal_cutoff=1e-3,
    rng=None,
):
    """Build the wave function, initial configurations, and accumulators.

    target_root selects the CI root that sets the determinant expansion, and the
    state read from load_parameters if that file came from ensemble optimization.
    If load_jastrow_only is True, the Slater parameters from load_parameters are
    not read, so the determinant expansion stays as given by the CI root."""
    if ci_checkfile is None:
        if target_root != 0:
            raise ValueError("target_root requires a ci_checkfile with several roots.")
        mol, mf = pyscftools.recover_pyscf(dft_checkfile)
        mc = None
    else:
        mol, mf, mc = pyscftools.recover_pyscf(dft_checkfile, ci_checkfile=ci_checkfile)
        if not hasattr(mc.ci, "shape") or len(mc.ci.shape) == 3:
            if target_root >= len(mc.ci):
                raise ValueError(f"{ci_checkfile} holds {len(mc.ci)} CI roots, so it has no root {target_root}.")
            mc.ci = mc.ci[target_root]
        elif target_root != 0:
            raise ValueError(f"{ci_checkfile} holds a single CI root, so it has no root {target_root}.")

    if S is not None:
        mol = supercell.get_supercell(mol, np.asarray(S))

    wf, to_opt = wftools.generate_wf(
        mol, mf, mc=mc, jastrow_kws=jastrow_kws, slater_kws=slater_kws
    )
    if load_parameters is not None:
        if load_jastrow_only:
            # generate_wf puts the Slater determinant first, under the wf1 prefix.
            wftools.read_wf(wf, load_parameters, skip_prefixes=("wf1",))
        else:
            wftools.read_wf(wf, load_parameters, state=target_root)

    configs = pyqmc.method.mc.initial_guess(mol, nconfig, rng=rng)
    if opt_wf:
        acc = pyqmc.observables.accumulators.gradient_generator(
            mol, wf, to_opt, nodal_cutoff=nodal_cutoff
        )
    else:
        if accumulators is None:
            accumulators = {}
        if slater_kws is not None and "twist" in slater_kws.keys():
            twist = slater_kws["twist"]
        else:
            twist = 0
        acc = generate_accumulators(mol, mf, twist=twist, **accumulators)

    return wf, configs, acc


def read_opt(fname):
    with h5py.File(fname) as f:
        return pd.DataFrame(
            {
                "energy": f["energy"][...],
                "iteration": f["iteration"][...],
                "error": f["energy_error"][...],
                "fname": [fname] * len(f["energy"]),
            }
        )


def read_mc_output(
    fname,
    warmup=1,
    reblock=None,
    exclude_keys=("configs", "weights", "block", "nconfig", "wrap"),
):
    """Average the blocks of a VMC or DMC output file after `warmup` blocks.

    Returns a dictionary with the mean of each quantity k and its standard error
    k_err. For an energy accumulator, whose keys include total and total_sq, it
    also gives the variance of the local energy, total_var = <total_sq> - |<total>|^2,
    under the accumulator's prefix (for example energytotal_var).
    """
    ret = {"fname": fname, "warmup": warmup, "reblock": reblock}
    with h5py.File(fname, "r") as f:
        for k in f.keys():
            if k not in exclude_keys:
                vals = f[k][warmup:]
                if reblock is not None:
                    vals = pyqmc.reblock.reblock(vals, reblock)
                ret[k] = np.mean(vals, axis=0)
                ret[k + "_err"] = scipy.stats.sem(vals, axis=0)
    for k in list(ret):
        if k.endswith("total_sq") and k[: -len("_sq")] in ret:
            total = k[: -len("_sq")]
            ret[total + "_var"] = ret[k] - np.abs(ret[total]) ** 2
    return ret
