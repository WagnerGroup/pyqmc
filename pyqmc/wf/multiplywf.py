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
from pyqmc.wf.norm import can_set_norm


def is_multiwf(wf):
    """Whether wf is a multi-wf object, whose results carry a leading wf axis; see
    pyqmc.wf.concatenatewf."""
    return hasattr(wf, "nwf")


def split_keys(keys, nwf):
    """Split parameter names prefixed as by :class:`Parameters` ("wf1...", "wf2...") into the
    names for each of the nwf wave functions. None (all parameters) stays None for each."""
    if keys is None:
        return [None] * nwf
    split = [set() for _ in range(nwf)]
    for k in keys:
        split[int(k[2]) - 1].add(k[3:])
    return split


class Parameters:
    def __init__(self, dicts):
        self.data = {}
        self.wf_count = len(dicts)
        for i, d in enumerate(dicts):
            self.data["wf" + str(i + 1)] = d

    def __setitem__(self, idx, value):
        k1 = idx[0:3]
        k2 = idx[3:]
        self.data[k1][k2] = value

    def __getitem__(self, idx):
        k1 = idx[0:3]
        k2 = idx[3:]
        return self.data[k1][k2]

    def __delitem__(self, idx):
        k1 = idx[0:3]
        k2 = idx[3:]
        del self.data[k1][k2]

    def __iter__(self):
        for i in range(self.wf_count):
            k1 = "wf" + str(i + 1)
            for k2 in self.data[k1].keys():
                yield k1 + k2

    def __len__(self):
        return sum(len(i) for i in self.data)

    def items(self):
        for i in range(self.wf_count):
            k1 = "wf" + str(i + 1)
            for k2 in self.data[k1].keys():
                yield k1 + k2, self.data[k1][k2]

    def __repr__(self):
        return "WFmerger: " + self.data.__repr__()

    def keys(self):
        for i in range(self.wf_count):
            k1 = "wf" + str(i + 1)
            for k2 in self.data[k1].keys():
                yield k1 + k2

    def values(self):
        for i in range(self.wf_count):
            k1 = "wf" + str(i + 1)
            for k2 in self.data[k1].keys():
                yield self.data[k1][k2]


def _broadcast(arrays):
    """Stack factor results on a new leading axis, broadcasting a single wave
    function's results against a multi-wf object's leading wf axis."""
    return np.array(np.broadcast_arrays(*arrays))


class MultiplyWF:
    """
    A general representation of a wavefunction as a product of multiple wf_factors

    Factors may be multi-wf objects (see :mod:`pyqmc.wf.concatenatewf`). If any is,
    the product is a multi-wf object with the same number of states: a single
    wave function factor, such as a Jastrow, multiplies every state, and two
    multi-wf factors multiply state by state, so they must have the same nwf.
    """

    def __init__(self, *wf_factors, norm_factor=None):
        """
        :parameter wf_factors: the wave functions to multiply
        :parameter int norm_factor: index of the factor that sets the norm of the
            product (see pyqmc.wf.norm). Defaults to the first factor that can; for a
            multi-wf product, the first multi-wf factor that can.
        """
        self.wf_factors = [*wf_factors]
        self.parameters = Parameters([wf.parameters for wf in wf_factors])
        iscomplex = bool(sum(wf.dtype == complex for wf in wf_factors))
        self.dtype = complex if iscomplex else float

        nwf = {wf.nwf for wf in wf_factors if is_multiwf(wf)}
        if len(nwf) > 1:
            raise ValueError(f"multi-wf factors have different numbers of states: {sorted(nwf)}")
        multi = len(nwf) == 1
        if multi:
            self.nwf = nwf.pop()

        def can_be_norm_factor(wf):
            return can_set_norm(wf) and (is_multiwf(wf) or not multi)

        if norm_factor is None:
            norm_factor = next((i for i, wf in enumerate(wf_factors) if can_be_norm_factor(wf)), None)
        elif not can_set_norm(wf_factors[norm_factor]):
            raise ValueError(f"factor {norm_factor} cannot set its norm")
        elif not can_be_norm_factor(wf_factors[norm_factor]):
            raise ValueError(f"factor {norm_factor} has one state; it cannot set the norms of {self.nwf} states")
        self.norm_factor = norm_factor

    def can_set_norm(self):
        return self.norm_factor is not None

    def log_norm(self):
        """The sum of the factors' log_norm values; (nwf,) for a multi-wf product."""
        return sum(wf.log_norm() for wf in self.wf_factors if can_set_norm(wf))

    def set_log_norm(self, log_norm):
        """Set the total log_norm through the norm factor, leaving the others."""
        setter = self.wf_factors[self.norm_factor]
        setter.set_log_norm(setter.log_norm() + log_norm - self.log_norm())

    def recompute(self, configs):
        signs = np.ones(len(configs.configs))
        vals = np.zeros(len(configs.configs))
        for wf in self.wf_factors:
            results = wf.recompute(configs)
            signs = signs * results[0]
            vals = vals + results[1]
        return signs, vals

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        if saved_values is None:
            saved_values = [None] * len(self.wf_factors)
        for wf, saved_val in zip(self.wf_factors, saved_values):
            wf.updateinternals(e, epos, configs, mask=mask, saved_values=saved_val)

    def value(self):
        phases, logvals = zip(*[wf.value() for wf in self.wf_factors])
        results = _broadcast(phases + logvals)  # one common dtype, as for a single array
        n = len(self.wf_factors)
        return np.prod(results[:n], axis=0), np.sum(results[n:], axis=0)

    def gradient(self, e, epos):
        if len(self.wf_factors) == 2:
            return self.wf_factors[0].gradient(e, epos) + self.wf_factors[1].gradient(e, epos)
        grads = [wf.gradient(e, epos) for wf in self.wf_factors]
        return np.sum(_broadcast(grads), axis=0)

    def testvalue(self, e, epos, mask=None):
        if len(self.wf_factors) == 2:
            t0, s0 = self.wf_factors[0].testvalue(e, epos, mask=mask)
            t1, s1 = self.wf_factors[1].testvalue(e, epos, mask=mask)
            return t0 * t1, (s0, s1)
        testvalues, saved_values = list(
            zip(*[wf.testvalue(e, epos, mask=mask) for wf in self.wf_factors])
        )
        return np.prod(_broadcast(testvalues), axis=0), saved_values

    def testvalue_many(self, e, epos, mask=None):
        if len(self.wf_factors) == 2:
            return self.wf_factors[0].testvalue_many(e, epos, mask=mask) * self.wf_factors[1].testvalue_many(e, epos, mask=mask)
        testvalues = [wf.testvalue_many(e, epos, mask=mask) for wf in self.wf_factors]
        return np.prod(_broadcast(testvalues), axis=0)

    def gradient_value(self, e, epos):
        if len(self.wf_factors) == 2:
            g0, v0, s0 = self.wf_factors[0].gradient_value(e, epos)
            g1, v1, s1 = self.wf_factors[1].gradient_value(e, epos)
            return g0 + g1, v0 * v1, (s0, s1)
        grad_vals = [wf.gradient_value(e, epos) for wf in self.wf_factors]
        grads, vals, saved_values = list(zip(*grad_vals))
        return np.sum(_broadcast(grads), axis=0), np.prod(_broadcast(vals), axis=0), saved_values

    def gradient_laplacian(self, e, epos):
        if len(self.wf_factors) == 2:
            g0, l0 = self.wf_factors[0].gradient_laplacian(e, epos)
            g1, l1 = self.wf_factors[1].gradient_laplacian(e, epos)
            return g0 + g1, l0 + l1 + 2.0 * (g0 * g1).sum(axis=0)
        grad_laps = [wf.gradient_laplacian(e, epos) for wf in self.wf_factors]
        grads, laps = list(zip(*grad_laps))
        grads, laps = _broadcast(grads), _broadcast(laps)
        cross_term = np.zeros(laps[0].shape, dtype=self.dtype)
        nwf = len(self.wf_factors)
        for i in range(nwf):
            for j in range(i + 1, nwf):
                cross_term += np.sum(grads[i] * grads[j], axis=-2)
        return np.sum(grads, axis=0), np.sum(laps, axis=0) + cross_term * 2

    def pgradient(self, keys=None):
        """:parameter keys: the (prefixed) parameter names whose gradients are needed, or None
        for all. Factors may still return gradients that were not requested."""
        if is_multiwf(self):
            raise NotImplementedError("pgradient is not defined for multi-wf objects yet")
        split = split_keys(keys, len(self.wf_factors))
        return Parameters([wf.pgradient(k) for wf, k in zip(self.wf_factors, split)])


def test_parameters():
    dicts = [{"coeff" + str(i): np.random.rand(3)} for i in range(10)]
    p = Parameters(dicts)
    # test len
    assert len(p) == 30
    print("len test passed")
    # test getitem
    assert p["wf2coeff2"].all() == dicts[2]["coeff2"].all()
    print("getitem test passed")
    new_coeff = np.random.rand(5)
    # test setitem
    p["wf2coeff2"] = new_coeff
    assert p["wf2coeff2"].all() == new_coeff.all()
    print("setitem test passed")
