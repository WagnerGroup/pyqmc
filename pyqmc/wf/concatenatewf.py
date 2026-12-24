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

r"""Multi-wave-function objects: several states evaluated as one object.

A multi-wf object has an attribute ``nwf`` and the same methods as a single
wave function, with a leading wf axis on every result:

==========================  ====================================================
method                      returns
==========================  ====================================================
``recompute``, ``value``    phase, log value: (nwf, nconf) each
``gradient``                (nwf, 3, nconf)
``gradient_value``          (nwf, 3, nconf), (nwf, nconf), saved values
``gradient_laplacian``      (nwf, 3, nconf), (nwf, nconf)
``testvalue``               (nwf, nconf[, naip]), saved values
``testvalue_many``          (nwf, nconf, ne)
``updateinternals``         as for a single wave function
``log_norm``                (nwf,)
==========================  ====================================================

The axis is present even when ``nwf`` is 1. A single wave function has no
``nwf`` attribute and no wf axis.

:class:`ConcatenateWF` makes a multi-wf object from a list of single wave
functions. :class:`SelectWF` makes a single wave function from one state of a
multi-wf object.
"""

import numpy as np

from pyqmc.wf.multiplywf import Parameters, is_multiwf
from pyqmc.wf.norm import can_set_norm


def leading_shape(wf):
    """The axes wf puts in front of per-configuration results: () for a single wave
    function, (nwf,) for a multi-wf object."""
    return (wf.nwf,) if is_multiwf(wf) else ()


def require_single_wf(wf, method, optimizes=False):
    """Raise ValueError if wf is a multi-wf object.

    :parameter method: name of the caller, for the message
    :parameter optimizes: whether the caller needs parameter gradients, which
        multi-wf objects do not provide yet
    """
    if not is_multiwf(wf):
        return
    hint = "multi-wf objects cannot be optimized yet" if optimizes else "use SelectWF(wf, i) for state i"
    raise ValueError(
        f"{method} takes a single wave function, not a multi-wf object with {wf.nwf} states; {hint}. "
        "pyqmc.method.sample_many.sample_overlap samples all states together."
    )


def as_multiwf(wf):
    """wf as a multi-wf object.

    A multi-wf object is returned unchanged. A list or tuple of single wave
    functions is wrapped in :class:`ConcatenateWF`, and so is a single wave
    function, as one state.
    """
    if is_multiwf(wf):
        return wf
    if isinstance(wf, (list, tuple)):
        return ConcatenateWF(wf)
    return ConcatenateWF([wf])


def single_wfs(wf):
    """One single wave function per state of wf, for code that handles one state at a time.

    :parameter wf: anything :func:`as_multiwf` accepts
    :returns: the components of a :class:`ConcatenateWF`, otherwise a
        :class:`SelectWF` view of each state
    """
    wf = as_multiwf(wf)
    if isinstance(wf, ConcatenateWF):
        return wf.components
    return [SelectWF(wf, i) for i in range(wf.nwf)]


class ConcatenateWF:
    """A multi-wf object made of independent single wave functions.

    Each method calls every component, so the cost is the sum of the components'
    costs; nothing is shared between them. Parameters are prefixed as by
    :class:`~pyqmc.wf.multiplywf.Parameters`: ``wf1...`` for the first component,
    ``wf2...`` for the second, and so on.
    """

    def __init__(self, wfs):
        """:parameter wfs: list of single wave functions"""
        self.components = list(wfs)
        if len(self.components) == 0:
            raise ValueError("ConcatenateWF needs at least one wave function")
        for i, wf in enumerate(self.components):
            if is_multiwf(wf):
                raise ValueError(f"component {i} is a multi-wf object; ConcatenateWF takes single wave functions")
        self.nwf = len(self.components)
        self.parameters = Parameters([wf.parameters for wf in self.components])
        iscomplex = any(wf.dtype == complex for wf in self.components)
        self.dtype = complex if iscomplex else float

    def recompute(self, configs):
        phase, logval = zip(*[wf.recompute(configs) for wf in self.components])
        return np.stack(phase), np.stack(logval)

    def value(self):
        phase, logval = zip(*[wf.value() for wf in self.components])
        return np.stack(phase), np.stack(logval)

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        if saved_values is None:
            saved_values = [None] * self.nwf
        for wf, saved in zip(self.components, saved_values):
            wf.updateinternals(e, epos, configs, mask=mask, saved_values=saved)

    def gradient(self, e, epos):
        return np.stack([wf.gradient(e, epos) for wf in self.components])

    def gradient_value(self, e, epos):
        grad, val, saved = zip(*[wf.gradient_value(e, epos) for wf in self.components])
        return np.stack(grad), np.stack(val), list(saved)

    def gradient_laplacian(self, e, epos):
        grad, lap = zip(*[wf.gradient_laplacian(e, epos) for wf in self.components])
        return np.stack(grad), np.stack(lap)

    def testvalue(self, e, epos, mask=None):
        val, saved = zip(*[wf.testvalue(e, epos, mask=mask) for wf in self.components])
        return np.stack(val), list(saved)

    def testvalue_many(self, e, epos, mask=None):
        return np.stack([wf.testvalue_many(e, epos, mask=mask) for wf in self.components])

    def pgradient(self, keys=None):
        raise NotImplementedError(
            "pgradient is not defined for multi-wf objects yet; call it on .components[i]"
        )

    def can_set_norm(self):
        return all(can_set_norm(wf) for wf in self.components)

    def log_norm(self):
        """:returns: (nwf,) log_norm of each component"""
        return np.array([wf.log_norm() for wf in self.components])

    def set_log_norm(self, log_norm):
        """:parameter log_norm: (nwf,) values, one per component"""
        log_norm = np.asarray(log_norm, dtype=float)
        if log_norm.shape != (self.nwf,):
            raise ValueError(f"expected {self.nwf} values, got shape {log_norm.shape}")
        for wf, value in zip(self.components, log_norm):
            wf.set_log_norm(value)


class SelectWF:
    """State `index` of a multi-wf object, as a single wave function.

    This is a view: it holds the multi-wf object itself, not a copy, and every
    call evaluates all of its states and returns one. Updating it updates the
    multi-wf object. ``parameters`` are those of the whole multi-wf object.
    """

    def __init__(self, wf, index):
        if not is_multiwf(wf):
            raise ValueError("SelectWF takes a multi-wf object")
        if not -wf.nwf <= index < wf.nwf:
            raise IndexError(f"state {index} out of range for {wf.nwf} states")
        self.wf = wf
        self.index = index % wf.nwf
        self.parameters = wf.parameters
        self.dtype = wf.dtype

    def recompute(self, configs):
        phase, logval = self.wf.recompute(configs)
        return phase[self.index], logval[self.index]

    def value(self):
        phase, logval = self.wf.value()
        return phase[self.index], logval[self.index]

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        self.wf.updateinternals(e, epos, configs, mask=mask, saved_values=saved_values)

    def gradient(self, e, epos):
        return self.wf.gradient(e, epos)[self.index]

    def gradient_value(self, e, epos):
        grad, val, saved = self.wf.gradient_value(e, epos)
        return grad[self.index], val[self.index], saved

    def gradient_laplacian(self, e, epos):
        grad, lap = self.wf.gradient_laplacian(e, epos)
        return grad[self.index], lap[self.index]

    def testvalue(self, e, epos, mask=None):
        val, saved = self.wf.testvalue(e, epos, mask=mask)
        return val[self.index], saved

    def testvalue_many(self, e, epos, mask=None):
        return self.wf.testvalue_many(e, epos, mask=mask)[self.index]

    def pgradient(self, keys=None):
        raise NotImplementedError("pgradient is not defined for multi-wf objects yet")

    def can_set_norm(self):
        return can_set_norm(self.wf)

    def log_norm(self):
        return float(self.wf.log_norm()[self.index])

    def set_log_norm(self, log_norm):
        """Set this state's log_norm, leaving the other states'."""
        values = np.array(self.wf.log_norm(), dtype=float)
        values[self.index] = log_norm
        self.wf.set_log_norm(values)
