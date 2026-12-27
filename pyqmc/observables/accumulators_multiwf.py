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
from pyqmc.wf.concatenatewf import as_multiwf, single_wfs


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


class EnergyAccumulatorMultipleWF:
    """ """

    def __init__(self, enacc, offset=0):
        """ """
        self.enacc = enacc
        self._offset = offset

    def avg(self, configs, wf, weights: np.ndarray):
        """
        weights: [nwf, nwf, configs]
        wf: multi-wf object, or list of nwf wave functions
        configs: PeriodicConfigs or OpenConfigs object
        Returns: {key: [nwf, nwf]}

        """
        energies = self.enacc(configs, as_multiwf(wf))  # {key: (nwf, nconf)}
        weighted_dat = {}
        nconfig = configs.configs.shape[0]
        for k, en in energies.items():
            weighted_dat[k] = np.einsum("jc,ijc->ij", en-self._offset, weights) / nconfig
        weighted_dat['offset'] = self._offset
        return weighted_dat

    def keys(self):
        return self.enacc.keys()

    def shapes(self):
        """
        Note that the shapes here do not include the number of wave functions.
        """
        return self.enacc.shapes()
    

class AdaptSingleAccumulator:
    """ """

    def __init__(self, acc):
        """ """
        self.acc = acc

    def avg(self, configs, wf, weights: np.ndarray):
        """
        weights: [nwf, nwf, configs]
        wf: multi-wf object, or list of nwf wave functions; the single-wf accumulator
            is called on each state (see pyqmc.wf.concatenatewf.single_wfs)
        configs: PeriodicConfigs or OpenConfigs object
        Returns: {key: [nwf, nwf]}

        """
        quantities = invert_list_of_dicts([self.acc(configs, w) for w in single_wfs(wf)])
        weighted_dat = {}
        nconfig = configs.configs.shape[0]
        for k, en in quantities.items():
            weighted_dat[k] = np.einsum("jc,ijc->ij", en, weights) / nconfig
        return weighted_dat

    def keys(self):
        return self.acc.keys()

    def shapes(self):
        """
        Note that the shapes here do not include the number of wave functions.
        """
        return self.acc.shapes()