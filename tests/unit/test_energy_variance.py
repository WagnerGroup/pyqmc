"""The local energy variance from total_sq equals the variance of the sampled local energies."""

import h5py
import numpy as np

import pyqmc.api as pyq


class LocalEnergies:
    """Saves the local energy of every walker, rather than an average."""

    def __init__(self, mol):
        self.enacc = pyq.EnergyAccumulator(mol)

    def avg(self, configs, wf):
        return {"eloc": self.enacc(configs, wf)["total"]}


def test_vmc_variance(LiH_sto3g_rhf, tmp_path):
    """With one step per block, each block holds the local energies of one step, so
    read_mc_output's variance is the variance of all sampled local energies."""
    mol, mf = LiH_sto3g_rhf
    wf, _ = pyq.generate_wf(mol, mf)
    configs = pyq.initial_guess(mol, 50, rng=1)
    hdf_file = str(tmp_path / "vmc.hdf5")
    accumulators = {"energy": pyq.EnergyAccumulator(mol), "per_walker": LocalEnergies(mol)}
    pyq.vmc(wf, configs, nblocks=20, nsteps_per_block=1, accumulators=accumulators, hdf_file=hdf_file, rng=2)

    out = pyq.read_mc_output(hdf_file, warmup=0)
    with h5py.File(hdf_file, "r") as f:
        eloc = f["per_walkereloc"][...]
    assert eloc.shape == (20, 50)
    np.testing.assert_allclose(out["energytotal"], np.mean(eloc))
    np.testing.assert_allclose(out["energytotal_var"], np.var(eloc), rtol=1e-10)
    assert out["energytotal_var"] > 0


def test_total_sq(LiH_sto3g_rhf):
    mol, mf = LiH_sto3g_rhf
    wf, _ = pyq.generate_wf(mol, mf)
    configs = pyq.initial_guess(mol, 10, rng=1)
    wf.recompute(configs)
    enacc = pyq.EnergyAccumulator(mol)
    d = enacc(configs, wf)
    np.testing.assert_allclose(d["total_sq"], np.abs(d["total"]) ** 2)
    assert set(d) == enacc.keys() == set(enacc.shapes())
