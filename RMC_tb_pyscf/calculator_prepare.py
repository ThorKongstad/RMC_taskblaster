import os
from dftd4.ase import DFTD4
from ase.calculators.mixing import SumCalculator
#from pyscf.pbc import dft, gto
from pyscf import gto, dft
from pyscf.pbc.tools.pyscf_ase import PySCF, cell_from_ase, ase_atoms_to_pyscf


def get_slurm_resources(safety_factor=0.95):
    """Resources Slurm granted this job: (max_memory_mb, ncpus).

    Falls back to physical node RAM / os.cpu_count() if no Slurm env
    vars are present (e.g. running interactively).
    """
    # --- CPUs ---
    ncpus_raw = os.environ.get("SLURM_CPUS_PER_TASK") \
                or os.environ.get("SLURM_JOB_CPUS_PER_NODE")
    if ncpus_raw is not None:
        # SLURM_JOB_CPUS_PER_NODE can be "4(x2)" style for multi-node jobs
        ncpus = int(ncpus_raw.split("(")[0])
    else:
        ncpus = os.cpu_count() or 1

    # --- Memory ---
    mem_per_node = os.environ.get("SLURM_MEM_PER_NODE")
    if mem_per_node is not None:
        total_mb = int(mem_per_node)
    else:
        mem_per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
        if mem_per_cpu is not None:
            total_mb = int(mem_per_cpu) * ncpus
        else:
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            total_mb = kb // 1024

    max_memory_mb = int(total_mb * safety_factor)
    return ncpus, max_memory_mb


def calculation_setter(atoms, row_dc, txt=None):
    cp = row_dc.calc_params
    sym = cp.get('symmetry', True)  # on by default, so Opt gets it
    sym = False if sym in (False, 'off') else True  # Vib passes 'off'
    ncpus, max_mem_mb = get_slurm_resources()
    mol = gto.M(atom=ase_atoms_to_pyscf(atoms), unit='Angstrom', basis=cp['basis'],
                spin=cp['spin'], charge=cp.get('charge', 0), symmetry=sym,
                verbose=4, output=txt, max_memory=max_mem_mb)
    method = dft.UKS(mol, xc=cp['xc'])
    if (s := cp.get('solvent')) is not None:
        method = method.PCM()
        method.with_solvent.method = s['method']
        method.with_solvent.eps = s['eps']
    method.chkfile = None
    calc = PySCF(atoms=atoms, method=method)
    if row_dc.dftd4: calc = SumCalculator([DFTD4(method=cp['xc']), calc])
    atoms.calc = calc
