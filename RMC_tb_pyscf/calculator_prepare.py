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
    """Thin adapter: keeps the workflow call sites unchanged."""
    cp = dict(row_dc.calc_params)
    cp.pop('txt', None)
    return build_calculator(atoms, txt=txt, dftd4=row_dc.dftd4, **cp)


def build_calculator(atoms, *, xc, basis, spin, charge=0, symmetry=True, solvent=None,
                     # SCF knobs: None means "leave the PySCF default", so existing rows behave as before
                     conv_tol=None, conv_tol_grad=None, max_cycle=None, init_guess=None,
                     level_shift=None, damp=None, diis_start_cycle=None, diis_space=None,
                     grid_level=None, density_fit=False, lindep=None, verbose=4,
                     mf_attrs=None,          # escape hatch: any other attribute on the mf object
                     txt=None, dftd4=False):
    sym = symmetry not in (False, 'off')
    ncpus, max_mem_mb = get_slurm_resources()

    mol = gto.M(atom=ase_atoms_to_pyscf(atoms), unit='Angstrom', basis=basis,
                spin=spin, charge=charge, symmetry=sym,
                verbose=verbose, output=txt, max_memory=max_mem_mb)
    if lindep is not None: mol.lindep = lindep

    mf = dft.UKS(mol, xc=xc)
    if density_fit:
        mf = mf.density_fit(auxbasis=None if density_fit is True else density_fit)

    scf_opts = dict(conv_tol=conv_tol, conv_tol_grad=conv_tol_grad, max_cycle=max_cycle,
                    init_guess=init_guess, level_shift=level_shift, damp=damp,
                    diis_start_cycle=diis_start_cycle, diis_space=diis_space)
    for k, v in {**scf_opts, **(mf_attrs or {})}.items():
        if v is None: continue
        if not hasattr(mf, k): raise AttributeError(f'UKS object has no attribute {k!r}')
        setattr(mf, k, v)
    if grid_level is not None: mf.grids.level = grid_level
    mf.chkfile = None

    if solvent is not None:
        mf = mf.PCM()
        for k, v in solvent.items():
            if k == 'model': continue       # present in your rows, PCM is implied
            if not hasattr(mf.with_solvent, k): raise AttributeError(f'PCM has no attribute {k!r}')
            setattr(mf.with_solvent, k, v)

    calc = PySCF(atoms=atoms, method=mf)
    if dftd4: calc = SumCalculator([DFTD4(method=xc), calc])
    atoms.calc = calc