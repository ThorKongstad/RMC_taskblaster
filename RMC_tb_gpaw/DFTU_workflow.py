import json
import pathlib
import sys
import os
from copy import deepcopy
from dataclasses import make_dataclass

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from . import sanitize, folder_exist, update_db, Row_descriptor
from .calculator_prepare import calculation_setter

import taskblaster as tb
from ase.parallel import parprint, world, barrier

# U is the Dudarev U_eff in eV on the d channel. Moments are total magnetic moments
# in mu_B (Fe(II): LS / IS / HS); change them for the dimer systems.
U_VALUES = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
TOTAL_MOMENTS = (0.0, 2.0, 4.0)
U_ELEMENTS = ('Co', 'Fe', 'Mn', 'Ni', 'Cu')


@tb.workflow
class DFTU_RMC_Workflow(Row_descriptor):
    relaxed_atoms = tb.var()

    @tb.task(tags={'calculation'})
    def run_dftu_scan(self):
        return tb.node(calc_dftu_scan, row_describ=self.as_dict(), atoms=self.relaxed_atoms, total_moments=list(TOTAL_MOMENTS), u_values=list(U_VALUES))

    @tb.task(tags={'organise'})
    def write_dftu_result(self):
        return tb.node(dftu_to_db, row_describ=self.as_dict(), dftu_done=self.run_dftu_scan, db_dir=self.db_path)


def calc_dftu_scan(row_describ, atoms, total_moments, u_values):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)
    parprint(f'outstd of DFT+U scan for db entry {row_dc.db_id} with structure: {row_dc.structure_str}, adsorbate: {row_dc.adsorbate_str} and functional: {row_dc.xc}')

    dftu_folder, file_name = dftu_setup(row_dc)
    if world.rank == 0:
        folder_exist(folder_name=os.path.basename(dftu_folder), path=os.path.dirname(dftu_folder))
    barrier()  # folder must exist before any rank opens txt

    u_at = [i for i, at in enumerate(atoms) if at.symbol in U_ELEMENTS]
    assert len(u_at) > 0
    u_symbols = {atoms[i].symbol for i in u_at}

    runs = []
    for total_moment in total_moments:
        moments = [0.] * len(atoms)
        for i in u_at:  # fixmagmom pins the total, the split is only the initial guess
            moments[i] = total_moment / len(u_at)

        for U in u_values:
            tag = f'{file_name}_M{total_moment:.0f}_U{u_tag(U)}'
            cache = pathlib.Path(f'{dftu_folder}/{tag}.json')
            if cache.exists():  # finished before a walltime kill, skip
                runs.append(json.loads(cache.read_text()))
                continue

            atoms_u = atoms.copy()
            atoms_u.set_initial_magnetic_moments(moments)

            calc_params = deepcopy(row_dc.calc_params)
            calc_params.update({
                # same protocol for U=0 and U>0, so the difference is purely the Hubbard term;
                # 0.1 eV assumed to match the width of the original runs
                'occupations': {'name': 'fermi-dirac', 'width': 0.1, 'fixmagmom': True},
                'convergence': {**calc_params.get('convergence', {}), 'energy': 1e-6, 'density': 1e-5},  # default energy tol is too loose for meV deltas
            })
            if U > 0:
                calc_params['setups'] = {**calc_params.get('setups', {}), **{el: f':d,{U}' for el in u_symbols}}

            calculation_setter(atoms=atoms_u, calc_params=calc_params, dftd4_bool=False,
                               txt=f'{dftu_folder}/{tag}.txt')

            energy = float(atoms_u.get_potential_energy())
            m_atoms = atoms_u.get_magnetic_moments()
            run = dict(U=float(U), M=float(total_moment), energy=energy,
                       m_total=float(atoms_u.get_magnetic_moment()),
                       m_metal=[float(m_atoms[i]) for i in u_at])

            if world.rank == 0:
                cache.write_text(json.dumps(run))
            barrier()
            runs.append(run)

    return dict(id=row_dc.db_id, runs=runs)  # small, all ranks identical


def dftu_to_db(row_describ, dftu_done, db_dir):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)

    runs = dftu_done['runs']
    scan = {}  # data['dftu_scan'][f'M{moment}'][f'U{U}'] = result of that run, string keys only
    for run in runs:
        scan.setdefault(f'M{run["M"]:.0f}', {})[f'U{u_tag(run["U"])}'] = dict(energy=run['energy'], m_total=run['m_total'], m_metal=run['m_metal'])
    result = dict(id=row_dc.db_id, data={'dftu_scan': scan})  # every (M, U) run; ase merges data keys, other entries untouched
    for U in sorted({run['U'] for run in runs}):
        best = min((run for run in runs if run['U'] == U), key=lambda run: run['energy'])  # spin state can switch with U
        result[f'dftu_E_U{u_tag(U)}'] = best['energy']
        result[f'dftu_M_U{u_tag(U)}'] = best['M']
    update_db(db_dir=db_dir, db_update_args=result)


def dftu_setup(row_dc):
    dftu_folder = os.path.dirname(row_dc.db_path) + '/' + sanitize(row_dc.xc) + '/DFTU'
    file_name = f'dftu_id{row_dc.db_id}_{row_dc.structure_str}_{row_dc.adsorbate_str}'
    return dftu_folder, file_name


def u_tag(U):
    return f'{U:.1f}'.replace('.', 'p')  # ase db keys cannot contain '.'


# --- for adsorption_energy.py, not used by the workflow ---------------------
def dftu_shift(row, U):
    """U-induced energy shift of one row, each end in its own lowest spin state."""
    return row.get(f'dftu_E_U{u_tag(U)}') - row.get(f'dftu_E_U{u_tag(0.0)}')


def dftu_adsorption_correction(row_ads, row_bare, U):
    """Add to the adsorption free energy of row_ads (reference: row_bare)."""
    return dftu_shift(row_ads, U) - dftu_shift(row_bare, U)