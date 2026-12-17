import pathlib
import sys
import os
from dataclasses import make_dataclass

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from . import sanitize, folder_exist, update_db, Row_descriptor
from .calculator_prepare import calculation_setter
from .error_handlers import SCFNotConverged

import taskblaster as tb
from ase.parallel import parprint, world, barrier


DEFAULT_SOLVENT = {'method': 'IEF-PCM', 'eps': 78.36}    # water; used when calc_params carries no 'solvent'


@tb.workflow
class Solv_RMC_Workflow(Row_descriptor):
    """Solvation correction: one PCM single point on the relaxed vacuum geometry.

    solv_correction = E_solv - E_vac   (eV)
    E_vac is the final energy of the vacuum optimisation (task1_opt), computed with the
    same calc_params apart from the solvent. The solvent model is calc_params['solvent'] if the row has one, else DEFAULT_SOLVENT.
    """
    relaxed_atoms = tb.var()
    E_vac = tb.var()

    @tb.task(tags={'calculation'}, error_handlers=SCFNotConverged())
    def run_solvent_sp(self):
        return tb.node(solvent_single_point, row_describ=self.as_dict(), atoms=self.relaxed_atoms)

    @tb.task(tags={'organise'})
    def write_solv_result(self):
        return tb.node(write_solv_result, row_describ=self.as_dict(), solv=self.run_solvent_sp, E_vac=self.E_vac)


def solvent_single_point(row_describ, atoms):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)
    parprint(f'outstd of solvent single point for db entry {row_dc.db_id} with structure: {row_dc.structure_str}, adsorbate: {row_dc.adsorbate_str} and functional: {row_dc.xc}')

    row_dc.calc_params['solvent'] = row_dc.calc_params.get('solvent') or DEFAULT_SOLVENT

    functional_folder = os.path.dirname(row_dc.db_path) + '/' + sanitize(row_dc.xc) + ('_D4' if row_dc.dftd4 else '')
    if world.rank == 0: folder_exist(folder_name=os.path.basename(functional_folder), path=os.path.dirname(functional_folder))
    barrier()
    txt = f'{functional_folder}/sp_solv_id{row_dc.db_id}_{row_dc.structure_str}_{row_dc.adsorbate_str}.txt'

    calculation_setter(atoms, row_dc, txt)
    return dict(id=row_dc.db_id, energy=float(atoms.get_potential_energy()))


def write_solv_result(row_describ, solv, E_vac):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)
    update_db(db_dir=row_dc.db_path, db_update_args=dict(id=row_dc.db_id, solv_correction=solv['energy'] - float(E_vac)))
