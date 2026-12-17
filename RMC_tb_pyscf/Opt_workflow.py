import pathlib
import sys
import os
from dataclasses import make_dataclass

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from . import sanitize, folder_exist, update_db, Row_descriptor
from .calculator_prepare import calculation_setter
from .error_handlers import SCFNotConverged

import taskblaster as tb
from ase.optimize import BFGS
from ase.parallel import parprint, world, barrier
from ase.calculators.singlepoint import SinglePointCalculator


@tb.workflow
class Opt_RMC_Workflow(Row_descriptor):
    @tb.task(tags={'calculation'}, error_handlers=SCFNotConverged())
    def run_optimisation(self, fmax: float = 0.03):
        return tb.node(optimise, row_describ=self.as_dict(), fmax=fmax)

    @tb.task(tags={'organise'})
    def write_opt_result(self):
        return tb.node(write_opt_result, row_describ=self.as_dict(), opt_output=self.run_optimisation)


def optimise(row_describ, fmax: float = 0.03):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)
    parprint(f'outstd of opt calculation for db entry {row_dc.db_id} with structure: {row_dc.structure_str}, adsorbate: {row_dc.adsorbate_str} and functional: {row_dc.xc}')

    functional_folder = os.path.dirname(row_dc.db_path) + '/' + sanitize(row_dc.xc) + ('_D4' if row_dc.dftd4 else '')
    if world.rank == 0: folder_exist(folder_name=os.path.basename(functional_folder), path=os.path.dirname(functional_folder))
    barrier()
    txt = f'{functional_folder}/opt_id{row_dc.db_id}_{row_dc.structure_str}_{row_dc.adsorbate_str}.txt'

    calculation_setter(row_dc.atoms, row_dc, txt)

    dyn = BFGS(row_dc.atoms, trajectory=None)
    dyn.run(fmax=fmax)

    results = {k: v for k, v in row_dc.atoms.calc.results.items() if k in ('energy', 'forces', 'charges')}

    return row_dc.atoms, results


def write_opt_result(row_describ, opt_output):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)

    atoms, results = opt_output
    atoms.calc = SinglePointCalculator(atoms, **results)

    update_db(db_dir=row_dc.db_path, db_update_args=dict(id=row_dc.db_id, atoms=atoms, relaxed=True, vibration=False, vib_en=False))

