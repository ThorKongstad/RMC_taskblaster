import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from . import sanitize, folder_exist, update_db, Row_descriptor
from .calculator_prepare import calculation_setter

import taskblaster as tb
from ase.optimize import BFGS
from ase.parallel import parprint, world, barrier


@tb.workflow
class Opt_RMC_Workflow(Row_descriptor):
    @tb.task(tags={'calculation'})
    def run_optimisation(self, fmax: float = 0.03):
        return tb.node(optimise, row_describ=self.as_dict(), fmax=fmax)

    @tb.task(tags={'organise'})
    def write_opt_result(self):
        return tb.node(write_opt_result, row_describ=self.as_dict(), opt_output=self.run_optimisation)


def optimise(row_describ, fmax: float = 0.03):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)
    parprint(f'outstd of opt calculation for db entry {row_describ.db_id} with structure: {row_describ.structure_str}, adsorbate: {row_describ.adsorbate_str} and functional: {row_describ.xc}')

    functional_folder = sanitize(row_describ.xc) + ('_D4' if row_describ.dftd4 else '')
    if world.rank == 0: folder_exist(functional_folder)

    row_describ.atoms.calc['txt'] = f'{functional_folder}/opt_id{row_describ.db_id}_{row_describ.structure_str}_{row_describ.adsorbate_str}.txt'

    calculation_setter(row_describ.atoms, row_describ)

    dyn = BFGS(row_describ.atoms, trajectory=None)
    dyn.run(fmax=fmax)

    results = {k: v for k, v in atoms.calc.results.items() if k in ('energy', 'forces', 'charges')}

    return row_describ.atoms, results


def write_opt_result(row_describ, opt_output):
    row_dc = make_dataclass('Row_descriptor_dc', list(row_describ.keys()))(**row_describ)

    atoms, results = opt_output
    atoms.calc = SinglePointCalculator(atoms, **results)

    update_db(db_dir=row_dc.db_path, db_update_args=dict(id=row_dc.db_id, atoms=atoms, relaxed=True, vibration=False, vib_en=False))

