"""TaskBlaster error handlers for the PySCF branch.

SCFNotConverged: when a calculation task dies with PySCF's "... not converged" RuntimeError
(raised by pyscf.pbc.tools.pyscf_ase when the SCF fails), re-run the task with a more
conservative SCF recipe taken from SCF_LADDER, one rung per attempt.

Only convergence-path keys are ever changed (SAFE_KEYS). xc, basis, spin, charge, grid_level,
conv_tol, solvent, ... are never touched, so a retried task answers the same question as the
first attempt. A different guess/level shift can still land in a different SCF solution at
the same spin, so check the log (<S^2>, energy) of rows that needed the later rungs.

A handler cannot catch a crash that kills the process (segfault, OOM kill, time limit):
the worker is gone before the Warden runs.
"""
from taskblaster import ErrorHandler
from taskblaster.handler import ExceptionData, Outcome, SkipHandlingOutcome, UpdateTaskOutcome

SAFE_KEYS = {'init_guess', 'level_shift', 'damp', 'diis_start_cycle', 'diis_space', 'max_cycle'}

# Each rung is merged over the calc_params of the previous attempt (later rungs override).
# Rung 0 keeps the huckel guess and only changes how the iterations start, to stay in the same basin.
# These are heuristics for open-shell Fe/macrocycle SCFs, not tuned values: reorder them as the
# results come in. Append {'newton': True, ...} once build_calculator accepts such a key.
SCF_LADDER = [
    {'damp': 0.5, 'diis_start_cycle': 5, 'diis_space': 12, 'max_cycle': 300},
    {'init_guess': 'vsap', 'level_shift': 0.5, 'damp': 0.5, 'diis_start_cycle': 8, 'max_cycle': 400},
    {'init_guess': 'minao', 'level_shift': 0.2, 'damp': 0.7, 'diis_start_cycle': 10, 'diis_space': 16, 'max_cycle': 500},
]

for _rung in SCF_LADDER:
    assert set(_rung) <= SAFE_KEYS, f'unsafe keys in SCF_LADDER: {set(_rung) - SAFE_KEYS}'


class SCFNotConverged(ErrorHandler):
    """Retry a task whose SCF did not converge, with the next rung of SCF_LADDER."""

    def __init__(self, max_attempts: int = len(SCF_LADDER)):
        super().__init__(max_attempts=max_attempts)

    @staticmethod
    def is_scf_failure(exception_data: ExceptionData) -> bool:
        return exception_data.name == 'RuntimeError' and 'not converged' in exception_data.info

    def handle(self, handler_data, loaded_task, exception_data: ExceptionData) -> Outcome:
        if not self.is_scf_failure(exception_data):
            return SkipHandlingOutcome(exception_data)

        attempt = handler_data.count
        if attempt >= min(self.max_attempts, len(SCF_LADDER)):
            return SkipHandlingOutcome(exception_data)      # ladder exhausted: task is marked failed

        row = dict(loaded_task.kwargs['row_describ'])
        params = {**row['calc_params'], **SCF_LADDER[attempt]}
        row['calc_params'] = params
        loaded_task.kwargs['row_describ'] = row

        handler_data.updated_params.append(params)          # shown by `tb view`
        return UpdateTaskOutcome(loaded_task, exception_data, handler_data)