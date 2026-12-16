"""The solver call: a built optimization problem in, an outcome or a clear error out.

Where it sits: between `model.build_model`, which writes the problem, and
`model.plan_network`, which reads the answer. In: a PuLP problem and two limits. Out: a
`SolveOutcome` (status, objective, gap, seconds), with the solution left in the
problem's variables. This is the only module that names a solver.

Why one function: PuLP describes the problem independently of any solver, so the
solver is a parameter, not part of the model. CBC is free, ships with PuLP's `cbc`
extra and needs no license. To use Gurobi, replace `pulp.COIN_CMD(...)` below with
`pulp.GUROBI(msg=False, timeLimit=..., gapRel=...)` (it needs the `gurobipy` package
and a license). It returns the same `LpSolveStats`, so nothing else changes. Writing
the model in gurobipy directly would be faster to build at large sizes, but then the
model would be tied to Gurobi, which is what PuLP saves us from.

Time limits and the MIP gap. A MILP solver (branch and bound) keeps two numbers as it
runs. The incumbent is the cheapest plan found so far: a real, feasible plan. The best
bound is a proof that no plan can cost less than it, from solving relaxed versions of
the problem. The gap is (incumbent - bound) / incumbent. A gap of 0.1% means the plan in
hand is at most 0.1% more expensive than the best one possible. The solver stops at
whichever comes first: the gap falls below `mip_gap`, or `time_limit_seconds` runs out.
Stopped on time, it still hands back its incumbent, and the gap says how good it is.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pulp
from pulp import LpSolveStatus


class SolverError(RuntimeError):
    """The solver stopped without a plan we can use."""


class InfeasiblePlanError(SolverError):
    """No plan meets every constraint, so there is nothing to optimize."""


@dataclass(frozen=True)
class SolveOutcome:
    # "Optimal", "GapLimit" (stopped within mip_gap of the bound) or "TimeLimit".
    status: str
    objective: float
    # None when stopped on time and CBC did not report a bound.
    mip_gap: float | None
    seconds: float


def solve(problem: pulp.LpProblem, *, time_limit_seconds: int, mip_gap: float) -> SolveOutcome:
    """Solve `problem` in place: afterwards each variable's `.value()` is the plan."""
    # PuLP reads the best bound out of CBC's log, so CBC must write one. A log file
    # also keeps CBC's progress output off the console.
    with tempfile.TemporaryDirectory() as scratch:
        solver = pulp.COIN_CMD(
            msg=False,
            timeLimit=time_limit_seconds,
            gapRel=mip_gap,
            logPath=str(Path(scratch) / "cbc.log"),
        )
        stats = problem.solve(solver)

    match stats.status:
        case LpSolveStatus.Optimal:
            # Proven optimal: the bound has met the incumbent.
            gap = 0.0
        case LpSolveStatus.GapLimit | LpSolveStatus.TimeLimit if stats.has_solution:
            gap = _relative_gap(stats.objective, stats.best_bound)
        case LpSolveStatus.Infeasible:
            raise InfeasiblePlanError(
                "No plan meets every store's demand within the capacities. Usually demand "
                "exceeds factory or DC capacity, or a store has no lane from any DC."
            )
        case LpSolveStatus.TimeLimit:
            raise SolverError(
                f"No feasible plan found within {time_limit_seconds} s. Raise the time limit."
            )
        case _:
            raise SolverError(f"The solver stopped with status {stats.status.name}.")
    return SolveOutcome(
        status=stats.status.name, objective=stats.objective, mip_gap=gap, seconds=stats.time
    )


def _relative_gap(objective: float, best_bound: float | None) -> float | None:
    if best_bound is None:
        return None
    # Some solvers divide by the bound instead. Dividing by the incumbent reads as "this
    # plan costs at most X% more than the best possible plan". Floored at 0: once the
    # search closes the gap, rounding can leave the bound a hair above the plan's cost.
    return max(0.0, (objective - best_bound) / max(abs(objective), 1e-9))
