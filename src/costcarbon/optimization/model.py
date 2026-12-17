"""The optimization model: network and demand in, the cheapest distribution plan out.

Where it sits: the core of step 3. In: a `Network` (network.py), demand per store and
category (demand.py), and optionally a `CarbonPrice`. Out: a `Plan`: which DCs open,
how many units move on each lane, what it all costs, and how the solve went.
`build_model` writes the problem, `solver.solve` solves it, and `plan_network` does
both and reads the answer back.

The cost of moving one unit down a lane is `lane_cost_per_unit`, and nothing else
prices a lane in dollars. The objective and the cost breakdown both use it, so they
agree. `emissions.coefficients` prices the same lanes in kg CO2e, keyed like
`Variables` below. With a `CarbonPrice`, the objective adds carbon price x those
coefficients x flow, so the plan weighs emissions against dollars.
"""

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd
import pulp
from pydantic import BaseModel, computed_field

from costcarbon.emissions.coefficients import Coefficients
from costcarbon.optimization.network import Lane, Mode, Network
from costcarbon.optimization.solver import InfeasiblePlanError, solve

# The formulation. A mixed-integer linear program (MILP).
#
# Sets
#   F factories, D candidate DCs, S stores, K categories, M modes.
#   An inbound lane l = (f, d, m) runs from factory f to DC d by mode m. An outbound
#   lane runs from DC d to store s by truck, one per (d, s).
#
# Data
#   demand[s,k]   units store s needs of category k over the horizon
#   price[f,k]    USD per unit factory f charges for category k
#   fixed[d]      USD per period DC d costs if open
#   capF[f], capD[d]   units per period a factory can make, a DC can ship
#   c[l,k]        USD to move one unit of k down lane l:
#                 kg_per_unit[k] / 1000 x (handling[m] + rate[m] x distance[l])
#   p             internal carbon price in USD per kg CO2e: the USD per tonne setting
#                 / 1000. 0 when the plan has no carbon price.
#   e[l,k]        kg CO2e to move one unit of k down lane l
#   g[f,k]        kg CO2e to make one unit of k bought from factory f
#                 (e and g come from emissions/coefficients.py)
#
# Decision variables: what the solver chooses
#   x[f,d,m,k] >= 0   units of k shipped from factory f to DC d by mode m
#   y[d,s,k]   >= 0   units of k shipped from DC d to store s
#   open[d]    in {0, 1}   1 if DC d is open
#
# Objective: what the solver minimizes
#   sum_d fixed[d] open[d] + sum_(f,d,m,k) (price[f,k] + c[l,k]) x[f,d,m,k]
#                          + sum_(d,s,k) c[l,k] y[d,s,k]
#   + p x (sum_(f,d,m,k) e[l,k] x[f,d,m,k] + sum_(f,d,m,k) g[f,k] x[f,d,m,k]
#          + sum_(d,s,k) e[l,k] y[d,s,k])
#
# The carbon term. A solver minimizes one number, so to weigh emissions against
# dollars they have to be in one unit. The carbon price p turns kg CO2e into USD. If
# rail emits 24 kg less per unit than truck on a lane and costs 12 USD more, rail wins
# once 24 p > 12. An internal carbon price is a shadow price a company sets for its
# own planning, not a tax it pays. No money changes hands, so `CostBreakdown` keeps the
# carbon charge apart from the cash cost.
#
# This is the weighted-sum method for two objectives, cash cost and emissions. Each p
# weighs them one way, and its plan is one point on the frontier of cost against
# emissions. The frontier is the set of plans that no other plan beats on both.
# Re-solving at several prices traces it (tradeoff/sweep.py), but finds only its
# corner points. docs/DESIGN.md, "Cost vs carbon trade-off", says what finds the rest.
#
# Constraints: what every plan must satisfy
#   demand      sum_d y[d,s,k] = demand[s,k]                      for each s, k
#   balance     sum_(f,m) x[f,d,m,k] = sum_s y[d,s,k]             for each d, k
#   factory     sum_(d,m,k) x[f,d,m,k] <= capF[f]                 for each f
#   DC          sum_(s,k) y[d,s,k] <= capD[d] open[d]             for each d
#   tightening  y[d,s,k] <= demand[s,k] open[d]                   for each d, s, k
#
# Demand is met exactly: no store is short, and none is sent extra it would have to
# hold. Balance says a DC ships out what comes in during the period: it holds no
# inventory from one period to the next.
#
# Why a MILP, not an LP. Flows can take any value, so with only x and y this would be
# a linear program, solved fast and exactly. The fixed cost breaks that. A DC costs
# fixed[d] if it ships anything at all and nothing if it ships nothing: a jump, not a
# line. A binary variable models the jump. With open[d] continuous between 0 and 1,
# the solver could set open[d] = 0.3 and pay 30% of a DC's rent for 30% of its
# capacity. Real rent does not scale down that way.
#
# Big-M. The DC constraint does two jobs. It caps what an open DC ships, and it links
# flow to open[d]: with open[d] = 0 the right side is 0, so no flow. In the second job
# capD[d] is the "big M", a constant large enough not to bind when open[d] = 1. Any
# number at least as large as the most the DC could ship would link the two. The
# smallest valid one is the best, and the DC's capacity is exactly that. To find a
# lower bound, the solver first relaxes open[d] to a fraction. A loose M, say 10^9,
# lets the relaxed plan set open[d] = flow / 10^9, almost zero, and pay almost no
# fixed cost. That bound says little about the real optimum, so branch and bound has
# to explore many more combinations. A huge M also invites numerical error: a
# tolerance of 10^-6 on open[d] times 10^9 lets 1,000 units through a DC the solver
# considers closed.
#
# Tightening. The tightening constraint adds nothing an integer plan needs: when
# open[d] = 1 it repeats that a store gets no more than it ordered. Its value is in
# the relaxation. The DC constraint alone lets a DC that serves all of one store's
# demand set open[d] to that demand / capD[d], a small fraction. The tightening
# constraint forces open[d] = 1 for that DC even in the relaxation, so the relaxed
# fixed cost is close to the real one, the bound is close to the optimum, and branch
# and bound prunes most of its tree early. This is the classic "strong" formulation
# of facility location.
#
# Measured on the base network (seed 42), whose optimum pays 59,000 USD of fixed cost:
#   formulation                     relaxed plan pays    relaxation's bound
#   as written here                 53,088 USD fixed     3,750 USD below the optimum
#   without tightening              44,285 USD fixed     22,100 USD below
#   big M = 10^9, no tightening         25 USD fixed     67,900 USD below
# CBC solves all three in under 0.1 s at this size. The gap between them matters as
# the number of candidate DCs grows.
#
# Split shipments are allowed: a store can get a category from two DCs, and a DC from
# two factories and modes. Requiring a single source per store would need a binary
# variable per (DC, store) pair, and a larger, slower MILP.
#
# Flows are continuous variables, not integers. Demand and capacities are whole units,
# and every plan on this network has come back in whole units without asking (most of
# the constraints have the structure of a network flow, whose corner solutions are
# whole numbers when the data are). Integer flow variables would add branching for
# nothing anyone could act on.


def lane_cost_per_unit(mode: Mode, distance_km: float, kg_per_unit: float) -> float:
    """USD to move one unit weighing `kg_per_unit` down a lane: c[l,k] above."""
    return kg_per_unit / 1000 * (mode.usd_per_tonne_handling + mode.usd_per_tonne_km * distance_km)


@dataclass(frozen=True)
class Variables:
    """The decision variables, keyed by the lane they move along and the category."""

    inbound: dict[tuple[Lane, str], pulp.LpVariable]  # x[f,d,m,k]
    outbound: dict[tuple[Lane, str], pulp.LpVariable]  # y[d,s,k]
    open: dict[str, pulp.LpVariable]  # open[d], by DC id


@dataclass(frozen=True)
class CarbonPrice:
    """An internal carbon price, and the coefficients it multiplies.

    The coefficients must be built for the network being planned. They are the same
    ones the emissions report uses, so the emissions the plan traded against are the
    emissions the report shows.
    """

    usd_per_tonne: float  # USD per tonne CO2e
    coefficients: Coefficients

    def __post_init__(self) -> None:
        # Written so NaN fails too. A negative price would pay the plan to emit.
        if not self.usd_per_tonne >= 0:
            raise ValueError(f"carbon price must be >= 0 USD per tonne, got {self.usd_per_tonne}")


class CostBreakdown(BaseModel):
    fixed_usd: float
    purchase_usd: float
    inbound_shipping_usd: float
    outbound_shipping_usd: float
    # Carbon price x t CO2e. An internal charge the plan is weighed by, not cash anyone
    # pays, so `cash_usd` leaves it out. 0 when the plan has no carbon price.
    carbon_usd: float

    @computed_field
    @property
    def cash_usd(self) -> float:
        """What the plan costs in money: fixed + purchase + both shipping legs."""
        return (
            self.fixed_usd
            + self.purchase_usd
            + self.inbound_shipping_usd
            + self.outbound_shipping_usd
        )


class PlanSummary(BaseModel):
    """Everything about the plan except the flows. Saved as JSON and served by the API."""

    solver_status: str
    # (plan cost - best bound) / plan cost. None if the solver gave no bound.
    mip_gap: float | None
    solve_seconds: float
    # 0 when the plan has no carbon price.
    carbon_price_usd_per_t: float
    # What the solver minimized: costs.cash_usd + costs.carbon_usd.
    objective_usd: float
    costs: CostBreakdown
    open_dcs: list[str]


@dataclass(frozen=True)
class Plan:
    summary: PlanSummary
    # One row per lane and category with units > 0: origin, destination, mode, cat_id,
    # units, distance_km. Inbound rows start at a factory, outbound rows at a DC.
    flows: pd.DataFrame


def build_model(
    network: Network, demand: pd.DataFrame, carbon: CarbonPrice | None = None
) -> tuple[pulp.LpProblem, Variables]:
    units = _demand_units(network, demand)
    categories = [category.id for category in network.categories]
    problem = pulp.LpProblem("network_plan", pulp.LpMinimize)

    variables = Variables(
        inbound={
            (lane, k): problem.add_variable(
                f"x_{lane.origin}_{lane.destination}_{lane.mode}_{k}", lowBound=0
            )
            for lane in network.inbound_lanes
            for k in categories
        },
        outbound={
            (lane, k): problem.add_variable(f"y_{lane.origin}_{lane.destination}_{k}", lowBound=0)
            for lane in network.outbound_lanes
            for k in categories
        },
        open={
            dc.id: problem.add_variable(f"open_{dc.id}", cat="Binary")
            for dc in network.distribution_centers
        },
    )
    problem += pulp.lpSum(cost_terms(network, variables, carbon).values())

    # Group the variables once, so each constraint below reads like its line above.
    received, shipped, delivered, made = (defaultdict(list) for _ in range(4))
    for (lane, k), x in variables.inbound.items():
        received[lane.destination, k].append(x)
        made[lane.origin].append(x)
    for (lane, k), y in variables.outbound.items():
        shipped[lane.origin, k].append(y)
        delivered[lane.destination, k].append(y)

    for (s, k), need in units.items():
        problem += (pulp.lpSum(delivered[s, k]) == need, f"demand_{s}_{k}")
    for dc in network.distribution_centers:
        for k in categories:
            balance = pulp.lpSum(received[dc.id, k]) == pulp.lpSum(shipped[dc.id, k])
            problem += (balance, f"balance_{dc.id}_{k}")
        throughput = pulp.lpSum(y for k in categories for y in shipped[dc.id, k])
        problem += (throughput <= dc.capacity_units * variables.open[dc.id], f"dc_{dc.id}")
    for (lane, k), y in variables.outbound.items():
        d, s = lane.origin, lane.destination
        problem += (y <= units[s, k] * variables.open[d], f"tighten_{d}_{s}_{k}")
    for factory in network.factories:
        problem += (pulp.lpSum(made[factory.id]) <= factory.capacity_units, f"factory_{factory.id}")

    return problem, variables


def cost_terms(
    network: Network, variables: Variables, carbon: CarbonPrice | None = None
) -> dict[str, pulp.LpAffineExpression]:
    """The objective in five parts, named as in `CostBreakdown`.

    The objective is their sum. After a solve, the value of each part is the breakdown.
    One definition serves both, so the breakdown always adds up to the objective.
    """
    modes = {mode.id: mode for mode in network.modes}
    kg_per_unit = {category.id: category.kg_per_unit for category in network.categories}
    price = {(p.factory_id, p.cat_id): p.usd_per_unit for p in network.purchase_prices}
    fixed = {dc.id: dc.fixed_cost_usd for dc in network.distribution_centers}

    def shipping(lane: Lane, k: str) -> float:
        return lane_cost_per_unit(modes[lane.mode], lane.distance_km, kg_per_unit[k])

    carbon_usd = pulp.lpSum([])
    if carbon is not None:
        usd_per_kg = carbon.usd_per_tonne / 1000
        kg = carbon.coefficients
        # A unit on an inbound lane is also a unit bought, so it carries the factory's
        # purchased-goods emissions as well as the lane's freight emissions.
        carbon_usd = pulp.lpSum(
            usd_per_kg * (kg.transport_kg[lane, k] + kg.purchase_kg[lane.origin, k]) * x
            for (lane, k), x in variables.inbound.items()
        ) + pulp.lpSum(
            usd_per_kg * kg.transport_kg[lane, k] * y for (lane, k), y in variables.outbound.items()
        )

    return {
        "fixed_usd": pulp.lpSum(fixed[d] * is_open for d, is_open in variables.open.items()),
        "purchase_usd": pulp.lpSum(
            price[lane.origin, k] * x for (lane, k), x in variables.inbound.items()
        ),
        "inbound_shipping_usd": pulp.lpSum(
            shipping(lane, k) * x for (lane, k), x in variables.inbound.items()
        ),
        "outbound_shipping_usd": pulp.lpSum(
            shipping(lane, k) * y for (lane, k), y in variables.outbound.items()
        ),
        "carbon_usd": carbon_usd,
    }


def plan_network(
    network: Network,
    demand: pd.DataFrame,
    *,
    time_limit_seconds: int,
    mip_gap: float,
    carbon: CarbonPrice | None = None,
) -> Plan:
    problem, variables = build_model(network, demand, carbon)
    try:
        outcome = solve(problem, time_limit_seconds=time_limit_seconds, mip_gap=mip_gap)
    except InfeasiblePlanError as error:
        error.add_note(_capacity_note(network, demand))
        raise

    costs = {
        name: pulp.value(expr) for name, expr in cost_terms(network, variables, carbon).items()
    }
    summary = PlanSummary(
        solver_status=outcome.status,
        mip_gap=outcome.mip_gap,
        solve_seconds=round(outcome.seconds, 3),
        carbon_price_usd_per_t=0.0 if carbon is None else carbon.usd_per_tonne,
        objective_usd=outcome.objective,
        costs=CostBreakdown(**costs),
        # A binary comes back as 0.0 or 1.0, give or take a solver tolerance.
        open_dcs=[d for d, is_open in variables.open.items() if is_open.value() > 0.5],
    )
    return Plan(summary=summary, flows=_flows(variables))


def _demand_units(network: Network, demand: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Demand as {(store_id, cat_id): units}, 0 for any pair demand leaves out."""
    stores = {store.id for store in network.stores}
    categories = {category.id for category in network.categories}
    unknown = demand[~demand["store_id"].isin(stores) | ~demand["cat_id"].isin(categories)]
    if not unknown.empty:
        # Planning without them would quietly drop demand the forecast says exists.
        pairs = sorted(set(zip(unknown["store_id"], unknown["cat_id"], strict=True)))
        raise ValueError(f"demand for stores or categories the network lacks: {pairs}")
    given = demand.set_index(["store_id", "cat_id"])["units"].to_dict()
    # In network order, not set order: the order constraints reach the solver can decide
    # which of two equally cheap plans it returns, and set order changes between runs.
    return {
        (store.id, category.id): given.get((store.id, category.id), 0.0)
        for store in network.stores
        for category in network.categories
    }


def _capacity_note(network: Network, demand: pd.DataFrame) -> str:
    total = demand["units"].sum()
    factories = sum(f.capacity_units for f in network.factories)
    dcs = sum(dc.capacity_units for dc in network.distribution_centers)
    return (
        f"Demand is {total:,.0f} units. Factories can make {factories:,.0f} and DCs can "
        f"ship {dcs:,.0f}, all open."
    )


# Solvers return values like 1e-12 for a flow that is really zero.
_ZERO_UNITS = 1e-6


def _flows(variables: Variables) -> pd.DataFrame:
    rows = [
        {
            "origin": lane.origin,
            "destination": lane.destination,
            "mode": lane.mode,
            "cat_id": k,
            "units": var.value(),
            "distance_km": lane.distance_km,
        }
        for (lane, k), var in [*variables.inbound.items(), *variables.outbound.items()]
    ]
    flows = pd.DataFrame(rows)
    return flows[flows["units"] > _ZERO_UNITS].reset_index(drop=True)
