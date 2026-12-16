"""Step 3, network optimization: demand forecast in, distribution plan out.

Builds a mixed-integer linear program over a seeded, synthetic network
(factories -> distribution centers -> stores). It decides which DCs to open and how
many units move on each lane, by truck or rail, at the lowest fixed + purchase +
shipping cost. One function holds the solver call, so CBC (free, via PuLP) can be
swapped for Gurobi without touching the model. A later stage adds a carbon price.

    network.py  the typed network and the seeded generator of the synthetic one
    demand.py   the forecast summed per store and category, scaled to all M5 items
    model.py    the formulation, the plan it produces, and the cost of a lane
    solver.py   the solver call, solve statuses and the MIP gap
"""
