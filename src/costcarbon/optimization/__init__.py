"""Step 3, network optimization: demand forecast in, distribution plan out.

Builds a mixed-integer linear program over a seeded, synthetic network
(factories -> distribution centers -> stores). It decides which DCs to open and how
many units move on each lane, at minimum fixed + shipping cost. An optional carbon
price adds emissions to the objective. One function holds the solver call, so CBC
(free, via PuLP) can be swapped for Gurobi without touching the model.
"""
