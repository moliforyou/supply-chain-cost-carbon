"""Step 4, carbon estimation: a distribution plan in, kg CO2e out.

Two methods. Transport is activity-based: tonne-km x a per-mode factor. Purchased goods
is spend-based: USD spent x an EPA Supply Chain GHG factor (kg CO2e per USD). Factors
come from one committed data file built from the EPA download, or, when
CLIMATIQ_API_KEY is set, from the Climatiq API behind the same interface.
"""
