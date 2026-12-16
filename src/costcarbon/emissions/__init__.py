"""Step 4, carbon estimation: a distribution plan in, t CO2e out.

Two methods. Transport is activity-based: tonne-km x a per-mode factor. Purchased goods
is spend-based: dollars spent x an EPA Supply Chain GHG factor (kg CO2e per dollar).
Factors come from one committed file built from the EPA and BLS downloads, or, when
CLIMATIQ_API_KEY is set, from the Climatiq API behind the same interface.

    factors.py       where factors come from: the local file or Climatiq, one interface
    coefficients.py  the emission math: kg CO2e per unit on each lane and per unit bought
    estimate.py      a plan's flows times those coefficients, grouped for the report
"""
