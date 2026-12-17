"""The trade-off chart: the sweep's table in, a two-panel PNG out.

Where it sits: the end of step 5. In: the table from `sweep.tradeoff_table`, and a
footnote naming the data behind it. Out: PNG bytes, which the caller saves.

Left panel: each plan's cash cost against its emissions, one point per carbon price.
This is the cost/emissions frontier as the sweep sampled it. Right panel: how far
each source of emissions falls from the no-price plan, by carbon price. Two panels,
each with one y-axis, rather than one chart with two y-axes: dollars and tonnes on
one plot would invite the reader to compare two scales that were drawn to line up.

Built on matplotlib's object API with the Agg backend (raster, no display), not
`pyplot`. `pyplot` keeps every figure in a global registry until it is closed, which
leaks memory in a long-running process such as the API, and picks a backend from the
environment. A bare `Figure` is freed like any other object.
"""

import io

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

# Series colors: the default categorical palette's first two slots, always in this
# order. Blue is freight and the frontier's one line, orange purchased goods.
BLUE = "#257de0"
ORANGE = "#f47230"
# Text never wears a series color. Grid and axes sit one step off the white surface.
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
AXIS = "#bdbdbd"


def tradeoff_chart(table: pd.DataFrame, *, note: str) -> bytes:
    """`note` is the footnote, such as "Synthetic network, seed 42. 28-day plan."."""
    fig = Figure(figsize=(12, 5.2), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    frontier, sources = fig.subplots(1, 2)
    top = table.loc[table["carbon_price_usd_per_t"].idxmax()]
    no_price = table.iloc[0]

    _frontier(frontier, table)
    avoided = top["t_co2e_avoided"] / no_price["total_t_co2e"]
    extra = top["extra_cash_usd"] / no_price["cash_usd"]
    _title(
        frontier,
        f"At {_price(top)}, emissions fall {avoided:.1%} for {extra:.1%} more cash",
        "Each point is the cheapest plan at one internal carbon price",
    )

    _sources(sources, table)
    freight = no_price["transport_t_co2e"] - top["transport_t_co2e"]
    goods = no_price["purchased_goods_t_co2e"] - top["purchased_goods_t_co2e"]
    _title(
        sources,
        f"At {_price(top)}, freight falls {freight:.0f} t and purchased goods {goods:.0f} t",
        "Change in emissions from the plan with no carbon price",
    )

    fig.text(0.005, 0.005, note, color=TEXT_SECONDARY, fontsize=8, ha="left", va="bottom")
    # Constrained layout leaves figure text out of its sums: pad the bottom for the note.
    fig.get_layout_engine().set(h_pad=0.25)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor="white")
    return buffer.getvalue()


def _frontier(ax, table: pd.DataFrame) -> None:
    x, y = table["total_t_co2e"], table["cash_usd"] / 1000
    ax.plot(
        x,
        y,
        color=BLUE,
        linewidth=2,
        solid_joinstyle="round",
        solid_capstyle="round",
        marker="o",
        markersize=7,  # points: about 15 px across at 150 dpi
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=3,
    )
    # Prices whose plans are the same, or nearly, sit on one spot at this scale, so they
    # share one label ("$400-800/t") rather than print on top of each other. Rows come
    # in price order, so such prices are a run of consecutive rows.
    near_x, near_y = 0.03 * (x.max() - x.min()), 0.03 * (y.max() - y.min())
    runs: list[tuple[list[float], float, float]] = []
    for price, t, usd in zip(table["carbon_price_usd_per_t"], x, y, strict=True):
        if runs and abs(t - runs[-1][1]) <= near_x and abs(usd - runs[-1][2]) <= near_y:
            runs[-1][0].append(price)
        else:
            runs.append(([price], t, usd))
    for prices, t, usd in runs:
        ax.annotate(
            _price_range(prices),
            (t, usd),
            # Above and to the right: the curve runs from top left to bottom right, so
            # that side of each point is empty.
            xytext=(6, 5),
            textcoords="offset points",
            color=TEXT,
            fontsize=9,
            va="bottom",
        )
    ax.set_xlabel("Emissions (t CO2e)")
    ax.set_ylabel("Cash cost (thousand USD)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    # Room on the right and at the top for the labels of the end points.
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + (right - left) * 0.12)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + (top - bottom) * 0.06)
    _style(ax)


def _sources(ax, table: pd.DataFrame) -> None:
    no_price = table.iloc[0]
    changes = {
        "Freight": (table["transport_t_co2e"] - no_price["transport_t_co2e"], BLUE),
        "Purchased goods": (
            table["purchased_goods_t_co2e"] - no_price["purchased_goods_t_co2e"],
            ORANGE,
        ),
    }
    positions = range(len(table))
    highest = int(table["carbon_price_usd_per_t"].to_numpy().argmax())
    # Bar widths in x units, where one price is 1. About 24 px a bar and a 2 px gap
    # between the two of a price, at this figure size.
    width, gap = 0.18, 0.015
    for i, (label, (change, color)) in enumerate(changes.items()):
        offset = (i - 0.5) * (width + gap)
        xs = [p + offset for p in positions]
        ax.bar(xs, change, width=width, color=color, label=label, zorder=2)
        # A stub on the baseline under every bar, so a change of zero still shows as a
        # bar of that color, not as nothing. "Purchased goods do not move" is a finding.
        ax.hlines(
            [0] * len(xs),
            [x - width / 2 for x in xs],
            [x + width / 2 for x in xs],
            color=color,
            linewidth=2.5,
            zorder=3,
        )
        # Direct labels at the highest price only: the numbers the title is about. The
        # first series' label grows left from its bar, the second's right, so the two
        # never run into each other or into the neighboring bar.
        value = round(float(change.iloc[highest]), 1) + 0.0  # + 0.0 turns -0.0 into 0.0
        ax.annotate(
            f"{value:.1f} t".replace("-", "\N{MINUS SIGN}"),
            (xs[highest] + (width / 2 if i == 0 else -width / 2), min(value, 0)),
            xytext=(0, -4),
            textcoords="offset points",
            ha="right" if i == 0 else "left",
            va="top",
            color=TEXT,
            fontsize=9,
        )
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.set_xticks(list(positions), [_price_label(p) for p in table["carbon_price_usd_per_t"]])
    ax.set_xlabel("Internal carbon price (USD per t CO2e)")
    ax.set_ylabel("Change in emissions (t CO2e)")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}".replace("-", "\N{MINUS SIGN}"))
    )
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom - (top - bottom) * 0.08, top)
    ax.legend(loc="lower left", frameon=False, labelcolor=TEXT, fontsize=9)
    _style(ax)


def _title(ax, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n", loc="left", color=TEXT, fontsize=11, fontweight="bold")
    ax.text(
        0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom"
    )


def _style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT, labelsize=9, length=0)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _price(row: pd.Series) -> str:
    return f"{_price_label(row['carbon_price_usd_per_t'])}/t"


def _price_label(usd_per_t: float) -> str:
    return f"${usd_per_t:,.0f}"


def _price_range(prices: list[float]) -> str:
    low, high = min(prices), max(prices)
    if low == high:
        return f"{_price_label(low)}/t"
    return f"{_price_label(low)}\N{EN DASH}{high:,.0f}/t"
