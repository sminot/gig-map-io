"""
A tree of genomes beside the maps of several bins: each genome one row, read
across from its leaf through a count of the bins it carries to each bin's
locus, the bin's genes outlined among the neighbors that flank it. Rows are
the same in every block, so which genomes carry which bins, and how the
bins and their neighborhoods are conserved, read off together.
"""

from __future__ import annotations

from typing import Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gene_context import (
    ARROW_HEIGHT, BIN_OUTLINE, KEY_GAP_IN, LABEL_BASE_IN, NUMBER_OFFSET_IN, SHARED_COLORS,
    UNIQUE_COLOR, draw_gene_labels, gene_arrow, gene_key, link_arc,
)
from .phylogeny import Phylogeny
from .style import CASE_COLOR, CONTROL_COLOR, FDR_THRESH

#: Widths in inches: the tree, the room beside the longest genome name, and
#: the count of bins
TREE_IN = 1.3
NAMES_PAD_IN = 0.1
COUNT_IN = 0.22
#: The gap between neighboring blocks, and the margin at the right, in inches
BLOCK_GAP_IN = 0.18
RIGHT_PAD_IN = 0.15
#: Width of a character of the key's block names, in points
LABEL_CHAR_PT = 4.0
#: The kb scale's tick spacings to choose from, and the least room between
#: two ticks, in inches
TICK_STEPS_BP = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
MIN_TICK_GAP_IN = 0.35
#: Heights in inches: a row, the blocks' headers (name and numbered genes),
#: and the kb axes beneath them
ROW_IN = 0.15
HEADER_IN = 0.55
AXIS_IN = 0.3
#: Written in a block where a genome carries the bin but none of its genes
#: in the window could be placed
UNPLACED_NOTE = "carried, not in this window"
#: The width of a column of the presence grid, in inches, and the fill of a
#: cell whose genome lacks the bin
PRESENCE_COLUMN_IN = 0.065
ABSENT_COLOR = "#eeeeee"
#: Height in inches of a row of marks above the grid, a mark's size as a
#: share of its column, and its color
MARK_ROW_IN = 0.09
MARK_SIZE = 0.7
MARK_COLOR = "#333333"
#: Heights in inches of a strip of odds ratios beneath the grid and the gap
#: above each; and how far the strips' axis
#: may reach either side of 1, in log10 units (an empty cell can make an
#: odds ratio or its interval vast)
ODDS_STRIP_IN = 0.75
ODDS_GAP_IN = 0.12
#: Room beneath a strip for the initials of its cohorts
ODDS_LABEL_IN = 0.1
ODDS_LIMIT_LOG10 = 2.0
#: What the strips' marks mean, printed beneath them, and their color: dark,
#: to stand apart from the cells' colors
ODDS_KEY = "Odds ratio, cases over controls, and its 95% interval; filled where q < {fdr:g}."
ODDS_COLOR = "#333333"
#: Heights in inches of a row of the key, a line of notes, and the key's
#: swatches
KEY_ROW_IN = 0.17
#: The key's title
KEY_TITLE = "Carriage among the species' carriers:"
NOTE_ROW_IN = 0.12
KEY_SWATCH_IN = 0.1
#: A bin's calls across studies, each study calling it lower, higher or
#: neither: lower or higher in every study, in some but not all, in opposite
#: directions in two, or in none. The cells of a carried bin take the color
#: of its calls: cool for lower in cases, warm for higher, deeper where every
#: study agrees
LOWER_ALL, LOWER_SOME, NOT_CALLED, HIGHER_SOME, HIGHER_ALL, OPPOSITE = (
    "lower_all", "lower_some", "not_called", "higher_some", "higher_all", "opposite",
)
JOINT_CALLS = [LOWER_ALL, LOWER_SOME, NOT_CALLED, HIGHER_SOME, HIGHER_ALL, OPPOSITE]
JOINT_CALL_COLORS = {
    LOWER_ALL: CONTROL_COLOR,
    LOWER_SOME: "#8cc0e3",
    NOT_CALLED: "#a9adb4",
    HIGHER_SOME: "#efb48a",
    HIGHER_ALL: CASE_COLOR,
    OPPOSITE: "#8e6bb0",
}
#: The key's names for them, given the studies' names joined by "and" (every
#: study) or "or" (some), written for the two of a GvHD-and-IBD comparison
JOINT_CALL_LABELS = {
    LOWER_ALL: "Lower in cases: {all}",
    LOWER_SOME: "Lower in cases: {some}, not both",
    NOT_CALLED: "Not called",
    HIGHER_SOME: "Higher in cases: {some}, not both",
    HIGHER_ALL: "Higher in cases: {all}",
    OPPOSITE: "Lower in one, higher in another",
}
NOT_CARRIED = "Not carried"
#: The count of bins carried, from none to all, on one sequential scale
COUNT_COLORS = plt.get_cmap("Purples")
#: What the marks mean, printed once beneath the figure
KEY = (
    "Outlined: in the bin.  Same color within a block: same gene.  Gray: in one row only.  "
    "Broken row: the bin's neighbors without the bin.  //: a contig ends.  Blank: neither on one contig.  "
    "Square: how many of the bins the genome carries."
)


def plot_tree_map(
    tree: Phylogeny,
    blocks: Sequence[dict],
    counts: Dict[str, int],
    labels: Dict[str, str],
    width: float = 9.0,
    font_size: float = 7.0,
    key: bool = True,
) -> plt.Figure:
    """
    Draw the figure.

    Parameters
    ----------
    tree:
        The genomes' tree, its leaves the rows from top to bottom, a leaf
        standing for a collapsed clade drawn as a triangle.
    blocks:
        One per bin, left to right: ``name``; ``carriers``, the leaves whose
        genome carries the bin; and its map: ``window`` (lo, hi) in bp, ``bin_genes`` with ``start``, ``stop`` and
        ``label``, and ``rows``, a leaf's context-map row (``genes``,
        ``extent``, and ``segments``, ``links`` or ``without_bin`` where it
        has them) for each leaf with one, a ``split`` row's segments each a
        contig, marked where it ends. A carrier with no row is marked as
        carrying the bin outside the window.
    counts:
        How many of the bins each leaf carries, drawn as a shaded square.
    labels:
        Each leaf's name.
    width:
        The figure's width in inches; the maps share what the tree and
        names leave, on one kb scale, so that loci of different
        lengths compare.
    key:
        Number each bin's genes and name them beneath the figure, with what
        the marks mean; without it, where the caption says so and the genes
        are named elsewhere, the bins' genes are drawn unnumbered.
    """
    leaves = tree.leaves_list
    n_bins = len(blocks)
    # Each map cut to the stretch its rows reach, so that no width goes to
    # flank no genome drawn has on its contig
    windows = {}
    for block in blocks:
        lo, hi = block["window"]
        reach = [end for row in block["rows"].values() for segment in row.get("segments", [row["extent"]]) for end in segment]
        reach += block["bin_genes"][["start", "stop"]].values.ravel().tolist()
        windows[block["name"]] = (max(lo, min(reach)), min(hi, max(reach)))
    fig = plt.figure(figsize=(1.0, 1.0))
    renderer = fig.canvas.get_renderer()
    rows_in = ROW_IN * (tree.span + 0.4)
    longest = max(
        (fig.text(0, 0, labels.get(leaf, leaf), fontsize=font_size - 1) for leaf in leaves),
        key=lambda text: text.get_window_extent(renderer).width,
    )
    names_in = longest.get_window_extent(renderer).width / fig.dpi + NAMES_PAD_IN
    for text in list(fig.texts):
        text.remove()

    left_in = TREE_IN + names_in + COUNT_IN + BLOCK_GAP_IN
    available = width - left_in - BLOCK_GAP_IN * (n_bins - 1) - RIGHT_PAD_IN
    total_bp = sum(hi - lo for lo, hi in windows.values())
    block_widths = [
        available * (windows[block["name"]][1] - windows[block["name"]][0]) / total_bp for block in blocks
    ]

    fig.set_figwidth(width)
    bottom_in = AXIS_IN + KEY_GAP_IN
    key_texts = []
    if key:
        key_text = "\n".join(
            f"{block['name']}: " + gene_key(
                block["bin_genes"].sort_values(["start", "label"])["label"],
                0.97 * width * 72 - LABEL_CHAR_PT * len(block["name"]), font_size - 1, fig,
            ).replace("\n", "\n    ")
            for block in blocks
        )
        # The marks' meaning at the foot, the genes' names above it
        key_texts = [
            fig.text(0.01, 0, KEY, ha="left", va="bottom", fontsize=font_size - 1, color="#555555"),
            fig.text(0.01, 0, key_text, ha="left", va="bottom", fontsize=font_size - 1),
        ]
        bottom_in += sum(text.get_window_extent(renderer).height / fig.dpi + KEY_GAP_IN for text in key_texts)
    height = HEADER_IN + rows_in + bottom_in + 0.05
    fig.set_figheight(height)
    y_in = KEY_GAP_IN
    for text in key_texts:
        text.set_y(y_in / height)
        y_in += text.get_window_extent(renderer).height / fig.dpi + KEY_GAP_IN

    def box(x_in, w_in, y_in, h_in):
        return fig.add_axes([x_in / width, y_in / height, w_in / width, h_in / height])

    rows_bottom = bottom_in
    ylim = (tree.span - 0.3, -0.7)

    _draw_tree(box(0.05, TREE_IN - 0.1, rows_bottom, rows_in), tree, ylim)

    # Names, and the count of bins each genome carries
    names_ax = box(TREE_IN, names_in + COUNT_IN, rows_bottom, rows_in)
    names_ax.set_xlim(0, names_in + COUNT_IN)
    names_ax.set_ylim(*ylim)
    names_ax.axis("off")
    names_ax.text(names_in + COUNT_IN / 2, -0.7, "Bins", ha="center", va="bottom", fontsize=font_size - 1)
    for leaf in leaves:
        y = tree.coords[leaf]["y"]
        names_ax.text(names_in - 0.05, y, labels.get(leaf, leaf), ha="right", va="center", fontsize=font_size - 1)
        _draw_count(names_ax, names_in + COUNT_IN / 2, y, COUNT_IN - 0.04, counts.get(leaf, 0), n_bins, font_size - 2)

    x_in = left_in
    for block, block_in in zip(blocks, block_widths):
        _draw_map(box, block, windows[block["name"]], tree, x_in, block_in, rows_bottom, rows_in, font_size, key)
        x_in += block_in + BLOCK_GAP_IN
    return fig


def _draw_count(ax, x: float, y: float, width: float, n: int, n_max: int, font_size: float) -> None:
    """``n`` of ``n_max`` as a square ``width`` wide centered on (x, y), shaded deeper the more it counts."""
    shade = COUNT_COLORS(0.15 + 0.85 * n / n_max) if n else "#ffffff"
    ax.add_patch(plt.Rectangle(
        (x - width / 2, y - 0.45), width, 0.9, facecolor=shade, edgecolor="#bbbbbb", linewidth=0.4,
    ))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=font_size, color="white" if n > n_max / 2 else "#222222")


def _draw_tree(ax, tree: Phylogeny, ylim) -> None:
    """The tree in ``ax``, its leaves at the rows' heights, a collapsed clade a triangle."""
    for parent, children in tree.children.items():
        for child in children:
            p, c = tree.coords[parent], tree.coords[child]
            ax.plot([p["x"], p["x"], c["x"]], [p["y"], c["y"], c["y"]], color="#222222", linewidth=0.6)
    for leaf in tree.leaves_list:
        c = tree.coords[leaf]
        ax.plot(
            c["x"], c["y"], marker="<" if leaf in tree.collapsed else "o", color="#222222",
            markersize=4 if leaf in tree.collapsed else 1.5, linestyle="",
        )
    ax.set_ylim(*ylim)
    ax.axis("off")


def _text_in(fig: plt.Figure, texts, font_size: float, axis: str = "width") -> float:
    """The widest (or tallest) of ``texts`` set at ``font_size``, in inches."""
    renderer = fig.canvas.get_renderer()
    drawn = [fig.text(0, 0, text, fontsize=font_size) for text in texts]
    extent = max(getattr(text.get_window_extent(renderer), axis) for text in drawn) / fig.dpi
    for text in drawn:
        text.remove()
    return extent


def joint_calls(odds: pd.DataFrame) -> pd.Series:
    """
    Each bin's calls across the studies of ``odds`` (indexed by bin, with
    ``study``, ``odds_ratio`` and ``qvalue``) as one of ``JOINT_CALLS``: a
    study calls a bin lower or higher in cases where q < ``FDR_THRESH``,
    the direction that of the odds ratio.
    """
    called = odds["qvalue"] < FDR_THRESH
    lower = (called & (odds["odds_ratio"] < 1)).groupby(level=0).sum()
    higher = (called & (odds["odds_ratio"] > 1)).groupby(level=0).sum()
    n_studies = odds["study"].nunique()
    return pd.Series(np.select(
        [(lower > 0) & (higher > 0), lower == n_studies, lower > 0, higher == n_studies, higher > 0],
        [OPPOSITE, LOWER_ALL, LOWER_SOME, HIGHER_ALL, HIGHER_SOME],
        NOT_CALLED,
    ), index=lower.index)


def joint_call_key(categories: pd.Series, studies: Sequence[str]) -> list:
    """
    (label, color) for each of ``JOINT_CALLS`` that ``categories`` holds, in
    that order, named for ``studies``, and for a cell whose genome lacks the
    bin.
    """
    names = dict(all=" and ".join(studies), some=" or ".join(studies))
    return [
        (JOINT_CALL_LABELS[call].format(**names), JOINT_CALL_COLORS[call])
        for call in JOINT_CALLS if call in set(categories)
    ] + [(NOT_CARRIED, ABSENT_COLOR)]


def plot_tree_presence(
    tree: Phylogeny,
    presence: pd.DataFrame,
    blocks: Sequence[dict],
    labels: Dict[str, str],
    highlighted: Sequence[str] = (),
    key: Sequence[tuple] | None = None,
    notes: Sequence[str] = (),
    counted: Dict[str, Sequence[str]] | None = None,
    marked: Dict[str, Sequence[str]] | None = None,
    column_in: float = PRESENCE_COLUMN_IN,
    font_size: float = 7.0,
) -> plt.Figure:
    """
    The genomes' tree beside a grid of which bins each genome carries: a row
    per leaf, read across from its name, and a column per bin, filled where
    ``presence`` (leaves by bins) is true. ``blocks`` are groups of columns,
    left to right, each with a ``name`` printed above it, its ``bins`` in
    order, and the ``colors`` of their carried cells. Bins are numbered
    above their columns, those of ``highlighted`` in bold; ``key`` names the
    cells' colors, (label, color) pairs, beside the strips, and each of
    ``notes`` is a line at the foot.

    Each of ``counted``, a name and its bins, adds a column between the
    names and the grid counting how many of those bins each row carries, in
    a square shaded from none to all of them, the name above it. Each of
    ``marked``, a name and its bins, adds a row above the grid's numbers,
    the name at its left, with a mark over the column of each of its bins.

    A block's ``odds``, where given, maps each study to a table of odds
    ratios -- ``odds_ratio``, ``ci_low``, ``ci_high`` and ``qvalue`` -- drawn
    in a strip per study beneath the grid, one point per row, on one
    logarithmic scale with a line at 1, its 95% confidence interval a
    vertical line and the point filled where q < ``FDR_THRESH``. A table
    indexed by the block's bins puts each under its column; a block of one
    bin may instead have a row per cohort, drawn side by side across a block
    as wide as the most cohorts of any study, each labeled with its
    initial, the bin's cells spanning the block.
    """
    leaves = tree.leaves_list
    studies = list(dict.fromkeys(study for block in blocks for study in block.get("odds", {})))
    fig = plt.figure(figsize=(1.0, 1.0))
    names_in = _text_in(fig, [labels.get(leaf, leaf) for leaf in leaves], font_size - 1) + NAMES_PAD_IN
    every_bin = [bin_id for block in blocks for bin_id in block["bins"]]
    counted = counted or {}
    marked = marked or {}
    numbers_in = _text_in(fig, [_bin_number(bin_id) for bin_id in every_bin], font_size - 2) + 0.04
    # The marks sit just above the bins' numbers; the counts' names, beside
    # them, may reach higher
    marked_in = numbers_in + MARK_ROW_IN * len(marked)
    if counted:
        marked_in = max(marked_in, _text_in(fig, list(counted), font_size - 2) + 0.04)
    title_in = _text_in(fig, [block["name"] for block in blocks], font_size - 1, "height")
    header_in = 0.05 + title_in + 0.08 + marked_in
    n_columns = [
        max([len(block["bins"])] + [len(table) for table in block.get("odds", {}).values()]) for block in blocks
    ]
    block_widths = [column_in * n for n in n_columns]
    counts_in = COUNT_IN * len(counted) + (BLOCK_GAP_IN if counted else 0)
    left_in = TREE_IN + names_in + counts_in
    width = left_in + sum(block_widths) + BLOCK_GAP_IN * (len(blocks) - 1) + RIGHT_PAD_IN
    rows_in = ROW_IN * (tree.span + 0.4)
    strips_in = len(studies) * (ODDS_STRIP_IN + ODDS_GAP_IN + ODDS_LABEL_IN)
    notes = ([ODDS_KEY.format(fdr=FDR_THRESH)] if studies else []) + list(notes)
    # The key stacks beneath the tree, beside the strips, which it may outrun
    key_in = KEY_ROW_IN * (len(key) + 1) + 0.1 if key else 0
    foot_in = 0.05 + len(notes) * NOTE_ROW_IN
    bottom_in = foot_in + max(strips_in, key_in - foot_in + 0.05)
    height = bottom_in + rows_in + header_in
    fig.set_size_inches(width, height)
    ylim = (tree.span - 0.3, -0.7)

    def box(x_in, w_in, y_in=bottom_in, h_in=rows_in):
        return fig.add_axes([x_in / width, y_in / height, w_in / width, h_in / height])

    _draw_tree(box(0.05, TREE_IN - 0.1), tree, ylim)
    names_ax = box(TREE_IN, names_in)
    names_ax.set_xlim(0, names_in)
    names_ax.set_ylim(*ylim)
    names_ax.axis("off")
    for leaf in leaves:
        names_ax.text(
            names_in - 0.05, tree.coords[leaf]["y"], labels.get(leaf, leaf), ha="right", va="center",
            fontsize=font_size - 1,
        )
    if counted:
        counts_ax = box(TREE_IN + names_in, COUNT_IN * len(counted))
        counts_ax.set_xlim(0, len(counted))
        counts_ax.set_ylim(*ylim)
        counts_ax.axis("off")
        for column, (name, bins) in enumerate(counted.items()):
            counts_ax.text(
                column + 0.5, -0.6, name, rotation=90, ha="center", va="bottom", fontsize=font_size - 2,
            )
            carried = presence[list(bins)].sum(axis=1)
            for leaf in leaves:
                _draw_count(
                    counts_ax, column + 0.5, tree.coords[leaf]["y"], 1 - 0.04 / COUNT_IN, int(carried[leaf]),
                    len(bins), font_size - 2,
                )
    for row, name in enumerate(marked):
        fig.text(
            (TREE_IN + names_in - 0.05) / width, (bottom_in + rows_in + numbers_in + (row + 0.5) * MARK_ROW_IN) / height,
            f"{name} genes:",
            ha="right", va="center", fontsize=font_size - 2,
        )

    if studies:
        values = np.concatenate([
            table[["odds_ratio", "ci_low", "ci_high"]].to_numpy(dtype=float).ravel()
            for block in blocks for table in block.get("odds", {}).values()
        ])
        reach = np.abs(np.log10(values[np.isfinite(values) & (values > 0)])).max()
        limit = min(np.ceil(reach * 2) / 2, ODDS_LIMIT_LOG10)
        ticks = [10.0 ** k for k in range(-int(limit), int(limit) + 1)]

    highlighted = set(highlighted)
    x_in = left_in
    for block, block_in, n in zip(blocks, block_widths, n_columns):
        ax = box(x_in, block_in)
        ax.set_xlim(0, n)
        ax.set_ylim(*ylim)
        ax.axis("off")
        # A block of one bin spans its width
        span = n / len(block["bins"])
        for column, bin_id in enumerate(block["bins"]):
            for leaf in leaves:
                y = tree.coords[leaf]["y"]
                ax.add_patch(plt.Rectangle(
                    (column * span + 0.08, y - 0.42), span - 0.16, 0.84, linewidth=0,
                    facecolor=block["colors"][bin_id] if presence.at[leaf, bin_id] else ABSENT_COLOR,
                ))
            ax.text(
                (column + 0.5) * span, -0.6, _bin_number(bin_id), rotation=90, ha="center", va="bottom",
                fontsize=font_size - 2, fontweight="bold" if bin_id in highlighted else "normal",
            )
            for row, bins in enumerate(marked.values()):
                if bin_id in bins:
                    mark_y = bottom_in + rows_in + numbers_in + (row + 0.5 - MARK_SIZE / 2) * MARK_ROW_IN
                    fig.patches.append(plt.Rectangle(
                        ((x_in + (column + 0.5 - MARK_SIZE / 2) * span * column_in) / width, mark_y / height),
                        MARK_SIZE * span * column_in / width, MARK_SIZE * MARK_ROW_IN / height,
                        facecolor=MARK_COLOR, linewidth=0, transform=fig.transFigure, figure=fig,
                    ))
        fig.text(
            (x_in + block_in / 2) / width, 1 - 0.05 / height, block["name"], ha="center", va="top",
            fontsize=font_size - 1,
        )
        for i, study in enumerate(studies):
            strip_y = bottom_in - (i + 1) * (ODDS_STRIP_IN + ODDS_GAP_IN + ODDS_LABEL_IN) + ODDS_LABEL_IN
            strip = box(x_in, block_in, strip_y, ODDS_STRIP_IN)
            table = block.get("odds", {}).get(study)
            if table is not None:
                _draw_odds(strip, table, 10.0 ** -limit, 10.0 ** limit)
                if not table.index.isin(block["bins"]).all():
                    for column, cohort in enumerate(table.index):
                        strip.text(
                            column + 0.5, -0.04, str(cohort)[0], transform=strip.get_xaxis_transform(),
                            ha="center", va="top", fontsize=font_size - 2,
                        )
            else:
                strip.axis("off")
            strip.set_xlim(0, n)
            if x_in == left_in:
                strip.set_yticks(ticks, [f"{t:g}" for t in ticks], fontsize=font_size - 2)
                strip.set_ylabel(f"{study}\nodds ratio", fontsize=font_size - 1, rotation=0, ha="right", va="center")
            else:
                # The first block's axis serves every block
                strip.spines["left"].set_visible(False)
                strip.set_yticks([])
        x_in += block_in + BLOCK_GAP_IN

    if key:
        _draw_key(fig, key, KEY_TITLE, 0.15, bottom_in - 0.1, width, height, font_size - 1)
    for i, note in enumerate(notes):
        fig.text(
            left_in / width, (foot_in - (i + 1) * NOTE_ROW_IN) / height, note, ha="left", va="bottom",
            fontsize=font_size - 2, color="#555555",
        )
    return fig


def _draw_key(
    fig, key: Sequence[tuple], title: str, x_in: float, top_in: float, width: float, height: float, font_size: float,
) -> None:
    """``title`` over ``key``'s (label, color) pairs, one to a row down from ``top_in``, a swatch before each label."""
    fig.text(x_in / width, top_in / height, title, ha="left", va="top", fontsize=font_size)
    for row, (label, color) in enumerate(key, start=1):
        y_in = top_in - (row + 0.5) * KEY_ROW_IN
        fig.patches.append(plt.Rectangle(
            (x_in / width, (y_in - KEY_SWATCH_IN / 2) / height), KEY_SWATCH_IN / width, KEY_SWATCH_IN / height,
            facecolor=color, linewidth=0, transform=fig.transFigure, figure=fig,
        ))
        fig.text((x_in + KEY_SWATCH_IN + 0.06) / width, y_in / height, label, ha="left", va="center", fontsize=font_size)


def _draw_odds(ax, table: pd.DataFrame, low: float, high: float) -> None:
    """
    Each row of ``table`` (bins in their columns' order) as its odds ratio
    and 95% interval at x = its position + 0.5, held within ``low``-``high``,
    with a line at 1.
    """
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.axhline(1, color="#777777", linewidth=0.6)
    for column, (_, row) in enumerate(table.iterrows()):
        if pd.isna(row["odds_ratio"]):
            continue
        x = column + 0.5
        ax.plot([x, x], [max(row["ci_low"], low), min(row["ci_high"], high)], color=ODDS_COLOR, linewidth=0.8)
        called = row["qvalue"] < FDR_THRESH
        ax.plot(
            x, min(max(row["odds_ratio"], low), high), marker="o", markersize=3, linestyle="",
            color=ODDS_COLOR, markerfacecolor=ODDS_COLOR if called else "white", markeredgewidth=0.8,
        )
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=2, width=0.6, pad=1)
    ax.minorticks_off()


def _bin_number(bin_id: str) -> str:
    """"Bin 150" as "150": the grid's columns are too narrow for the word."""
    return bin_id.removeprefix("Bin ")


def _draw_map(box, block, window, tree, x_in, block_in, rows_bottom, rows_in, font_size, numbered) -> None:
    """A bin's map: each row's contig around it, under its numbered genes."""
    lo, hi = window
    everything = pd.concat(
        [row["genes"].assign(row=leaf) for leaf, row in block["rows"].items()], ignore_index=True,
    )
    counts_by_gene = everything.groupby("gene")["row"].nunique()
    positions = everything.groupby("gene")["start"].median().sort_values()
    shared = [gene for gene in positions.index if counts_by_gene[gene] > 1]
    colors = {gene: SHARED_COLORS[i % len(SHARED_COLORS)] for i, gene in enumerate(shared)}

    ax = box(x_in, block_in, rows_bottom - AXIS_IN, rows_in + AXIS_IN)
    ax.set_xlim(lo, hi)
    ax.set_ylim(tree.span - 0.3 + AXIS_IN / ROW_IN, -0.7)
    for leaf in tree.leaves_list:
        row = block["rows"].get(leaf)
        y = tree.coords[leaf]["y"]
        if row is None:
            if leaf in block["carriers"]:
                ax.text((lo + hi) / 2, y, UNPLACED_NOTE, ha="center", va="center", fontsize=font_size - 2,
                        color="#555555", fontstyle="italic")
            continue
        for segment in row.get("segments", [row["extent"]]):
            ax.plot(segment, [y, y], color="#8a8f98", linewidth=0.6, zorder=1, solid_capstyle="butt")
            if row.get("split"):
                # The contig ends here: the usual mark of a break
                for end in segment:
                    if lo < end < hi:
                        ax.text(end, y, "//", ha="center", va="center", fontsize=font_size, color="#333333", zorder=4)
        for x_from, x_to in row.get("links", []):
            ax.add_patch(link_arc(x_from, x_to, y))
        for _, gene in row["genes"].iterrows():
            face = colors.get(gene["gene"], UNIQUE_COLOR)
            if gene["in_bin"]:
                ax.add_patch(gene_arrow(gene["start"], gene["stop"], y, ARROW_HEIGHT, face, BIN_OUTLINE, 0.8))
            else:
                ax.add_patch(gene_arrow(gene["start"], gene["stop"], y, ARROW_HEIGHT, face, "#ffffff", 0.3))
    # A kb scale along the bottom, from the start of the block's window
    # The finest spacing that leaves room between labels, but never so coarse
    # that only the first tick is drawn
    fitting = [step for step in TICK_STEPS_BP if step <= hi - lo] or [TICK_STEPS_BP[0]]
    step = next((step for step in fitting if (hi - lo) / step <= max(1, block_in / MIN_TICK_GAP_IN)), fitting[-1])
    ticks = np.arange(lo, hi + 1, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{(t - lo) / 1000:g}" + (" kb" if i == len(ticks) - 1 else "") for i, t in enumerate(ticks)])
    ax.tick_params(axis="x", length=2, pad=1, labelsize=font_size - 1)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_bounds(lo, hi)
    ax.spines["bottom"].set_position(("data", tree.span - 0.3))

    # The header: the bin's name over its genes, numbered for the key
    header = box(x_in, block_in, rows_bottom + rows_in, HEADER_IN)
    header.set_xlim(lo, hi)
    in_order = block["bin_genes"].sort_values(["start", "label"]).reset_index(drop=True)
    if numbered:
        draw_gene_labels(
            header, in_order.assign(label=[str(i) for i in range(1, len(in_order) + 1)]),
            lo, hi, y=0.0, text_offset=NUMBER_OFFSET_IN, font_size=font_size - 1,
            arrow_height=ARROW_HEIGHT * ROW_IN, rotation=0,
        )
    else:
        for _, gene in in_order.iterrows():
            header.add_patch(gene_arrow(gene["start"], gene["stop"], 0.0, ARROW_HEIGHT * ROW_IN, "#555555", "#333333", 0.6))
    header.set_ylim(-LABEL_BASE_IN, HEADER_IN - LABEL_BASE_IN)
    header.text(
        (lo + hi) / 2, HEADER_IN - LABEL_BASE_IN, block["name"], ha="center", va="top",
        fontsize=font_size, fontweight="bold",
    )
    header.axis("off")
