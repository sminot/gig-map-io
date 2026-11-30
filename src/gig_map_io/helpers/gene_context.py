"""
A bin's genes in the context of the genomes that carry them.

The gene map shows the genes of one bin on a single line. The context map
puts that line over one row per genome: the stretch of the contig carrying
the bin, with every gene on it drawn as an arrow, so that what surrounds the
bin -- and whether that neighborhood is the same from genome to genome --
can be read off directly.

Genes are colored by identity: the same gene is the same color in every
row, so conserved synteny appears as columns of matching color, and genes
found in only one of the rows shown are gray. The bin's own genes carry a
black outline.
"""

from __future__ import annotations

import textwrap
from typing import Dict, Sequence

import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Polygon

from .clustering import linkage_order

#: Twenty hues for the genes shared between rows, assigned by position so
#: that neighboring genes differ; genes unique to one row are gray
SHARED_COLORS = [plt.get_cmap("tab20")(i) for i in range(20)]
UNIQUE_COLOR = "#d9d9d9"

#: The key to the colors, printed beneath every map
KEY = "Same color: same gene.  Outlined: in the bin.  Gray: found in one of these genomes only."

#: What an arc over a row means, printed when there are any
LINK_KEY = "Arc: one contig, its pieces joined in the order they really run, which differs from the other rows."

#: What the rows below the dashed line are, printed when there are any
WITHOUT_BIN_KEY = "Below the dashed line: genomes with the bin's neighbors but not the bin, broken where it would sit."
BIN_OUTLINE = "#111111"

#: Row height and the arrow's share of it, in inches; the space above the
#: labels; the room the kb axis takes below the rows; and the footnote's
#: distance from the bottom edge
ROW_HEIGHT_IN = 0.22
#: The most the rows take, in inches, before they are packed closer, and the
#: closest they are packed: a 7 pt row label is about 0.1 in tall
MAX_ROWS_IN = 4.0
MIN_ROW_HEIGHT_IN = 0.11
TOP_PAD_IN = 0.05
AXIS_IN = 0.4
FOOTNOTE_PAD_IN = 0.03
#: The bin's own line above the rows, in inches: its arrows' height, how far
#: above it the labels begin, and the room below it
LABEL_ARROW_IN = 0.16
LABEL_OFFSET_IN = 0.3
#: In a compact map: how far above the bin's line its genes' numbers begin;
#: the space between the key to them and what lies above and below it; and
#: the room the kb axis takes with its unit on the last tick
NUMBER_OFFSET_IN = 0.12
KEY_GAP_IN = 0.06
COMPACT_AXIS_IN = 0.22
LABEL_BASE_IN = 0.1
#: Gap between the row labels and the rows, in inches
ROW_LABEL_PAD_IN = 0.08
#: A row's color square, between its label and the row: its largest side, and
#: the room the label moves left to make for it, in points
SWATCH_MAX_PT = 5.5
SWATCH_PAD_PT = 9.0
#: Upright labels are spaced this many font sizes apart
LABEL_PITCH = 1.3
#: Genes whose label starts with this go unlabeled when labeling every gene
#: would shrink the font: they say nothing about what the gene does
HYPOTHETICAL = "hypothetical protein"


def fit_labels(n: int, font_size: float, width_pt: float) -> tuple[float, float]:
    """
    The font size and spacing (both in points) for ``n`` upright labels in a
    panel ``width_pt`` wide: the spacing follows the font size, and the font
    shrinks when the labels would otherwise overflow the panel.
    """
    font = min(font_size, width_pt / (n * LABEL_PITCH))
    return font, font * LABEL_PITCH
ARROW_HEIGHT = 0.62
#: An arrowhead is this long, or two fifths of the gene if that is shorter
ARROWHEAD_BP = 250


def draw_gene_labels(
    ax: plt.Axes,
    genes: pd.DataFrame,
    x0: float,
    x1: float,
    y: float,
    text_offset: float,
    font_size: float,
    arrow_height: float = 0.0,
    rotation: float = 90,
) -> int:
    """
    Gene arrows along a line at ``y`` with each gene's label standing over it:
    labels sit at a fixed spacing (``LABEL_PITCH`` font sizes), centered over
    the genes, each tied to its gene by a leader line, which is what keeps
    them legible when genes are packed. If the labels would not fit between
    ``x0`` and ``x1`` at ``font_size``, the hypothetical proteins go
    unlabeled, and if the rest still do not fit the font shrinks.

    ``genes`` has ``start``, ``stop`` and ``label`` columns in the axes' x
    units. ``text_offset`` is how far above the line the labels begin, in
    y units; ``arrow_height`` draws the arrows as filled blocks of that
    height (in y units) rather than as line arrows. ``rotation`` 0 sets
    short labels, such as numbers, upright. Returns how many genes were left
    unlabeled.
    """
    genes = genes.sort_values(["start", "label"]).reset_index(drop=True)
    width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    labeled = genes
    if fit_labels(len(genes), font_size, width_pt)[0] < font_size:
        labeled = genes.loc[~genes["label"].str.startswith(HYPOTHETICAL)]
    font, pitch_pt = fit_labels(len(labeled), font_size, width_pt)
    pitch = pitch_pt * (x1 - x0) / width_pt
    block = len(labeled) * pitch
    center = (genes[["start", "stop"]].min().min() + genes[["start", "stop"]].max().max()) / 2
    left = min(max(center - block / 2, x0), x1 - block)
    for _, gene in genes.iterrows():
        if arrow_height > 0:
            ax.add_patch(gene_arrow(gene["start"], gene["stop"], y, arrow_height, "#555555", "#333333", 0.6))
        else:
            ax.annotate("", xytext=(gene["start"], y), xy=(gene["stop"], y), arrowprops=dict(arrowstyle="simple"))
    for i, (_, gene) in enumerate(labeled.iterrows()):
        label_x = left + (i + 0.5) * pitch
        ax.annotate(
            "", xytext=(label_x, y + text_offset), xy=(np.mean([gene["start"], gene["stop"]]), y + text_offset / 5),
            arrowprops=dict(arrowstyle="-", linewidth=0.6, color="#666666"),
        )
        ax.text(label_x, y + text_offset, gene["label"], rotation=rotation, fontsize=font,
                horizontalalignment="center", verticalalignment="bottom")
    return len(genes) - len(labeled)


def gene_key(labels: Sequence[str], width_pt: float, font_size: float, fig: plt.Figure) -> str:
    """
    The names of genes numbered 1, 2, ... in the order of ``labels``, as
    lines of running text no wider than ``width_pt``: "1: name; 2, 5: name;
    ..." with a name shared by several genes given once.
    """
    numbers = {}
    for i, label in enumerate(labels, start=1):
        numbers.setdefault(label, []).append(str(i))
    # A number is joined to its name by a non-breaking space, so a line never
    # ends between them
    entries = [f"{','.join(n)}:\u00a0{label}" for label, n in numbers.items()]
    text = "; ".join(entries)
    probe = fig.text(0, 0, text, fontsize=font_size)
    renderer = fig.canvas.get_renderer()
    characters = len(text)
    while True:
        wrapped = "\n".join(textwrap.wrap(text, characters))
        probe.set_text(wrapped)
        if probe.get_window_extent(renderer).width * 72 / fig.dpi <= width_pt:
            break
        characters = int(characters * 0.95)
    probe.remove()
    return wrapped


def unlabeled_note(n_unlabeled: int) -> str:
    """The footnote line for genes ``draw_gene_labels`` left unlabeled."""
    return f"Unlabeled: {n_unlabeled} hypothetical protein{'s' if n_unlabeled != 1 else ''}."


def gene_arrow(start: float, stop: float, y: float, height: float, face, edge, edge_width: float) -> Polygon:
    """A gene as a block arrow from ``start`` to ``stop``, pointing in the direction of transcription."""
    length = abs(stop - start)
    head = min(ARROWHEAD_BP, 0.4 * length)
    direction = 1 if stop >= start else -1
    tip = stop
    shoulder = stop - direction * head
    half = height / 2
    points = [
        (start, y - half), (shoulder, y - half), (tip, y),
        (shoulder, y + half), (start, y + half),
    ]
    return Polygon(points, closed=True, facecolor=face, edgecolor=edge, linewidth=edge_width, zorder=3)


def link_arc(x_from: float, x_to: float, y: float) -> PathPatch:
    """
    A curve over a row from one stretch of contig to the next, rising to
    the gap between rows, for a contig drawn in pieces.
    """
    base, peak = y + ARROW_HEIGHT / 2, y + 0.5
    path = Path(
        [(x_from, base), (x_from, peak), (x_to, peak), (x_to, base)],
        [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
    )
    return PathPatch(path, facecolor="none", edgecolor="#333333", linewidth=1.0, zorder=3)


def order_rows(presence: pd.DataFrame) -> list:
    """
    Rows ordered by hierarchical clustering on which genes they carry, so
    that genomes with the same neighborhood sit together.
    """
    return [presence.index[i] for i in linkage_order(presence.values.astype(bool), metric="jaccard", optimal=True)]


def plot_gene_context(
    bin_genes: pd.DataFrame,
    rows: Sequence[dict],
    window: tuple,
    width: float,
    font_size: float,
    note: str | None = None,
    color_key: Dict[str, str] | None = None,
    compact: bool = False,
    label: str | None = None,
    footnote: bool = True,
    row_height: float | None = None,
) -> plt.Figure:
    """
    Draw the context map.

    Parameters
    ----------
    bin_genes:
        The bin's genes with ``start``, ``stop`` (bp in the shared space) and
        ``label``.
    rows:
        One dict per genome: ``genome`` (display name), ``extent`` (the part
        of the contig inside the window, as (lo, hi)), and ``genes``, a
        DataFrame with ``gene``, ``start``, ``stop``, ``in_bin``. A row may
        carry ``segments``, the stretches of contig to draw where it is not
        continuous, ``links`` joining those stretches in the contig's own
        order (drawn as arcs above the row), and ``without_bin`` for a genome
        shown for context that lacks the bin; those come last, below a dashed
        line.
    window:
        (lo, hi) of the region drawn, in bp.
    note:
        A line for the footnote above the key to the colors, such as how many
        of the bin's genes lie outside the window. Like every figure here
        the map has no title.
    color_key:
        What the rows' colors mean, label to color, drawn at the bottom left.
        A row's ``color``, where it has one, is a square between its label
        and the row, such as the species color a tree beside it uses. A
        row with ``boxed`` true has its label boxed.
    compact:
        Draw the map to share a page with others: the bin's genes numbered
        and named in a key beneath the map, a few lines in place of a fan of
        labels as tall as the longest name; the rows packed as closely as
        their labels allow, unless ``row_height`` says otherwise; and the
        scale's unit on its last tick rather than a line of its own.
    label:
        A name for the bin, such as its organism and number, beside its genes
        where the rows carry their genomes' names.
    footnote:
        Print the notes and the key to the colors and lines beneath the map;
        a figure whose caption says them can leave them out.
    row_height:
        Each row's height in inches, exactly, in place of one that shrinks
        from ``ROW_HEIGHT_IN`` as rows are added, with some room around them.
    """
    lo, hi = window
    n_rows = len(rows)
    # A map of many genomes packs its rows closer, so that it stays a page tall
    if compact and row_height is None:
        row_height = MIN_ROW_HEIGHT_IN
    if row_height is not None:
        # Each row exactly that tall: the y range below spans n_rows + 0.4 rows
        rows_height = row_height * (n_rows + 0.4)
    else:
        row_height = min(ROW_HEIGHT_IN, max(MIN_ROW_HEIGHT_IN, MAX_ROWS_IN / n_rows))
        rows_height = row_height * n_rows + 0.55
    # The height is a placeholder until the labels are drawn and measured
    fig = plt.figure(figsize=(width, 1.0))
    gs = fig.add_gridspec(2, 1, hspace=0, right=0.98)
    top = fig.add_subplot(gs[0])
    main = fig.add_subplot(gs[1], sharex=top)

    # Colors by gene: shared genes take a hue in order of position
    everything = pd.concat([row["genes"].assign(row=i) for i, row in enumerate(rows)], ignore_index=True)
    counts = everything.groupby("gene")["row"].nunique()
    positions = everything.groupby("gene")["start"].median().sort_values()
    shared = [gene for gene in positions.index if counts[gene] > 1]
    colors = {gene: SHARED_COLORS[i % len(SHARED_COLORS)] for i, gene in enumerate(shared)}

    for i, row in enumerate(rows):
        y = n_rows - 1 - i
        if row.get("without_bin") and not rows[i - 1].get("without_bin"):
            main.axhline(y + 0.5, color="#8a8f98", linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
        for segment in row.get("segments", [row["extent"]]):
            main.plot(segment, [y, y], color="#8a8f98", linewidth=1.0, zorder=1, solid_capstyle="butt")
        for x_from, x_to in row.get("links", []):
            main.add_patch(link_arc(x_from, x_to, y))
        for _, gene in row["genes"].iterrows():
            face = colors.get(gene["gene"], UNIQUE_COLOR)
            if gene["in_bin"]:
                main.add_patch(gene_arrow(gene["start"], gene["stop"], y, ARROW_HEIGHT, face, BIN_OUTLINE, 1.1))
            else:
                main.add_patch(gene_arrow(gene["start"], gene["stop"], y, ARROW_HEIGHT, face, "#ffffff", 0.4))
    main.set_yticks(range(n_rows))
    main.set_yticklabels([row["genome"] for row in reversed(rows)], fontsize=font_size - 1)
    main.set_ylim(-0.7, n_rows - 0.3)
    main.tick_params(axis="y", length=0)
    for tick_label, row in zip(main.get_yticklabels(), reversed(rows)):
        if row.get("boxed"):
            tick_label.set_bbox(dict(boxstyle="square,pad=0.15", facecolor="none", edgecolor=BIN_OUTLINE, linewidth=0.8))
    swatches = [(n_rows - 1 - i, row["color"]) for i, row in enumerate(rows) if row.get("color")]
    if swatches:
        main.tick_params(axis="y", pad=SWATCH_PAD_PT)
        side = min(SWATCH_MAX_PT, 0.7 * row_height * 72)
        at_left = transforms.blended_transform_factory(main.transAxes, main.transData) + transforms.ScaledTranslation(
            -SWATCH_PAD_PT / 2 / 72, 0, fig.dpi_scale_trans
        )
        ys, swatch_colors = zip(*swatches)
        main.scatter(
            [0] * len(ys), ys, s=side ** 2, c=list(swatch_colors), marker="s", linewidths=0,
            transform=at_left, clip_on=False, zorder=3,
        )
    for side in ("top", "right", "left"):
        main.spines[side].set_visible(False)

    # A kb scale along the bottom, counted from the start of the window
    ticks = np.arange(lo, hi + 1, _tick_step(hi - lo))
    main.set_xlim(lo, hi)
    main.set_xticks(ticks)
    tick_labels = [f"{(t - lo) / 1000:g}" for t in ticks]
    if compact:
        tick_labels[-1] += " kb"
    else:
        main.set_xlabel("kb", fontsize=font_size)
    main.set_xticklabels(tick_labels, fontsize=font_size - 1)

    # The left margin holds the longest row label, which sets the width the
    # bin's labels have to fit in
    renderer = fig.canvas.get_renderer()
    row_label_in = max(label.get_window_extent(renderer).width for label in main.get_yticklabels()) / fig.dpi
    if swatches:
        row_label_in += SWATCH_PAD_PT / 72
    gs.update(left=(row_label_in + ROW_LABEL_PAD_IN) / width)

    # The bin alone, labeled, above the rows, its y units inches; the panel
    # is as tall as the longest label drawn
    offset = NUMBER_OFFSET_IN if compact else LABEL_OFFSET_IN
    in_order = bin_genes.sort_values(["start", "label"]).reset_index(drop=True)
    n_unlabeled = draw_gene_labels(
        top, in_order.assign(label=[str(i) for i in range(1, len(in_order) + 1)]) if compact else in_order,
        lo, hi, y=0.0, text_offset=offset, font_size=font_size, arrow_height=LABEL_ARROW_IN,
        rotation=0 if compact else 90,
    )
    label_in = max(text.get_window_extent(renderer).height for text in top.texts) / fig.dpi
    top.set_ylim(-LABEL_BASE_IN, offset + label_in)
    top.axis("off")
    label_height = LABEL_BASE_IN + offset + label_in
    if label is not None:
        # In the row labels' column, level with the bin's genes
        top.annotate(
            label, xy=(lo, 0.0), xytext=(-ROW_LABEL_PAD_IN * 72, 0), textcoords="offset points",
            ha="right", va="center", fontsize=font_size,
        )

    key = KEY
    if any(row.get("without_bin") for row in rows):
        key = f"{WITHOUT_BIN_KEY}\n{key}"
    if any(row.get("links") for row in rows):
        key = f"{LINK_KEY}\n{key}"
    notes = [note] if note else []
    if n_unlabeled:
        notes.append(unlabeled_note(n_unlabeled))
    footnote_text = fig.text(
        0.98, 0, "\n".join(notes + [key]) if footnote else "", ha="right", va="bottom",
        fontsize=font_size - 1, color="#555555",
    )
    names = None
    if compact:
        names = fig.text(
            0.01, 0, gene_key(in_order["label"], 0.97 * width * 72, font_size - 1, fig),
            ha="left", va="bottom", fontsize=font_size - 1,
        )
    legend = None
    if color_key:
        legend = fig.legend(
            handles=[
                Line2D([], [], marker="s", linestyle="", markersize=SWATCH_MAX_PT, markeredgewidth=0, color=color)
                for color in color_key.values()
            ],
            labels=list(color_key), loc="lower left", bbox_to_anchor=(0.01, 0), ncol=len(color_key),
            frameon=False, fontsize=font_size - 1, handletextpad=0.3, columnspacing=1.2, borderaxespad=0,
        )
    footnote_in = footnote_text.get_window_extent(renderer).height / fig.dpi if footnote else 0.0
    names_in = names.get_window_extent(renderer).height / fig.dpi + KEY_GAP_IN if names is not None else 0.0
    bottom_in = (COMPACT_AXIS_IN if compact else AXIS_IN) + FOOTNOTE_PAD_IN + footnote_in + names_in
    fig_height = TOP_PAD_IN + label_height + rows_height + bottom_in
    fig.set_figheight(fig_height)
    footnote_text.set_y(FOOTNOTE_PAD_IN / fig_height)
    if names is not None:
        names.set_y((FOOTNOTE_PAD_IN + footnote_in + KEY_GAP_IN / 2) / fig_height)
    if legend is not None:
        legend.set_bbox_to_anchor((0.01, FOOTNOTE_PAD_IN / fig_height), transform=fig.transFigure)
    gs.set_height_ratios([label_height, rows_height])
    gs.update(top=1 - TOP_PAD_IN / fig_height, bottom=bottom_in / fig_height)
    return fig


def _tick_step(span: float) -> float:
    """A tick spacing in bp that gives at most eight ticks."""
    for step in (1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000):
        if span / step <= 8:
            return step
    return 1000000
