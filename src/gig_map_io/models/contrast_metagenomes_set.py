"""
ContrastMetagenomesSet: one case/control comparison across every organism.
"""

from functools import cached_property
import logging
from pathlib import Path
from typing import Dict, Iterable

from plotly import graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from scipy import stats

from gig_map_io.helpers.clustering import linkage_order
from gig_map_io.helpers.make_lines import make_lines
from gig_map_io.helpers.save_image import save_image
from gig_map_io.helpers.observed_expected import (
    expected_counts, plot_observed_expected, plot_observed_expected_heatmap,
)
from gig_map_io.helpers.sidebar import add_category_sidebar
from gig_map_io.helpers.phylogeny import Phylogeny
from gig_map_io.helpers.significance import DIRECTIONS, add_significance, call_direction, significance_stars
from gig_map_io.helpers.style import (
    DENSE_MARKER_OPACITY, FDR_THRESH, LEFT_TOP_LEGEND, MIN_ABS_LOG2_FOLD_CHANGE, QUALITATIVE, SIMPLE_TEMPLATE, SPECIES_PALETTE, TEMPLATE,
    THRESHOLD_LINE, TOP_LEGEND, ZERO_LINE, group_colors, organism_colors, organism_order,
)
from .contrast_metagenomes import (
    ASSOCIATION_HOVER, ASSOCIATION_LABELS, LOG2_FOLD_CHANGE_LABEL, MIN_MARKER_PX, SIZE_BY_ABUNDANCE,
    ContrastMetagenomes,
    _BEYOND_META, add_low_abundance, ma_figure, mark_beyond_axis, volcano_figure,
)
from .dataset_dict import DatasetDict
from .sample_group import _key as _label_key

logger = logging.getLogger(__name__)


class ContrastMetagenomesSet(DatasetDict):
    """
    Representation of a set of contrast-metagenomes.
    """
    def __init__(self, directory_dict: Dict[str, str | Path], parameter: str) -> None:
        super().__init__(directory_dict)
        self.parameter = parameter

    @cached_property
    def contrast_metagenomes(self) -> Dict[str, ContrastMetagenomes]:
        return {key: ContrastMetagenomes(self.directory_dict[key], self.parameter) for key in self.directory_dict.keys()}

    def __repr__(self) -> str:
        return f"ContrastMetagenomesSet(directory_dict={self.directory_dict}, parameter={self.parameter})"

    def __len__(self) -> int:
        return len(self.contrast_metagenomes)

    @cached_property
    def pangenome_names(self) -> list[str]:
        return list(self.contrast_metagenomes.keys())

    def __contains__(self, pangenome_name: str) -> bool:
        return pangenome_name in self.contrast_metagenomes

    def __getitem__(self, pangenome_name: str) -> ContrastMetagenomes:
        return self.contrast_metagenomes[pangenome_name]

    @cached_property
    def metadata(self) -> pd.DataFrame:
        """
        The sample metadata of every contrast merged into one table. Where
        two contrasts disagree about a value, the first wins and a warning
        is logged.
        """
        long = (
            pd.concat([
                contrast.metadata.reset_index().melt(id_vars=["index"], var_name="variable", value_name="value")
                for contrast in self.contrast_metagenomes.values()
            ])
            .dropna(subset=["value"])
            .drop_duplicates()
            .sort_values(by=["index", "variable"])
        )
        for ix, val in long.groupby(["index", "variable"])["value"]:
            if len(val) > 1:
                logger.warning(f"Value {val} differs between contrasts for {ix}")
        return (
            long
            .groupby(["index", "variable"])
            .head(1)
            .pivot(index="index", columns="variable", values="value")
        )

    @cached_property
    def rpkm(self) -> pd.DataFrame:
        """
        RPKM from all contrasts.
        The pangenome name is added as the first level of the column index.
        """
        return (
            pd.concat([
                contrast.rpkm.T.assign(pangenome=pangenome_name).reset_index().set_index(['pangenome', 'index']).T
                for pangenome_name, contrast in self.contrast_metagenomes.items()
            ], axis=1).fillna(0)
        )

    @cached_property
    def association(self) -> pd.DataFrame:
        """
        The association results of every contrast, with the q-values
        recomputed across all of them, among the bins that pass the
        abundance filter.
        """
        df = pd.concat([
            contrast.association.assign(pangenome=pangenome_name)
            for pangenome_name, contrast in self.contrast_metagenomes.items()
        ], ignore_index=True)
        return add_significance(df).sort_values(by=["pangenome", "pvalue", "feature"])

    def _organism_scatter(self, df: pd.DataFrame, x: str, y: str, marker: dict, **kwargs) -> go.Figure:
        """
        A scatter of bins colored by organism, named in the hover by
        organism and bin, with the fixed organism colors and order.
        """
        df = df.assign(hover_name=df["pangenome"] + "<br>" + df["feature"])
        fig = px.scatter(
            data_frame=df,
            x=x,
            y=y,
            color="pangenome",
            color_discrete_map=organism_colors(self.pangenome_names),
            category_orders={"pangenome": organism_order(self.pangenome_names)},
            hover_name="hover_name",
            template=TEMPLATE,
            **kwargs,
        )
        fig.update_traces(marker=dict(marker, line_width=0))
        return fig

    def _organism_traces(self) -> dict:
        """``px.scatter`` arguments that color bins by organism, as everywhere, and size them by abundance."""
        return dict(
            hover_name="hover_name",
            color="pangenome",
            color_discrete_map=organism_colors(self.pangenome_names),
            category_orders={"pangenome": organism_order(self.pangenome_names)},
            hover_data=ASSOCIATION_HOVER,
            opacity=DENSE_MARKER_OPACITY,
            **SIZE_BY_ABUNDANCE,
        )

    def volcano_plot(
        self,
        fdr_thresh: float = FDR_THRESH,
        max_abs_log2_fold_change: float = 4.0,
        show_low_abundance: bool = False,
        width: int = 650,
        height: int = 450,
        file_prefix: str | None = None,
        **kwargs
    ) -> go.Figure:
        """
        Volcano plot from the association results, colored by organism; see
        ``volcano_figure`` for its two versions.
        """
        df = self.association.assign(hover_name=lambda d: d["pangenome"] + "<br>" + d["feature"])
        fig = volcano_figure(
            df, fdr_thresh, max_abs_log2_fold_change, show_low_abundance,
            width=width,
            height=height,
            **self._organism_traces(),
            **kwargs
        )
        fig.update_traces(marker_line_width=0, marker_sizemin=MIN_MARKER_PX)
        save_image(fig, file_prefix)
        return fig

    def ma_plot(
        self,
        max_abs_log2_fold_change: float = 4.0,
        width: int = 650,
        height: int = 450,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """M-A plot from the association results, colored by organism (see ``ma_figure``)."""
        df = self.association.assign(hover_name=lambda d: d["pangenome"] + "<br>" + d["feature"])
        fig = ma_figure(df, max_abs_log2_fold_change, width=width, height=height, **self._organism_traces())
        fig.update_traces(marker_line_width=0, marker_sizemin=MIN_MARKER_PX)
        save_image(fig, file_prefix)
        return fig

    def bin_abundance_heatmap(
        self,
        features: pd.MultiIndex,
        annotation_cols: dict[str, str] | None = None,
        annotation_labels: dict[str, dict] | None = None,
        annotation_orders: dict[str, list] | None = None,
        width: int = 520,
        height: int | None = None,
        annotation_width_fraction: float = 0.1,
        file_prefix: str | None = None,
        correlation_prefix: str | None = None,
        carriers: pd.DataFrame | None = None,
        carriers_prefix: str | None = None,
        carriers_scale: bool = True,
        bin_order: str = "cluster",
        boxed_bins: Iterable[tuple] = (),
        carrier_tree: Phylogeny | None = None,
        carrier_labels: Dict[str, str] | None = None,
        associations: Dict[str, pd.DataFrame] | None = None,
        associations_prefix: str | None = None,
    ) -> go.Figure:
        """
        The abundance of a set of bins across samples, log10(RPKM + 1), with
        the Spearman correlation between every pair of bins beneath it and,
        optionally, a column of sample annotations beside it. Samples, and
        unless ``bin_order`` says otherwise the bins, are each ordered by
        hierarchical clustering. The correlation
        cells are square, and the height follows the number of bins unless
        given.

        Parameters
        ----------
        features : pd.MultiIndex
            (pangenome, bin) pairs, each a bin of the corresponding contrast.
        annotation_cols : dict, optional
            Metadata columns to show beside the samples, mapped to the label
            each is displayed under.
        annotation_labels : dict, optional
            Display names for the values of an annotation column, keyed by
            the column's display label: ``{"GvHD": {"1": "Case", "0": "Control"}}``.
        annotation_orders : dict, optional
            Order of the (display) values of an annotation column, keyed the
            same way. A two-level column is colored as a contrast, with the
            first level the case-like one.
        annotation_width_fraction : float
            Fraction of the figure width given to the annotation column.
        correlation_prefix : str, optional
            Write the correlation as a figure of its own, under this prefix,
            instead of beneath the abundance: the same width and columns, so
            that the two drawn one above the other line up bin for bin, and
            each can be a panel of its own. ``height`` is then the abundance
            figure's alone.
        carriers : pd.DataFrame, optional
            The share of each bin's genes in each reference genome, as
            ``Study.bin_carrier_shares`` gives it. Drawn under
            ``carriers_prefix`` as a third figure of the same width and
            columns, to go beneath the correlation: one row per genome,
            grouped by species, each named beside its block in the left
            margin, which all three figures widen to keep the bins in line;
            the bins are then named beneath it rather than beneath the
            correlation. Needs ``correlation_prefix``.
        carriers_scale : bool
            Draw the carriers' color bar; without it, where every share is
            near none or all, the figure is that much shorter.
        bin_order : str
            "cluster" to order the bins by clustering, as the samples are;
            "name" by organism, then bin number; "given" as ``features``
            lists them.
        boxed_bins : iterable of (pangenome, bin)
            Bins whose names beneath the carriers are boxed, a box around
            each run of neighboring ones, to point to a figure that takes
            them further.
        carrier_tree : Phylogeny, optional
            Order the carriers' rows by this tree instead of by species, as
            ``Study.bin_tree_shares`` gives the tree, the rows (``carriers``)
            and their names (``carrier_labels``): the tree and the names are
            drawn in the left margin, which all the figures widen to keep the
            bins in line, and the annotation column counts the bins each row
            carries (at least half of a bin's genes).
        associations : dict, optional
            Per study (its label, in the order to draw them), each bin's
            ``log2_fold_change``, ``qvalue`` and ``call``, indexed by
            (pangenome, bin), as ``Study.bin_associations`` gives them: drawn
            under ``associations_prefix`` as a figure of the same width and
            columns, to go above the abundance, a bar per study for every
            bin, cut off at ±``MAX_ASSOCIATION_LOG2`` with a triangle beyond,
            and asterisks where a bin is called associated.
        """
        if carriers is not None and (correlation_prefix is None or carriers_prefix is None):
            raise ValueError("carriers is drawn as a figure of its own: give correlation_prefix and carriers_prefix")
        rpkm = pd.DataFrame({
            f"{pangenome} / {feature}": self.contrast_metagenomes[pangenome].rpkm[feature]
            for pangenome, feature in features
        })
        if bin_order == "cluster":
            columns = linkage_order(rpkm.fillna(0).values.T)
        elif bin_order == "name":
            # "Alistipes / Bin 100" by organism, then by the bin's number
            names = [(pangenome, int(feature.split()[-1])) for pangenome, feature in features]
            columns = sorted(range(len(names)), key=names.__getitem__)
        elif bin_order == "given":
            columns = list(range(len(features)))
        else:
            raise ValueError(f"bin_order is 'cluster', 'name' or 'given', not {bin_order!r}")
        rpkm = rpkm.iloc[linkage_order(rpkm.fillna(0).values), columns]
        sorted_samples = rpkm.index.tolist()
        sorted_features = rpkm.columns.tolist()
        corr_sorted = rpkm.corr(method="spearman").loc[sorted_features, sorted_features]

        annotations = None
        if annotation_cols:
            annotations = self.metadata.reindex(index=sorted_samples, columns=list(annotation_cols)).rename(columns=annotation_cols)
            for col, labels in (annotation_labels or {}).items():
                labels = {_label_key(k): v for k, v in labels.items()}
                annotations[col] = annotations[col].map(
                    lambda v: labels.get(_label_key(v), v) if pd.notnull(v) else v
                )
        annotation_orders = annotation_orders or {}

        # Row 1: [annotations | abundance], sharing the sample axis;
        # row 2: [            | correlation], sharing the bin axis with the abundance.
        # The correlation panel is as tall as the bin columns are wide, so
        # that its cells come out square
        rpkm_col = 2 if annotations is not None else 1
        longest = max(len(name) for name in sorted_features)
        # Drawn as separate figures, the color bars lie beneath their plots,
        # leaving the width to the bins; drawn as one, beside them
        separate = correlation_prefix is not None
        margin = dict(l=70, r=SEPARATE_RIGHT_PX if separate else 110, t=50, b=45 + int(LABEL_CHAR_PX * longest))
        if carrier_tree is not None:
            # The tree and the rows' names fill a left margin all the figures
            # share, so that the bins stay in line; the figures widen with it
            left_px = TREE_MARGIN_PX + SPECIES_LABEL_PAD_PX + int(
                LABEL_CHAR_PX * max(len(name) for name in (carrier_labels or {}).values())
            )
            width += max(0, left_px - margin["l"])
            margin["l"] = max(margin["l"], left_px)
        bins_px = (width - margin["l"] - margin["r"]) * (1.0 - annotation_width_fraction if annotations is not None else 1.0)
        column_widths = [annotation_width_fraction, 1.0 - annotation_width_fraction] if annotations is not None else None
        abundance = go.Heatmap(
            z=np.log10(rpkm + 1).values,
            x=sorted_features,
            y=sorted_samples,
            colorscale="Blues",
            name="RPKM",
            # Titles turned on end: the two bars are then the same width, so
            # the figures keep the same margins and their bins line up
            colorbar=dict(title=dict(text="log<sub>10</sub>(RPKM+1)", side="right"), yanchor="top", y=1.0, x=1.02, thickness=14),
        )
        correlation = go.Heatmap(
            z=corr_sorted.values,
            x=sorted_features,
            y=sorted_features,
            colorscale="RdBu_r",
            zmid=0,
            name="Spearman r",
            colorbar=dict(title=dict(text="Spearman r", side="right"), yanchor="bottom", y=0.0, x=1.02, thickness=14),
        )

        if correlation_prefix is None:
            if height is None:
                height = int(margin["t"] + margin["b"] + ABUNDANCE_PANEL_PX + HEATMAP_GAP_PX + bins_px)
            plot_height = height - margin["t"] - margin["b"]
            row_heights = [(plot_height - HEATMAP_GAP_PX - bins_px) / plot_height, bins_px / plot_height]
            fig = make_subplots(
                rows=2,
                cols=rpkm_col,
                specs=[[{}, {}], [None, {}]] if annotations is not None else [[{}], [{}]],
                shared_xaxes=True,
                shared_yaxes=annotations is not None,
                column_widths=column_widths,
                row_heights=row_heights,
                horizontal_spacing=0.02,
                vertical_spacing=HEATMAP_GAP_PX / plot_height,
            )
            fig.add_trace(abundance.update(colorbar_len=row_heights[0]), row=1, col=rpkm_col)
            fig.add_trace(correlation.update(colorbar_len=row_heights[1]), row=2, col=rpkm_col)
            correlation_fig, correlation_row = fig, 2
        else:
            # Two figures of the same width, margins and columns, so that,
            # drawn one above the other at the same width, their bins line up.
            # The bins are named once, beneath the correlation, and need no
            # axis title there: the names say what they are
            fig = make_subplots(
                rows=1, cols=rpkm_col, shared_yaxes=annotations is not None,
                column_widths=column_widths, horizontal_spacing=0.02,
            )
            fig.add_trace(abundance.update(colorbar_len=1.0), row=1, col=rpkm_col)
            correlation_fig = make_subplots(
                rows=1, cols=rpkm_col, specs=[[None, {}]] if annotations is not None else [[{}]],
                column_widths=column_widths, horizontal_spacing=0.02,
            )
            correlation_fig.add_trace(correlation.update(colorbar_len=1.0), row=1, col=rpkm_col)
            correlation_margin = dict(margin, t=HEATMAP_GAP_PX, b=margin["b"] - AXIS_TITLE_PX)
            correlation_fig.update_layout(
                width=width,
                height=int(correlation_margin["t"] + correlation_margin["b"] + bins_px),
                template=TEMPLATE,
                showlegend=False,
                margin=correlation_margin,
            )
            correlation_row = 1
            height = height or int(margin["t"] + HEATMAP_GAP_PX + ABUNDANCE_PANEL_PX)
            margin = dict(margin, b=HEATMAP_GAP_PX)

        carriers_fig = None
        names_fig = correlation_fig
        if carriers is not None:
            carriers_margin = dict(correlation_margin, t=margin["t"])
            if carrier_tree is not None:
                # Set above the samples, the tree's rows leave the bins named
                # beneath the correlation, at the foot of the stack
                carriers_fig = self._carrier_tree_figure(
                    carriers, carrier_tree, carrier_labels or {}, sorted_features, rpkm_col, column_widths, width,
                    dict(carriers_margin, b=HEATMAP_GAP_PX),
                )
                carriers_fig.update_xaxes(showticklabels=False, ticks="", row=1, col=rpkm_col)
            else:
                # The bins are named beneath the carriers instead
                correlation_fig.update_layout(
                    margin=dict(correlation_margin, b=HEATMAP_GAP_PX), height=int(2 * HEATMAP_GAP_PX + bins_px),
                )
                correlation_fig.update_xaxes(showticklabels=False, ticks="", row=1, col=rpkm_col)
                carriers_fig = self._carriers_figure(
                    carriers, sorted_features, rpkm_col, column_widths, width, carriers_margin,
                )
                names_fig = carriers_fig
            if not carriers_scale:
                carriers_fig.update_traces(showscale=False, selector=dict(type="heatmap"))
        boxed = {f"{pangenome} / {feature}" for pangenome, feature in boxed_bins}
        boxed_at = [i for i, name in enumerate(sorted_features) if name in boxed]
        # Pixel heights below the axis, which the print redraw keeps, so the
        # box stays on the names however the plot is scaled
        names_px = BOX_PAD_PX + int(LABEL_CHAR_PX * max((len(sorted_features[i]) for i in boxed_at), default=0))
        runs = np.split(np.array(boxed_at), np.where(np.diff(boxed_at) > 1)[0] + 1) if boxed_at else []
        # Every bin named, upright, which plotly would thin out or tilt in a narrow cell
        names_fig.update_xaxes(tickmode="array", tickvals=sorted_features, tickangle=90, row=1, col=rpkm_col)
        names_axis = names_fig.get_subplot(1, rpkm_col).xaxis.plotly_name.replace("axis", "")
        for run in runs:
            names_fig.add_shape(
                type="rect", xref=names_axis, yref="paper",
                x0=run[0] - 0.5, x1=run[-1] + 0.5, ysizemode="pixel", yanchor=0, y0=-2, y1=-names_px,
                line=dict(color="#111111", width=1),
            )

        if separate:
            # Each color bar across the foot of its plot, clear of the bins'
            # names where the figure carries them, the figure deepened to hold
            # it; placed in pixels, which the print redraw keeps
            for figure in (fig, correlation_fig, carriers_fig):
                if figure is None:
                    continue
                scaled = [trace for trace in figure.select_traces(selector=dict(type="heatmap")) if trace.showscale is not False]
                if not scaled:
                    continue
                below = (names_fig.layout.margin.b or 0) if figure is names_fig else COLORBAR_PAD_PX
                for trace in scaled:
                    title = trace.colorbar.title.text
                    trace.colorbar = dict(
                        orientation="h", x=0, xanchor="left", y=0, yanchor="top", ypad=below,
                        lenmode="pixels", len=COLORBAR_LEN_PX, thickness=COLORBAR_THICKNESS_PX,
                        title=dict(text=title, side="top"),
                    )
                figure.update_layout(
                    margin=dict(b=(figure.layout.margin.b or 0) + COLORBAR_BAND_PX),
                    height=(figure.layout.height or height or 0) + COLORBAR_BAND_PX if figure is not fig else None,
                )
            height = (height or 0) + COLORBAR_BAND_PX
            margin = dict(margin, b=margin["b"] + COLORBAR_BAND_PX)

        if annotations is not None:
            for col_idx, col in enumerate(annotations.columns):
                present = annotations[col].dropna().unique().tolist()
                if col in annotation_orders:
                    categories = [v for v in annotation_orders[col] if v in present]
                    colors = group_colors(annotation_orders[col])
                else:
                    categories = sorted(present, key=str)
                    colors = dict(zip(categories, QUALITATIVE))
                add_category_sidebar(fig, annotations[col], categories, colors, row=1, col=1, x=col_idx, legend_group=col)
                # The column is headed with its name already, and a legend
                # repeating it is too wide for the plot in a narrow cell, where
                # plotly wraps it
                fig.update_traces(legendgrouptitle_text=None, selector=dict(legendgroup=col))
            # Integer positions with named ticks, so that the columns sit
            # flush with no categorical padding
            fig.update_xaxes(
                tickmode="array",
                tickvals=list(range(len(annotations.columns))),
                ticktext=annotations.columns.tolist(),
                tickangle=0,
                side="top",
                ticks="",
                range=[-0.5, len(annotations.columns) - 0.5],
                showticklabels=True,
                row=1, col=1,
            )
            fig.update_yaxes(showticklabels=False, ticks="", row=1, col=1)

        # The categorical legend runs along the top, leaving the right margin
        # to the two color bars
        fig.update_layout(
            width=width,
            height=height,
            template=TEMPLATE,
            showlegend=annotations is not None,
            # One row, hung from the top of the canvas, since a fraction of a
            # short plot puts it on the column's name
            legend=dict(TOP_LEGEND, traceorder="normal", yref="container", y=1.0, yanchor="top"),
            margin=margin,
        )
        fig.update_yaxes(title_text="Samples", row=1, col=1)
        correlation_fig.update_yaxes(title_text="Pangenome bin", showticklabels=False, ticks="", row=correlation_row, col=rpkm_col)
        if correlation_prefix is None:
            correlation_fig.update_xaxes(title_text="Pangenome bin", row=correlation_row, col=rpkm_col)
        fig.update_xaxes(showticklabels=False, ticks="", row=1, col=rpkm_col)
        fig.update_yaxes(showticklabels=False, ticks="", row=1, col=rpkm_col)
        save_image(fig, file_prefix)
        if correlation_prefix is not None:
            save_image(correlation_fig, correlation_prefix)
        if carriers_fig is not None:
            save_image(carriers_fig, carriers_prefix)
        if associations:
            save_image(
                self._associations_figure(
                    associations, sorted_features, rpkm_col, column_widths, width,
                    dict(margin, t=ASSOCIATION_TOP_PX, b=HEATMAP_GAP_PX),
                ),
                associations_prefix,
            )
        return fig

    @staticmethod
    def _carrier_tree_figure(
        carriers: pd.DataFrame, tree: Phylogeny, labels: Dict[str, str], features: list, bins_col: int,
        column_widths, width: int, margin: dict,
    ) -> go.Figure:
        """
        The share of each bin's genes in each row of ``tree``, the tree and
        the rows' names in the left margin, as described under
        ``bin_abundance_heatmap``. Drawn in pixels from the plot's left edge,
        which the print redraw keeps, the tree stays where the margin is.
        """
        shares = carriers.set_axis([f"{pangenome} / {feature}" for pangenome, feature in carriers.columns], axis=1)[features]
        leaves = tree.leaves_list
        shares = shares.reindex(leaves)
        ys = [tree.coords[leaf]["y"] for leaf in leaves]
        carried = (shares >= 0.5).sum(axis=1)

        fig = make_subplots(
            rows=1, cols=bins_col, shared_yaxes=True, column_widths=column_widths, horizontal_spacing=0.02,
        )
        fig.add_trace(
            go.Heatmap(
                z=shares.values, x=features, y=ys,
                text=np.repeat(np.array([labels.get(leaf, leaf) for leaf in leaves])[:, None], len(features), axis=1),
                colorscale=[[0.0, CARRIER_ABSENT_COLOR], [1.0, CARRIER_PRESENT_COLOR]], zmin=0, zmax=1,
                colorbar=dict(
                    title=dict(text="Share of bin's genes", side="right"), yanchor="top", y=1.0, x=1.02,
                    thickness=14, len=1.0, tickformat=".0%",
                ),
                hovertemplate="%{text}<br>%{x}: %{z:.0%} of its genes<extra></extra>",
            ),
            row=1, col=bins_col,
        )
        if bins_col == 2:
            fig.add_trace(
                go.Heatmap(
                    z=carried.values[:, None], x=[0], y=ys, text=carried.values[:, None], texttemplate="%{text}",
                    colorscale="Purples", zmin=-0.5, zmax=len(features), showscale=False,
                    hovertemplate="%{text} bins<extra></extra>",
                ),
                row=1, col=1,
            )
            fig.update_xaxes(
                tickmode="array", tickvals=[0], ticktext=["Bins"], tickangle=0, side="top", ticks="",
                range=[-0.5, 0.5], showticklabels=True, row=1, col=1,
            )
        # The tree and names, in pixels left of the plot: depth runs from the
        # margin's left edge to the names
        depth = max(c["x"] for c in tree.coords.values()) or 1.0

        def to_px(x):
            return -margin["l"] + TREE_PAD_PX + x / depth * (TREE_MARGIN_PX - 2 * TREE_PAD_PX)

        line = dict(color="#222222", width=1)
        for parent, children in tree.children.items():
            for child in children:
                p, c = tree.coords[parent], tree.coords[child]
                fig.add_shape(type="line", xref="paper", xsizemode="pixel", xanchor=0, yref="y",
                              x0=to_px(p["x"]), x1=to_px(p["x"]), y0=p["y"], y1=c["y"], line=line)
                fig.add_shape(type="line", xref="paper", xsizemode="pixel", xanchor=0, yref="y",
                              x0=to_px(p["x"]), x1=to_px(c["x"]), y0=c["y"], y1=c["y"], line=line)
        for leaf, y in zip(leaves, ys):
            if leaf in tree.collapsed:
                fig.add_annotation(x=0, xref="paper", y=y, yref="y", text="\u25c0", showarrow=False,
                                   xanchor="left", xshift=to_px(tree.coords[leaf]["x"]), font=dict(size=9))
            fig.add_annotation(x=0, xref="paper", y=y, yref="y", text=labels.get(leaf, leaf), showarrow=False,
                               xanchor="right", xshift=-SPECIES_LABEL_PAD_PX / 2)
        fig.update_layout(
            width=width, height=int(margin["t"] + margin["b"] + CARRIER_TREE_ROW_PX * len(leaves)),
            template=TEMPLATE, showlegend=False, margin=margin,
        )
        fig.update_xaxes(showgrid=False)
        fig.update_xaxes(tickmode="array", tickvals=features, tickangle=90, row=1, col=bins_col)
        fig.update_yaxes(showgrid=False, showticklabels=False, ticks="", range=[tree.span - 0.5, -0.5])
        return fig

    @staticmethod
    def _associations_figure(
        associations: Dict[str, pd.DataFrame], features: list, bins_col: int, column_widths, width: int, margin: dict,
    ) -> go.Figure:
        """Each bin's log2 fold change per study, as described under ``bin_abundance_heatmap``."""
        keys = [tuple(name.split(" / ", 1)) for name in features]
        fig = make_subplots(
            rows=1, cols=bins_col, column_widths=column_widths, horizontal_spacing=0.02,
            specs=[[None, {}]] if bins_col == 2 else [[{}]],
        )
        for i, (study, table) in enumerate(associations.items()):
            rows = table.reindex(keys)
            raw = rows["log2_fold_change"].to_numpy(dtype=float)
            tested = rows["qvalue"].notna().to_numpy()
            value = np.where(tested, np.clip(raw, -MAX_ASSOCIATION_LOG2, MAX_ASSOCIATION_LOG2), np.nan)
            stars = [significance_stars(q, call) if t else "n.t." for q, call, t in zip(rows["qvalue"], rows["call"], tested)]
            color = ASSOCIATION_COLORS[i % len(ASSOCIATION_COLORS)]
            fig.add_trace(go.Bar(
                x=features, y=value, name=study, offsetgroup=str(i), marker_color=color,
                text=stars, textposition="outside", cliponaxis=False,
                hovertemplate=f"{study}<br>%{{x}}: %{{customdata:.2f}}<extra></extra>", customdata=raw,
            ), row=1, col=bins_col)
            clipped = np.isfinite(value) & (value != raw)
            fig.add_trace(go.Scatter(
                x=[f for f, c in zip(features, clipped) if c], y=value[clipped], mode="markers",
                marker=dict(symbol=["triangle-down" if v < 0 else "triangle-up" for v in value[clipped]], color=color, size=7),
                offsetgroup=str(i), showlegend=False, hoverinfo="skip",
            ), row=1, col=bins_col)
        fig.update_layout(
            width=width, height=int(margin["t"] + margin["b"] + ASSOCIATION_PANEL_PX), template=TEMPLATE,
            barmode="group", bargap=0.35, margin=margin, scattermode="group",
            legend=dict(TOP_LEGEND, yref="container", y=1.0, yanchor="top"),
        )
        fig.update_xaxes(showticklabels=False, ticks="", showgrid=False, row=1, col=bins_col)
        reach = MAX_ASSOCIATION_LOG2 + ASSOCIATION_PAD
        fig.update_yaxes(
            title_text="log<sub>2</sub>(cases / controls)", range=[-reach, reach], zeroline=True,
            zerolinecolor="#777777", zerolinewidth=1, row=1, col=bins_col,
        )
        return fig

    @staticmethod
    def _carriers_figure(
        carriers: pd.DataFrame, features: list, bins_col: int, column_widths, width: int, margin: dict,
    ) -> go.Figure:
        """
        The share of each bin's genes in each genome, columns in the order
        ``features`` (named "pangenome / bin") gives them, as described under
        ``bin_abundance_heatmap``. ``bins_col`` and ``column_widths`` lay it
        out as the abundance figure is, so that the bins line up.
        """
        shares = carriers.set_axis([f"{pangenome} / {feature}" for pangenome, feature in carriers.columns], axis=1)[features]
        species = organism_order(shares.index.get_level_values("species"))
        # Species in the order organisms take, and within one, the genomes
        # carrying the same bins together
        shares = pd.concat([
            block.iloc[linkage_order(block.fillna(0).values)]
            for block in (shares.xs(name, level="species", drop_level=False) for name in species)
        ])
        genomes = shares.index.get_level_values("genome")
        # Rows by position, one per genome
        row_species = pd.Series(shares.index.get_level_values("species"), index=np.arange(len(shares)))

        fig = make_subplots(
            rows=1, cols=bins_col, shared_yaxes=True, column_widths=column_widths, horizontal_spacing=0.02,
        )
        fig.add_trace(
            go.Heatmap(
                z=shares.values,
                x=features,
                y=row_species.index,
                text=np.repeat(genomes.values[:, None], len(features), axis=1),
                colorscale=[[0.0, CARRIER_ABSENT_COLOR], [1.0, CARRIER_PRESENT_COLOR]],
                zmin=0,
                zmax=1,
                colorbar=dict(
                    title=dict(text="Share of bin's genes", side="right"), yanchor="top", y=1.0, x=1.02,
                    thickness=14, len=1.0, tickformat=".0%",
                ),
                hovertemplate="%{text}<br>%{x}: %{z:.0%} of its genes<extra></extra>",
            ),
            row=1, col=bins_col,
        )
        if bins_col == 2:
            add_category_sidebar(
                fig, row_species, species, dict(zip(species, SPECIES_PALETTE)),
                row=1, col=1, x=0, legend_group="Species",
            )
            # Named in a legend above rather than beside their blocks, which
            # would take a margin every figure in line with this one shares;
            # the column's heading names it, so the legend needs no title
            fig.update_traces(legendgrouptitle_text=None, selector=dict(legendgroup="Species"))
            fig.update_xaxes(
                tickmode="array", tickvals=[0], ticktext=["Species"], tickangle=0, side="top", ticks="",
                range=[-0.5, 0.5], showticklabels=True, row=1, col=1,
            )
        margin = dict(margin, t=SPECIES_LEGEND_TOP_PX)
        fig.update_layout(
            width=width,
            height=int(margin["t"] + margin["b"] + CARRIER_ROW_PX * len(row_species)),
            template=TEMPLATE,
            showlegend=bins_col == 2,
            # From the left edge, which gives the entries the whole width to
            # wrap in
            legend=dict(LEFT_TOP_LEGEND, traceorder="normal", yref="container", y=1.0, yanchor="top"),
            margin=margin,
        )
        fig.update_xaxes(showgrid=False)
        # Every bin named, which plotly would thin out in a narrow cell
        fig.update_xaxes(tickmode="array", tickvals=features, tickangle=90, row=1, col=bins_col)
        # The first species at the top
        fig.update_yaxes(showgrid=False, showticklabels=False, ticks="", range=[len(row_species) - 0.5, -0.5])
        return fig

    def compare_association(
        self,
        comparator: 'ContrastMetagenomesSet',
        fdr: bool = True,
        sig_thresh: float = FDR_THRESH,
    ) -> pd.DataFrame:
        """
        The association results of the two sets side by side, one row per bin
        tested in both, with each set's call in ``call_self`` and
        ``call_comparator``.
        """
        return (
            self.association
            .assign(call=lambda d: call_direction(d, fdr=fdr, sig_thresh=sig_thresh))
            .merge(
                comparator.association.assign(call=lambda d: call_direction(d, fdr=fdr, sig_thresh=sig_thresh)),
                on=["pangenome", "feature"],
                suffixes=("_self", "_comparator")
            )
            .assign(
                mean_abund=lambda x: x[["mean_abund_self", "mean_abund_comparator"]].mean(axis=1),
            )
        )

    def _call_contingency(
        self,
        comparator: 'ContrastMetagenomesSet',
        fdr: bool,
        sig_thresh: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        The nine-category table of the two sets' calls (rows the comparator's,
        columns this set's), the counts expected if the calls were
        independent, and one row giving the direction agreement and the
        chi-squared test described in ``compare_sig_categories``: empty test
        columns where too few calls were made to test.
        """
        df = self.compare_association(comparator, fdr=fdr, sig_thresh=sig_thresh)
        observed = df.pivot_table(
            columns="call_self",
            index="call_comparator",
            values="feature",
            aggfunc="count",
            fill_value=0,
        ).reindex(index=DIRECTIONS, columns=DIRECTIONS, fill_value=0)
        expected = expected_counts(observed)

        directions = observed.loc[["<", ">"], ["<", ">"]]
        agree = int(directions.loc["<", "<"] + directions.loc[">", ">"])
        both = int(directions.values.sum())
        # A call no bin received leaves an empty row or column, which has no
        # expected count to test against
        tested = observed.loc[observed.sum(axis=1) > 0, observed.sum(axis=0) > 0]
        test = dict(agree_in_direction=agree, called_by_both=both)
        if min(tested.shape) >= 2:
            chi2, pvalue, dof, expected_tested = stats.chi2_contingency(tested.values)
            if expected_tested.min() < MIN_EXPECTED:
                tables = stats.random_table(tested.sum(axis=1), tested.sum(axis=0), seed=0).rvs(MONTE_CARLO_TABLES)
                exceeding = int(np.sum(np.array([_chi2_statistic(table) for table in tables]) >= chi2))
                pvalue = (1 + exceeding) / (1 + MONTE_CARLO_TABLES)
                # With no random table as extreme, the estimate is only a bound
                method = "Monte Carlo, upper bound" if exceeding == 0 else "Monte Carlo"
            else:
                method = "chi-squared distribution"
            test.update(chi_squared=chi2, df=dof, pvalue=pvalue, pvalue_from=method)
        return observed, expected, pd.DataFrame([test])

    def compare_sig_categories(
        self,
        comparator: 'ContrastMetagenomesSet',
        fdr: bool = True,
        sig_thresh: float = FDR_THRESH,
        self_label: str = "self",
        comparator_label: str = "comparator",
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Whether two analyses agree on the direction of the bins they both call.

        Every bin falls into one of nine categories: each analysis called it
        lower in cases, higher in cases, or neither -- including the bins too
        scarce to test. The bars give the observed count of each category
        beside the count expected if the two analyses were independent, and
        ``<file_prefix>.csv`` holds the chi-squared test of that independence
        over all nine cells, for the text: the figure does not print it. It answers whether the two analyses call the same bins in
        the same direction more than chance would, which a test confined to
        the bins both call cannot do when one analysis calls nearly every
        such bin in one direction. Where any expected count is below
        ``MIN_EXPECTED`` the p-value is taken from tables drawn at random with
        the same margins rather than from the chi-squared distribution.

        The test counts bins as independent, which they are not: bins of one
        pangenome rise and fall together. The p-value is optimistic.

        The categories are ordered by what they mean rather than by their
        position in the contingency table -- agreement first, then
        disagreement, then bins only one analysis called -- so that the
        question the figure answers can be read left to right.
        """
        observed, expected, test = self._call_contingency(comparator, fdr, sig_thresh)
        if file_prefix is not None:
            test.to_csv(file_prefix + ".csv", index=False)

        ticks, groups, obs, exp = [], [], [], []
        for self_sig, comparator_sig, group in _SIG_CATEGORY_ORDER:
            ticks.append(f"{_SIG_ARROW[self_sig]}<br>{_SIG_ARROW[comparator_sig]}")
            groups.append(group)
            obs.append(observed.loc[comparator_sig, self_sig])
            exp.append(expected.loc[comparator_sig, self_sig])

        return plot_observed_expected(
            ticks=ticks,
            groups=groups,
            observed=obs,
            expected=exp,
            y_title="Pangenome bins",
            tick_rows=[self_label, comparator_label],
            width=width,
            height=height,
            file_prefix=file_prefix,
        )

    def compare_sig_heatmap(
        self,
        comparator: 'ContrastMetagenomesSet',
        fdr: bool = True,
        sig_thresh: float = FDR_THRESH,
        self_label: str = "self",
        comparator_label: str = "comparator",
        width: int = 560,
        height: int = 380,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        The nine categories of ``compare_sig_categories`` as a 3x3 grid, one
        set's call across and the other's up: each cell colored by how many
        times more (warm) or fewer (cool) bins it holds than independence
        predicts, on a log scale centered on 1x, and labeled with its observed
        and expected counts. Bins agreeing in direction lie on the diagonal
        from lower left to upper right.
        """
        observed, expected, _ = self._call_contingency(comparator, fdr, sig_thresh)
        # Plotly draws the first row at the bottom
        order = ["<", "=", ">"]
        names = {"<": "Lower in cases", "=": "Not called", ">": "Higher in cases"}
        return plot_observed_expected_heatmap(
            observed.loc[order, order].rename(index=names, columns=names),
            expected.loc[order, order].rename(index=names, columns=names),
            x_title=self_label, y_title=comparator_label,
            width=width, height=height, file_prefix=file_prefix,
        )

    def compare_sig_scatter(
        self,
        comparator: 'ContrastMetagenomesSet',
        self_label: str = "self",
        comparator_label: str = "comparator",
        width: int = 650,
        height: int = 450,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Signed significance of every bin in one set against the other:
        -log10 p-value, signed by the direction of association. p-values
        rather than q-values, so that the bins below the abundance filter in
        either set, which have no q-value, can be shown, in grey. No
        threshold is drawn, since calls are made on q-values among the bins
        kept.
        """
        value_col = "signed_log10_pvalue"
        df = self.compare_association(comparator).assign(
            hover_name=lambda d: d["pangenome"] + "<br>" + d["feature"]
        )
        low = df["low_abundance_self"] | df["low_abundance_comparator"]
        fig = self._organism_scatter(
            df.loc[~low],
            x=f"{value_col}_self",
            y=f"{value_col}_comparator",
            marker=dict(size=6, opacity=DENSE_MARKER_OPACITY),
            labels={
                **ASSOCIATION_LABELS,
                f"{value_col}_self": f"signed -log10(p-value)<br>{self_label}",
                f"{value_col}_comparator": f"signed -log10(p-value)<br>{comparator_label}",
                "pvalue_self": f"p-value ({self_label})",
                "pvalue_comparator": f"p-value ({comparator_label})",
            },
            hover_data=["pvalue_self", "pvalue_comparator"],
            width=width,
            height=height,
        )
        add_low_abundance(fig, df.loc[low], f"{value_col}_self", f"{value_col}_comparator", "hover_name")
        make_lines(0, fig, **ZERO_LINE)
        save_image(fig, file_prefix)
        return fig

    def compare_association_scatter(
        self,
        comparator: 'ContrastMetagenomesSet',
        self_label: str = "self",
        comparator_label: str = "comparator",
        fdr: bool = True,
        sig_thresh: float = FDR_THRESH,
        max_abs_log2_fold_change: float = 4.0,
        width: int = 650,
        height: int = 450,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        log2 fold change in one set against the other, for the bins called
        in both, each beyond the axis drawn at its limit as a triangle.
        """
        df = self.compare_association(comparator, fdr=fdr, sig_thresh=sig_thresh)
        df = df.loc[(df["call_self"] != "=") & (df["call_comparator"] != "=")]
        df = df.assign(
            log2_fold_change_self=df["log2_fold_change_self"].clip(-max_abs_log2_fold_change, max_abs_log2_fold_change),
            log2_fold_change_comparator=df["log2_fold_change_comparator"].clip(-max_abs_log2_fold_change, max_abs_log2_fold_change),
        )
        fig = self._organism_scatter(
            df,
            x="log2_fold_change_self",
            y="log2_fold_change_comparator",
            marker=dict(size=8, opacity=0.85),
            labels={
                **ASSOCIATION_LABELS,
                "log2_fold_change_self": f"{LOG2_FOLD_CHANGE_LABEL}<br>{self_label}",
                "log2_fold_change_comparator": f"{LOG2_FOLD_CHANGE_LABEL}<br>{comparator_label}",
                "pvalue_self": f"p-value ({self_label})",
                "pvalue_comparator": f"p-value ({comparator_label})",
                "qvalue_self": f"q-value ({self_label})",
                "qvalue_comparator": f"q-value ({comparator_label})",
            },
            hover_data=["Estimate_self", "Estimate_comparator", "pvalue_self", "pvalue_comparator", "qvalue_self", "qvalue_comparator"],
            width=width,
            height=height,
        )
        mark_beyond_axis(fig, max_abs_log2_fold_change, "x")
        mark_beyond_axis(fig, max_abs_log2_fold_change, "y")
        make_lines(0, fig, **ZERO_LINE)
        save_image(fig, file_prefix)
        return fig

    def compare_volcano_with_estimate(
        self,
        comparator: 'ContrastMetagenomesSet',
        self_label: str = "self",
        comparator_label: str = "comparator",
        fdr: bool = True,
        sig_thresh: float = FDR_THRESH,
        max_abs_log2_fold_change: float = 4.0,
        show_low_abundance: bool = False,
        width: int = 720,
        height: int = 720,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        The volcano plot of each contrast set as a margin of the fold-change
        scatter of the bins called in both. ``show_low_abundance`` chooses
        the version of the two volcanoes (see ``volcano_figure``).

        The comparator's volcano is drawn on its side at the upper left, so
        that its fold-change axis runs alongside the scatter's vertical axis;
        this set's volcano sits below the scatter, sharing its horizontal
        axis. The legend takes the otherwise empty lower-left quadrant.
        """
        sig_label = "p-value" if show_low_abundance else "q-value"
        fig = make_subplots(
            rows=2,
            cols=2,
            horizontal_spacing=0.10,
            vertical_spacing=0.10,
            # The volcanoes are named by their fold-change axes; a title over
            # this set's would sit on the scatter's tick labels in a narrow cell
            subplot_titles=(None, "Called in both", None, None),
        )
        volcano = dict(fdr_thresh=sig_thresh, max_abs_log2_fold_change=max_abs_log2_fold_change, show_low_abundance=show_low_abundance)
        # The legend is drawn from this set's volcano, which shows every
        # organism; the other panels repeat the same names
        for trace in self.volcano_plot(**volcano).data:
            fig.add_trace(trace.update(showlegend=trace.meta != _BEYOND_META, legendgroup=trace.name), row=2, col=2)
        for trace in comparator.volcano_plot(**volcano).data:
            fig.add_trace(trace.update(x=trace.y, y=trace.x, showlegend=False, legendgroup=trace.name), row=1, col=1)
        # The comparator's volcano lies on its side, so its triangles turn with it
        for trace in fig.select_traces(row=1, col=1):
            if trace.marker.symbol is not None and not isinstance(trace.marker.symbol, str):
                trace.marker.symbol = [
                    {"triangle-left": "triangle-down", "triangle-right": "triangle-up"}.get(s, s) for s in trace.marker.symbol
                ]
        for trace in self.compare_association_scatter(
            comparator=comparator, fdr=fdr, sig_thresh=sig_thresh, max_abs_log2_fold_change=max_abs_log2_fold_change,
        ).data:
            fig.add_trace(trace.update(showlegend=False, legendgroup=trace.name), row=1, col=2)

        # Linked rather than shared, so every panel keeps its own tick labels
        fig.update_yaxes(matches="y", row=1, col=2)
        fig.update_xaxes(matches="x4", row=1, col=2)

        make_lines(0, fig, vline=False, row=1, col=1, **ZERO_LINE)
        make_lines(0, fig, row=1, col=2, **ZERO_LINE)
        make_lines(0, fig, hline=False, row=2, col=2, **ZERO_LINE)
        if not show_low_abundance:
            make_lines(MIN_ABS_LOG2_FOLD_CHANGE, fig, vline=False, row=1, col=1, **THRESHOLD_LINE)
            make_lines(-np.log10(sig_thresh), fig, hline=False, neg=False, row=1, col=1, **THRESHOLD_LINE)
            make_lines(MIN_ABS_LOG2_FOLD_CHANGE, fig, hline=False, row=2, col=2, **THRESHOLD_LINE)
            make_lines(-np.log10(sig_thresh), fig, vline=False, neg=False, row=2, col=2, **THRESHOLD_LINE)

        fig.update_layout(
            width=width,
            height=height,
            template=TEMPLATE,
            # Rows as compact as the single volcano's, which make_subplots does
            # not carry over, so that every organism fits the empty quadrant;
            # set into the left margin, which the axis title above leaves
            # empty there, so that in a narrow cell the longest name stays
            # clear of this set's y-axis title
            legend=dict(
                title_text="Organism", x=JOINT_LEGEND_X, y=0.42, xanchor="left", yanchor="top",
                tracegroupgap=0, itemsizing="constant",
            ),
            margin=dict(t=50),
        )
        # The scatter shares the comparator volcano's vertical axis, so only
        # the volcano names it
        fig.update_xaxes(title_text=f"-log10({sig_label})", row=1, col=1)
        fig.update_yaxes(title_text=f"log<sub>2</sub>(cases / controls)<br>{comparator_label}", row=1, col=1)
        fig.update_yaxes(title_text=None, row=1, col=2)
        fig.update_xaxes(title_text=f"log<sub>2</sub>(cases / controls)<br>{self_label}", row=2, col=2)
        fig.update_yaxes(title_text=f"-log10({sig_label})", row=2, col=2)
        save_image(fig, file_prefix)
        return fig


#: The abundance heatmap's sample panel and the gap above the correlation
#: panel, in px, and the width of one character of a bin label at 13 px
ABUNDANCE_PANEL_PX = 300
HEATMAP_GAP_PX = 30
#: Left edge of the joint volcano's legend, as a share of the plot's width
JOINT_LEGEND_X = -0.12
#: Height of one genome's row in the carriers figure beneath the correlation
CARRIER_ROW_PX = 8
#: Room beside the longest species name in the carriers figure's left margin
SPECIES_LABEL_PAD_PX = 15
#: Figures drawn separately: the right margin, with no color bar beside the
#: plot; and each color bar beneath its plot -- its length, its thickness, the room it and its labels take, and its gap below a plot
#: whose axis is not labeled, in px
SEPARATE_RIGHT_PX = 20
#: The carriers' top margin, which holds the species legend (two rows in a
#: narrow figure) above the column's heading
SPECIES_LEGEND_TOP_PX = 80
COLORBAR_LEN_PX = 150
COLORBAR_THICKNESS_PX = 10
COLORBAR_BAND_PX = 75
COLORBAR_PAD_PX = 6
#: The carriers ordered by a tree: the tree's share of the left margin, its
#: padding at each side, and a row's height, in px
TREE_MARGIN_PX = 140
TREE_PAD_PX = 6
CARRIER_TREE_ROW_PX = 14
#: The association bars: the plot's height, the room above it for the
#: legend, in px; where the bars are cut off, and the room beyond, in log2
#: units; and each study's color (gray, since a bar's direction, not its
#: color, says higher or lower in cases)
ASSOCIATION_PANEL_PX = 90
ASSOCIATION_TOP_PX = 40
MAX_ASSOCIATION_LOG2 = 3.0
ASSOCIATION_PAD = 1.2
ASSOCIATION_COLORS = ["#4d4d4d", "#a6a6a6"]

#: Room beneath the axis for the ticks above a boxed bin's name, and beyond it
BOX_PAD_PX = 12
#: A genome without any of the bin's genes, and one with all of them
CARRIER_ABSENT_COLOR = "#eeeeee"
CARRIER_PRESENT_COLOR = "#08306b"
#: Room an axis title takes beneath its tick labels
AXIS_TITLE_PX = 25
LABEL_CHAR_PX = 6


#: Below this expected count in any cell, the chi-squared distribution is a
#: poor guide and the p-value comes from random tables with the same margins
MIN_EXPECTED = 5
MONTE_CARLO_TABLES = 10_000


def _chi2_statistic(table: np.ndarray) -> float:
    """Pearson's chi-squared statistic of a contingency table with no empty margin."""
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    return float(((table - expected) ** 2 / expected).sum())


#: How each way an analysis can call a bin is drawn
_SIG_ARROW = {"<": "&#8595;", ">": "&#8593;", "=": "ns"}

#: The nine categories, ordered by meaning: (self, comparator, group)
_SIG_CATEGORY_ORDER = [
    ("<", "<", "Same direction"),
    (">", ">", "Same direction"),
    ("<", ">", "Opposite"),
    (">", "<", "Opposite"),
    ("<", "=", "One study only"),
    (">", "=", "One study only"),
    ("=", "<", "One study only"),
    ("=", ">", "One study only"),
    ("=", "=", "Neither"),
]

