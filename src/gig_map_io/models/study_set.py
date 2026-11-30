"""
StudySet: analyses that span more than one study.

Where a :class:`~gig_map_io.models.study.Study` covers one contrast, a
``StudySet`` stacks the samples of several studies into a single table so that
community-level structure can be compared across them.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import plotly.express as px
from plotly import graph_objects as go
from plotly.subplots import make_subplots

from ..helpers.clustering import leiden
from ..helpers.contingency import chi2_contingency_test
from ..helpers.enrichment import enrich_organisms, plot_enrichment
from ..helpers.ordination import tsne
from ..helpers.permanova import permanova
from ..helpers.positivity import plot_feature_positivity, plot_positivity_heatmap
from ..helpers.save_image import save_image
from ..helpers.significance import ALL_COHORTS
from ..helpers.style import (
    DENSE_MARKER_OPACITY, FDR_THRESH, LARGE_QUALITATIVE, PRIMARY, TEMPLATE,
    LEFT_TOP_LEGEND, SHORT_LEGEND, THRESHOLD_LINE, TOP_LEGEND, ZERO_LINE, group_colors, legend_above, organism_colors, organism_order,
)
from ..helpers.supervised import fit_classifier
from .study import Study

#: Sample groups every study in a set is expected to define.
REQUIRED_SAMPLE_GROUPS = ("study", "cohort", "disease", "participant")

#: Bars grouped by organism: the width of one study's bar, the narrowest group
#: that keeps the tilted organism labels apart, and the data region's height
STUDY_BAR_PX = 14
MIN_ORGANISM_GROUP_PX = 56
ORGANISM_BARS_PLOT_PX = 270

#: Side of a t-SNE ordination's square data region at its smallest, and the
#: room its legend takes beside it
MIN_TSNE_SIDE_PX = 400
TSNE_LEGEND_PX = 130

#: One community type's group of bars, and one cohort's row, in the
#: composition figure
CLUSTER_GROUP_PX = 26
COMPOSITION_ROW_PX = 90

#: One bin's row in the abundance box plots, the gap between rows, and the
#: shortest row that still fits the axis title beside it
BOXPLOT_ROW_PX = 100
#: The most decades a box plot's axis labels every one of
LABELED_DECADES = 5
BOXPLOT_ROW_GAP_PX = 40
MIN_BOXPLOT_PLOT_PX = 170

# The pairwise bin scatter matrix: each panel's side and the gap between
# panels, in px, and the RPKM at which a bin without reads is drawn
PAIR_PANEL_PX = 160
PAIR_GAP_PX = 12
PAIR_FLOOR_RPKM = 0.03

# The forest plot of strain carriage: pixels per row of a panel, a panel's
# width and the gap between panels, room beneath the axis for its title, and
# the color of its points
STRAIN_ODDS_ROW_PX = 26
STRAIN_ODDS_PANEL_PX = 190
STRAIN_ODDS_GAP_PX = 64
STRAIN_ODDS_AXIS_TITLE_PX = 30
STRAIN_ODDS_COLOR = "#333333"
#: Beneath the box plots: the width of a character of an upright cohort name
#: and the room beyond the longest, and the room for a study's name below the
#: box around its cohorts, in px
COHORT_CHAR_PX = 6
COHORT_NAME_PAD_PX = 12
STUDY_LABEL_PX = 24


class StudySet:
    """
    Several studies analyzed together over a shared sample-by-bin table.

    Parameters
    ----------
    studies:
        The studies to combine. Sample indices must be disjoint.
    """

    def __init__(self, studies: Iterable[Study]) -> None:
        self.studies = list(studies)
        if not self.studies:
            raise ValueError("StudySet requires at least one study")

    @classmethod
    def from_json(cls, *paths: str | Path, datasets: str | Path = "datasets") -> "StudySet":
        """Read several study definitions from JSON files."""
        return cls([Study.from_json(path, datasets=datasets) for path in paths])

    def __repr__(self) -> str:
        return f"StudySet(studies={[study.name for study in self.studies]})"

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, name: str) -> Study:
        for study in self.studies:
            if study.name == name:
                return study
        raise KeyError(f"No study named {name!r} in this set")


    @cached_property
    def rpkm(self) -> pd.DataFrame:
        """Bin RPKM for every sample, columns keyed by (organism, bin)."""
        return pd.concat([study.contrasts.rpkm for study in self.studies]).fillna(0)

    @cached_property
    def bin_size(self) -> pd.Series:
        """Number of genes in each bin of the combined table."""
        pangenomes = {}
        for study in self.studies:
            if study.pangenome_dirs:
                pangenomes.update(study.pangenomes.pangenomes)
        if not pangenomes:
            raise ValueError("No study in this set defines pangenomes")
        return pd.Series(
            [pangenomes[organism].bin_size[bin_id] for organism, bin_id in self.rpkm.columns],
            index=self.rpkm.columns,
        )

    @cached_property
    def weighted_rpkm(self) -> pd.DataFrame:
        """Bin RPKM scaled by the number of genes in each bin."""
        return self.rpkm * self.bin_size

    @cached_property
    def sample_metadata(self) -> pd.DataFrame:
        """
        Sample annotations for every study, one column per shared sample
        group.
        """
        return pd.concat(
            [study.sample_metadata(REQUIRED_SAMPLE_GROUPS) for study in self.studies]
        )

    def _order(self, group: str) -> List[str]:
        order: List[str] = []
        for study in self.studies:
            for name in study.group_order(group):
                if name not in order:
                    order.append(name)
        return order

    @cached_property
    def study_order(self) -> List[str]:
        """Study names in the order declared by the studies."""
        return self._order("study")

    @cached_property
    def cohort_order(self) -> List[str]:
        """Cohort names in the order declared by the studies."""
        return self._order("cohort")

    @cached_property
    def disease_order(self) -> List[str]:
        """Disease states in the order declared by the studies, the case-like one first."""
        return self._order("disease")

    def features(self, features: pd.MultiIndex | pd.DataFrame | None = None) -> pd.DataFrame:
        """The combined RPKM table, optionally restricted to a subset of bins."""
        if features is None:
            return self.rpkm
        index = features.index if isinstance(features, pd.DataFrame) else features
        return self.rpkm.reindex(columns=index)


    def significant_bins(self, fdr_thresh: float = FDR_THRESH) -> pd.DataFrame:
        """
        Bins called higher or lower in cases in *every* study in the set.

        Association columns are suffixed with each study's name.
        """
        merged: pd.DataFrame | None = None
        for study in self.studies:
            df = study.significant_bins(fdr_thresh).add_suffix(f"_{study.name}")
            merged = df if merged is None else merged.join(df, how="inner")
        return merged


    def tsne_plot(
        self,
        color: str,
        features: pd.MultiIndex | pd.DataFrame | None = None,
        width: int = 600,
        height: int = 450,
        show_legend: bool = True,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        t-SNE ordination of the combined samples, colored by a sample group.

        The levels of a group are colored in the order the studies declare
        them, so that a group shared between figures is colored alike; a
        group with more levels than the palette (participants) is not given
        a legend.
        """
        coords = tsne(self.features(features)).merge(
            self.sample_metadata, left_index=True, right_index=True
        )
        order = self._order(color)
        fig = px.scatter(
            data_frame=coords,
            x="t-SNE 1",
            y="t-SNE 2",
            color=color,
            color_discrete_map=group_colors(order) if order else None,
            color_discrete_sequence=None if order else LARGE_QUALITATIVE,
            category_orders={color: order} if order else None,
            template=TEMPLATE,
            width=width,
            height=height,
            labels={"study": "Study", "disease": "Disease", "participant": "Participant"},
        )
        fig.update_traces(marker=dict(size=6, opacity=DENSE_MARKER_OPACITY, line_width=0))
        fig.update_xaxes(showticklabels=False, ticks="")
        fig.update_yaxes(showticklabels=False, ticks="")
        fig.update_layout(showlegend=show_legend)
        # A short legend (disease, study) sits above the plot as it does in
        # every other figure; a long one keeps the right margin. Printed a
        # third of a page wide, five studies take more than one row, so the
        # legend may use the margin's width too and its title sits above the
        # entries rather than beside them, letting the rows line up
        if order and len(order) <= SHORT_LEGEND:
            fig.update_layout(legend=dict(LEFT_TOP_LEGEND, title_side="top"), margin=dict(t=60))
        save_image(fig, file_prefix)
        return fig

    def permanova(
        self,
        features: pd.MultiIndex | pd.DataFrame | None = None,
        categories: Iterable[str] = ("disease", "participant"),
        file_prefix: str | None = None,
    ) -> pd.DataFrame:
        """
        Run PERMANOVA separately within each study, for each sample group.

        Testing within study rather than across all samples keeps differences
        between studies from being attributed to the variable of interest.

        Returns the long-form results (one row per study per category). When
        ``file_prefix`` is given, a wide table is also written as CSV.
        """
        rpkm = self.features(features)
        metadata = self.sample_metadata

        results = pd.concat([
            permanova(
                scalars_df=rpkm.reindex(index=study_metadata.index),
                metadata_df=study_metadata.reindex(columns=list(categories)),
            ).assign(study=study)
            for study, study_metadata in metadata.groupby("study")
        ])

        if file_prefix is not None:
            path = Path(file_prefix + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            self._permanova_wide(results).to_csv(path)

        return results

    def _permanova_wide(self, results: pd.DataFrame) -> pd.DataFrame:
        renamed = {
            "r_squared": "R^2",
            "p_value": "p-value",
            "f_statistic": "F statistic",
            "n_groups": "# Groups",
            "n_samples": "# Samples",
        }
        # The sample count is the same for every category within a study, so it
        # belongs on the index rather than in the body. Whether pandas drops an
        # index level that also appears in `values` has changed between
        # versions, so it is excluded here rather than left to that.
        index = ["Study", "# Samples"]
        wide = (
            results
            .assign(category=results["category"].str.title())
            .rename(columns=lambda v: renamed.get(v, v.title()))
            .pivot_table(
                columns="Category",
                index=index,
                values=[name for name in renamed.values() if name not in index],
            )
        )
        wide.columns = pd.MultiIndex.from_tuples(
            [(metric, category) for category, metric in wide.columns],
            names=["Metric", "Category"],
        )
        return (
            wide
            .sort_index(axis=1)
            .reset_index()
            .set_index("Study")
            .reindex(index=self.study_order)
            .reset_index()
            .set_index(["Study", "# Samples"])
        )

    def compare_permanova(
        self,
        results: Dict[str, pd.DataFrame],
        metric: str = "r_squared",
        width: int = 760,
        height: int = 320,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Bar chart comparing PERMANOVA results from several feature subsets.

        ``results`` maps a label (e.g. "All bins") to the long-form output of
        :meth:`permanova`. p-values are drawn on a log axis, since the
        interesting ones are the small ones, with the 0.05 line marked.
        """
        df = pd.concat([
            result.assign(Bins=label) for label, result in results.items()
        ])
        fig = px.bar(
            data_frame=df,
            x="study",
            y=metric,
            facet_col="category",
            color="Bins",
            barmode="group",
            template=TEMPLATE,
            facet_col_spacing=0.1,
            labels={
                "r_squared": "Variance explained (R&#178;)",
                "p_value": "p-value",
                "study": "Study",
                "disease": "Disease",
                "participant": "Participant",
            },
            width=width,
            height=height,
            category_orders={"study": self.study_order},
        )
        if metric == "p_value":
            fig.add_hline(y=0.05, **THRESHOLD_LINE)
            fig.update_yaxes(type="log", tickvals=[0.001, 0.01, 0.05, 0.1, 0.5, 1])
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(title_text="")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].title()))
        fig.update_layout(margin=dict(t=70, b=40))
        legend_above(fig)
        save_image(fig, file_prefix)
        return fig


    def pangenome_clusters(
        self,
        organism: str,
        resolution: float = 1.0,
        metric: str = "braycurtis",
    ) -> pd.DataFrame:
        """
        Cluster the samples on one organism's bin composition.

        Samples with no detectable signal for the organism are dropped.
        Returns the t-SNE coordinates, the Leiden cluster label, and the
        sample metadata.

        The clustering graph is built on the abundances as they are:
        Bray-Curtis is a dissimilarity between non-negative compositions, and
        standardizing each bin first would hand it negative values it is not
        defined for.
        """
        rpkm = self.weighted_rpkm[organism]
        rpkm = rpkm.loc[rpkm.max(axis=1) > 0]
        coords = tsne(rpkm).assign(
            cluster=leiden(rpkm, resolution=resolution, metric=metric, scale=False)
        )
        return pd.concat([coords, self.sample_metadata.reindex(index=rpkm.index)], axis=1)

    def cluster_disease_contingency(
        self,
        clusters: Dict[str, pd.DataFrame],
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Strength of the association between community type and disease state,
        for each organism and study, as grouped bars of Cramér's V.

        One group of bars per organism, one bar per study, so that the
        cohorts can be read against each other within an organism and the
        same cohort followed across organisms by its color. The chi-squared
        significance is printed over each bar as stars.
        """
        rows = []
        for organism, df in clusters.items():
            for study, study_df in df.groupby("study"):
                result = chi2_contingency_test(df=study_df, col_a="cluster", col_b="disease")
                rows.append({
                    "organism": organism,
                    "study": study,
                    "cramers_v": result["cramers_v"],
                    "p_value": result["p_value"],
                    "stars": _significance_stars(result["p_value"]),
                })

        results = pd.DataFrame(rows)
        fig = self._organism_study_bars(
            results, y="cramers_v", study_order=self.study_order,
            labels={"cramers_v": "Cram&#233;r's V"},
            hover_data={"p_value": ":.2e", "cramers_v": ":.2f"},
            footnote="Chi-squared test: * p < 0.05, ** p < 0.01, *** p < 0.001",
            width=width, height=height, text="stars",
        )
        fig.update_traces(textposition="outside", textangle=-90, textfont_size=11, cliponaxis=False)
        fig.update_yaxes(range=[0, results["cramers_v"].max() * 1.2])
        save_image(fig, file_prefix)
        return fig

    def _organism_study_bars(
        self,
        summary: pd.DataFrame,
        y: str,
        study_order: List[str],
        labels: dict,
        hover_data: dict,
        width: int | None,
        height: int | None,
        footnote: str | None = None,
        **bar_kwargs,
    ) -> go.Figure:
        """
        One group of bars per organism, one bar per study, in the fixed
        organism order and study colors, with a legend above and an optional
        footnote below the tilted organism labels. The width follows the
        number of bars unless given.
        """
        bottom = 130 if footnote else 80
        if width is None:
            width = 100 + summary["organism"].nunique() * max(
                MIN_ORGANISM_GROUP_PX, STUDY_BAR_PX * len(study_order) + 20
            )
        if height is None:
            height = 60 + bottom + ORGANISM_BARS_PLOT_PX
        fig = px.bar(
            data_frame=summary,
            x="organism",
            y=y,
            color="study",
            barmode="group",
            template=TEMPLATE,
            color_discrete_map=group_colors(study_order),
            category_orders={"study": study_order, "organism": organism_order(summary["organism"])},
            labels={"organism": "Organism", "study": "Study", **labels},
            hover_data=hover_data,
            width=width,
            height=height,
            **bar_kwargs,
        )
        fig.update_xaxes(title_text="", tickangle=-25)
        fig.update_layout(
            bargroupgap=0.05,
            legend=TOP_LEGEND,
            margin=dict(t=60, b=bottom),
        )
        if footnote:
            fig.add_annotation(
                text=footnote, x=0.5, xref="paper", y=0, yref="paper", yshift=-105, showarrow=False,
                font=dict(size=11, color="#555555"),
            )
        return fig

    def cluster_tsne_plot(
        self,
        clusters: pd.DataFrame,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        t-SNE ordination of one organism's samples, colored by community type.

        There can be more community types than the standard palette has
        colors, so a larger one is used here and nowhere else. The data
        region is square and grows with the legend unless a size is given.
        """
        order = _sorted_clusters(clusters["cluster"])
        # Square, and tall enough for the legend down its right side
        side = max(MIN_TSNE_SIDE_PX, 20 * len(order) + 40)
        if width is None:
            width = 100 + side + TSNE_LEGEND_PX
        if height is None:
            height = 100 + side
        fig = px.scatter(
            data_frame=clusters,
            x="t-SNE 1",
            y="t-SNE 2",
            color="cluster",
            color_discrete_sequence=LARGE_QUALITATIVE,
            template=TEMPLATE,
            labels={"study": "Study", "disease": "Disease", "cluster": "Community type"},
            category_orders={"study": self.study_order, "cluster": order},
            width=width,
            height=height,
        )
        fig.update_traces(marker=dict(size=6, opacity=DENSE_MARKER_OPACITY, line_width=0))
        fig.update_xaxes(showticklabels=False, ticks="")
        fig.update_yaxes(showticklabels=False, ticks="")
        save_image(fig, file_prefix)
        return fig

    def cluster_composition_bars(
        self,
        clusters: pd.DataFrame,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Percentage of each cohort's cases and controls falling in each
        community type, one row per cohort. The width follows the number of
        community types and the height the number of cohorts unless given.
        """
        composition = (
            clusters
            .assign(count=1)
            .pivot_table(columns=["study", "disease"], index="cluster", values="count", aggfunc="sum")
            .fillna(0)
            .apply(lambda c: c / c.sum())
            .multiply(100.0)
            .melt(ignore_index=False)
            .reset_index()
        )
        studies = [study for study in self.study_order if study in set(composition["study"])]
        order = _sorted_clusters(clusters["cluster"])
        # Numbered under one axis title rather than "Cluster 10" turned on end
        number = {name: name.split(" ")[1] for name in order}
        composition["cluster"] = composition["cluster"].map(number)
        rows_px = COMPOSITION_ROW_PX * len(studies)
        gap_px = 30
        fig = px.bar(
            data_frame=composition,
            x="cluster",
            y="value",
            color="disease",
            color_discrete_map=group_colors(self.disease_order),
            facet_col="study",
            facet_col_wrap=1,
            facet_row_spacing=gap_px / (rows_px + gap_px * (len(studies) - 1)),
            barmode="group",
            template=TEMPLATE,
            category_orders={
                "study": studies,
                "cluster": [number[name] for name in order],
                "disease": self.disease_order,
            },
            labels={"value": "% of samples", "cluster": "Community type", "disease": "Disease"},
            width=width if width is not None else 100 + max(460, CLUSTER_GROUP_PX * len(order)),
            height=height if height is not None else rows_px + gap_px * (len(studies) - 1) + 80 + 60,
        )
        fig.update_yaxes(matches=None)
        fig.update_xaxes(tickangle=0)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        # One axis title for the column of facets, not one per row
        fig.update_yaxes(title_text="")
        fig.add_annotation(
            text="% of samples", x=0, xref="paper", y=0.5, yref="paper",
            xshift=-55, textangle=-90, showarrow=False, font=dict(size=14),
        )
        fig.update_layout(margin=dict(t=80, b=60, l=75))
        legend_above(fig)
        save_image(fig, file_prefix)
        return fig


    def bin_proportion_boxplot(
        self,
        features: pd.MultiIndex | pd.DataFrame,
        floor: float = 0.001,
        width: int = 560,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Abundance of each bin relative to its organism's core genome, split by
        cohort and by case/control status, one row per bin.

        Dividing by the core genome turns RPKM into the proportion of that
        organism's genomes in the sample which carry the bin, which is
        comparable across cohorts of differing sequencing depth. The height
        follows the number of bins unless given.
        """
        index = features.index if isinstance(features, pd.DataFrame) else features

        panels = []
        for study in self.studies:
            core_genomes = study.core_genomes
            metadata = study.sample_metadata(["cohort", "disease"])
            for organism, bin_id in index:
                rpkm = study.contrast(organism).rpkm
                panels.append(pd.DataFrame({
                    "Cohort": metadata["cohort"],
                    "Group": metadata["disease"],
                    "Proportion": (rpkm[bin_id] / rpkm[core_genomes[organism]]).clip(lower=floor),
                    "Feature": f"{organism} - {bin_id}",
                }))
        return self._proportion_boxplot(
            pd.concat(panels), "Proportion of genomes", floor, 1.0, width, height, file_prefix,
        )

    def nested_shares(
        self,
        organism: str,
        species: str,
        species_core: str,
        bins: Iterable[str],
    ) -> pd.DataFrame:
        """
        Three nested shares of each sample: of all its reads, the share
        assigned to ``organism``'s pangenome; of the organism, the share that
        is ``species``, its core genome ``species_core`` over the organism's;
        and of the species, the share carrying each of ``bins``, each bin
        over ``species_core``. The first needs the sample's total reads
        (:attr:`Study.total_reads`) and is missing where they are not
        recorded, and is zero for a sample with no reads assigned to the
        organism; a ratio whose denominator has no reads is missing. The
        species' share is zero, and its bins' shares missing, in a sample
        without the species (``Study.species_present``), where the reads on
        its core genome are those of other organisms.

        Returns one row per sample and share, with its cohort, case/control
        group, the share's label in ``Feature`` and its value in
        ``Proportion``, in the order the shares nest.
        """
        def share(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
            return numerator / denominator.where(denominator > 0)

        bins = list(bins)
        rows = []
        for study in self.studies:
            metadata = study.sample_metadata(["cohort", "disease"])
            contrast = study.contrast(organism)
            rpkm = contrast.rpkm.reindex(metadata.index)
            present = study.species_present(organism, species_core).reindex(metadata.index, fill_value=False)
            species_share = share(rpkm[species_core], rpkm[study.core_genomes[organism]])
            shares = {
                # A sample with no reads assigned to the pangenome has no row
                # in its tables, though it was searched like the rest
                f"{organism}, of all reads": share(
                    contrast.n_reads_aligned.sum(axis=1).reindex(metadata.index, fill_value=0),
                    study.total_reads.reindex(metadata.index),
                ),
                f"{species} ({species_core}), of {organism}": species_share.mask(~present & species_share.notna(), 0),
                **{
                    f"{bin_id}, of {species}": share(rpkm[bin_id], rpkm[species_core].where(present))
                    for bin_id in bins
                },
            }
            for feature, values in shares.items():
                rows.append(pd.DataFrame({
                    "sample": metadata.index,
                    "Cohort": metadata["cohort"].values,
                    "Group": metadata["disease"].values,
                    "Feature": feature,
                    "Proportion": values.values,
                }))
        return pd.concat(rows, ignore_index=True)

    def plot_nested_shares(
        self,
        shares: pd.DataFrame,
        floor: float = 0.0001,
        width: int = 560,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        The output of :meth:`nested_shares` as box plots by cohort and
        case/control status, one row per share. A share of zero is drawn at
        ``floor``; a missing one is not drawn. The axis runs past 1 when a
        share does, as a bin commoner than its species' core genome can, and
        a line marks 1, the whole.
        """
        values = shares["Proportion"].dropna()
        top = max(1.0, 10.0 ** np.ceil(np.log10(values.max()))) if not values.empty else 1.0
        return self._proportion_boxplot(
            shares.dropna(subset=["Proportion"]).assign(Proportion=values.clip(lower=floor)),
            "Proportion", floor, top, width, height, file_prefix,
        )

    def _proportion_boxplot(
        self,
        proportions: pd.DataFrame,
        axis_title: str,
        floor: float,
        top: float,
        width: int,
        height: int | None,
        file_prefix: str | None,
    ) -> go.Figure:
        """
        Box plots of ``proportions`` (columns Cohort, Group, Proportion and
        Feature) by cohort and case/control status, one row per feature in
        the order they first appear, on a logarithmic axis from ``floor`` to
        ``top`` shared by every row. The cohorts are named upright beneath,
        each study's boxed together and named under the box by the first part
        of its label ("GvHD" for "GvHD - Combined"). The height follows the
        number of rows unless given.
        """
        n_rows = proportions["Feature"].nunique()
        rows_px = max(MIN_BOXPLOT_PLOT_PX, BOXPLOT_ROW_PX * n_rows + BOXPLOT_ROW_GAP_PX * (n_rows - 1))
        # Room beneath the plot for the upright cohort names, then each
        # study's name under the box around its own
        names_px = COHORT_NAME_PAD_PX + int(COHORT_CHAR_PX * max(len(cohort) for cohort in self.cohort_order))
        margin_top, margin_bottom = 60, names_px + STUDY_LABEL_PX
        fig = px.box(
            data_frame=proportions,
            x="Cohort",
            y="Proportion",
            color="Group",
            color_discrete_map=group_colors(self.disease_order),
            template=TEMPLATE,
            log_y=True,
            facet_col="Feature",
            facet_col_wrap=1,
            facet_row_spacing=BOXPLOT_ROW_GAP_PX / rows_px,
            category_orders={"Cohort": self.cohort_order, "Group": self.disease_order},
            labels={"Proportion": axis_title, "Group": "", "Cohort": ""},
            width=width,
            height=height if height is not None else margin_top + margin_bottom + rows_px,
            range_y=(floor, top),
        )
        fig.update_traces(marker=dict(size=3, opacity=0.6), line_width=1)
        # Only the decades are worth a tick on a log axis spanning several
        powers = range(round(np.log10(floor)), round(np.log10(top)) + 1)
        # Over more than LABELED_DECADES, every other decade is labeled,
        # counting from 1, so that the labels of a short row do not touch
        step = 2 if len(powers) > LABELED_DECADES else 1
        fig.update_yaxes(
            tickvals=[10.0 ** i for i in powers],
            ticktext=[f"{10.0 ** i:g}" if i % step == 0 else "" for i in powers],
        )
        if top > 1:
            fig.add_hline(y=1, row="all", col="all", **ZERO_LINE)
        # Tick marks only under the bottom row, the one labeled: elsewhere they
        # reach into the bin name over the row below
        fig.update_xaxes(tickangle=-90, ticks="")
        fig.update_xaxes(ticks="outside", selector=dict(anchor="y"))
        fig.for_each_annotation(
            lambda a: a.update(x=0.02, xanchor="left", text=a.text.split("=", 1)[1])
        )
        # One axis title for the column of facets, not one per row
        fig.update_yaxes(title_text="")
        fig.add_annotation(
            text=axis_title, x=0, xref="paper", y=0.5, yref="paper",
            xshift=-68, textangle=-90, showarrow=False, font=dict(size=14),
        )
        # Each study's cohorts boxed beneath the bottom row, in pixels, which
        # the print redraw keeps, so that the box stays on the names
        for study in self.studies:
            positions = [self.cohort_order.index(cohort) for cohort in study.group_order("cohort")]
            if not positions:
                continue
            fig.add_shape(
                type="rect", xref="x", yref="paper", x0=min(positions) - 0.45, x1=max(positions) + 0.45,
                ysizemode="pixel", yanchor=0, y0=-2, y1=-names_px, line=dict(color="#111111", width=1),
            )
            fig.add_annotation(
                text=study.label.split(" - ")[0], xref="x", x=(min(positions) + max(positions)) / 2,
                yref="paper", y=0, yanchor="top", yshift=-names_px - 2, showarrow=False, font=dict(size=13),
            )
        fig.update_layout(margin=dict(t=margin_top, b=margin_bottom, l=85))
        fig.update_xaxes(automargin=False)
        legend_above(fig)
        save_image(fig, file_prefix)
        return fig


    def species_bin_odds(self, organism: str, species_core: str, bins: List[str], **kwargs: Any) -> pd.DataFrame:
        """
        ``Study.species_bin_odds`` for every study, one table indexed by bin,
        each study's rows named in ``study`` by the first part of its label
        ("GvHD" for "GvHD - Combined").
        """
        return pd.concat([
            study.species_bin_odds(organism, species_core, bins, **kwargs).assign(study=study.label.split(" - ")[0])
            for study in self.studies
        ])

    def strain_odds(self, organism: str, species_core: str, bins: List[str], **kwargs: Any) -> pd.DataFrame:
        """
        ``Study.strain_odds`` for every study, one table indexed by bin, each
        study's rows named in ``study`` by the first part of its label.
        """
        return pd.concat([
            study.strain_odds(organism, species_core, bins, **kwargs).assign(study=study.label.split(" - ")[0])
            for study in self.studies
        ])

    def plot_strain_odds(
        self,
        odds: pd.DataFrame,
        labels: Dict[str, str],
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        A forest plot of :meth:`strain_odds`: one panel per bin in the order
        of ``labels``, which names each panel, and in each panel one row per
        cohort, each study's cohorts in its declared order followed by its
        pooled odds ratio as a diamond. Odds ratios are drawn with their 95%
        intervals on a logarithmic axis, with a line at 1. Panels share their
        rows and their axis, so that a cohort's point can be read across
        from the species to the strains marked by each bin.
        """
        rows: List[tuple] = []
        for study in self.studies:
            name = study.label.split(" - ")[0]
            if rows:
                rows.append((None, None))
            rows += [(name, cohort) for cohort in study.group_order("study")] + [(name, ALL_COHORTS)]
        positions = {row: i for i, row in enumerate(rows) if row[0] is not None}
        tick_text = [
            "" if study is None else (f"{study}, pooled" if stratum == ALL_COHORTS else stratum)
            for study, stratum in rows
        ]
        shown = odds.loc[odds.index.isin(list(labels)) & odds["odds_ratio"].notna()]
        low = 10.0 ** np.floor(np.log10(shown["ci_low"].min()))
        high = 10.0 ** np.ceil(np.log10(shown["ci_high"].max()))

        fig = make_subplots(
            rows=1, cols=len(labels), shared_yaxes=True, horizontal_spacing=STRAIN_ODDS_GAP_PX / (
                STRAIN_ODDS_PANEL_PX * len(labels) + STRAIN_ODDS_GAP_PX * (len(labels) - 1)
            ),
            subplot_titles=list(labels.values()),
        )
        for col, bin_id in enumerate(labels, start=1):
            for pooled, (name, symbol, size) in enumerate([("Cohort", "circle", 8), ("Cohorts pooled", "diamond", 11)]):
                table = shown.loc[[bin_id]] if bin_id in shown.index else shown.iloc[:0]
                table = table.loc[(table["stratum"] == ALL_COHORTS) == bool(pooled)]
                fig.add_trace(go.Scatter(
                    x=table["odds_ratio"],
                    y=[positions[(study, stratum)] for study, stratum in zip(table["study"], table["stratum"])],
                    error_x=dict(
                        type="data", symmetric=False, array=table["ci_high"] - table["odds_ratio"],
                        arrayminus=table["odds_ratio"] - table["ci_low"], color=STRAIN_ODDS_COLOR, thickness=1.5, width=0,
                    ),
                    mode="markers", marker=dict(symbol=symbol, size=size, color=STRAIN_ODDS_COLOR),
                    name=name, legendgroup=name, showlegend=col == 1,
                ), row=1, col=col)
            fig.add_vline(x=1, row=1, col=col, **ZERO_LINE)
        decades = range(round(np.log10(low)), round(np.log10(high)) + 1)
        fig.update_xaxes(
            type="log", range=[np.log10(low), np.log10(high)], showgrid=False,
            tickvals=[10.0 ** i for i in decades], ticktext=[f"{10.0 ** i:g}" for i in decades],
        )
        fig.update_yaxes(
            range=[len(rows) - 0.5, -0.5], tickvals=list(range(len(rows))), ticktext=tick_text,
            showgrid=False, zeroline=False, ticks="",
        )
        fig.add_annotation(
            text="Odds ratio, cases over controls", x=0.5, xref="paper", y=0, yref="paper",
            yshift=-STRAIN_ODDS_AXIS_TITLE_PX, yanchor="top", showarrow=False, font=dict(size=14),
        )
        margin = dict(t=70, b=STRAIN_ODDS_AXIS_TITLE_PX + 30, l=110, r=20)
        fig.update_layout(
            template=TEMPLATE,
            width=margin["l"] + margin["r"] + STRAIN_ODDS_PANEL_PX * len(labels) + STRAIN_ODDS_GAP_PX * (len(labels) - 1),
            height=margin["t"] + margin["b"] + STRAIN_ODDS_ROW_PX * len(rows),
            margin=margin,
            legend=TOP_LEGEND,
        )
        legend_above(fig)
        save_image(fig, file_prefix)
        return fig

    def plot_bin_pairs(
        self,
        organism: str,
        bins: List[str],
        labels: Dict[str, str] | None = None,
        species_core: str | None = None,
        floor: float = PAIR_FLOOR_RPKM,
        panel_px: int = PAIR_PANEL_PX,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Every pair of ``bins`` of ``organism`` plotted against each other, as
        the lower triangle of a scatter matrix: one point per sample, its RPKM
        of the column's bin across and of the row's down, colored by
        case/control status.
        The first bin heads the first column, so that putting a core genome
        first plots every other bin against it. Every panel shares one
        logarithmic scale and a line where the two are equal; a bin at that
        line is carried by every genome the other is, at the same depth. A
        bin with no reads in a sample is drawn at ``floor``, labeled 0, and a
        sample with neither bin of a panel is left out of it. With
        ``species_core``, only the samples with that species
        (``Study.species_present``) are drawn. ``labels`` names bins on the
        axes.

        The Spearman correlation of each pair in each study, over its samples
        with either bin, is written to ``<file_prefix>.csv``.
        """
        labels = {bin_id: labels.get(bin_id, bin_id) for bin_id in bins} if labels else {b: b for b in bins}
        studies = [study.label.split(" - ")[0] for study in self.studies]
        colors = group_colors(self.disease_order)
        def samples(study: Study) -> pd.Index:
            metadata = study.sample_metadata(["disease"])
            if species_core is None:
                return metadata.index
            present = study.species_present(organism, species_core)
            return metadata.index.intersection(present.index[present])

        rpkm = pd.concat([
            study.contrast(organism).rpkm.reindex(index)[bins]
            .assign(Study=name, Group=study.sample_metadata(["disease"]).loc[index, "disease"])
            .dropna(subset=bins, how="all")
            for study, name in zip(self.studies, studies)
            for index in [samples(study)]
        ])
        top = 10.0 ** np.ceil(np.log10(rpkm[bins].max().max()))
        n = len(bins) - 1
        fig = make_subplots(
            rows=n, cols=n, shared_xaxes=True, shared_yaxes=True,
            horizontal_spacing=PAIR_GAP_PX / (n * panel_px), vertical_spacing=PAIR_GAP_PX / (n * panel_px),
        )
        statistics = []
        for row, y_bin in enumerate(bins[1:], start=1):
            for col, x_bin in enumerate(bins[:row], start=1):
                shown = rpkm.loc[(rpkm[[x_bin, y_bin]] > 0).any(axis=1)]
                for name in studies:
                    pair = shown.loc[shown["Study"] == name]
                    statistics.append(dict(
                        x=x_bin, y=y_bin, study=name, n_samples=len(pair),
                        spearman_rho=pair[x_bin].corr(pair[y_bin], method="spearman"),
                    ))
                # The larger group first, so that the smaller is drawn over it
                for group in sorted(colors, key=lambda group: -(shown["Group"] == group).sum()):
                    pair = shown.loc[shown["Group"] == group]
                    fig.add_trace(go.Scatter(
                        x=pair[x_bin].clip(lower=floor), y=pair[y_bin].clip(lower=floor),
                        mode="markers", name=group, legendgroup=group, showlegend=row == 1,
                        legendrank=self.disease_order.index(group),
                        marker=dict(color=colors[group], size=3, opacity=DENSE_MARKER_OPACITY),
                        hovertext=pair.index, hoverinfo="text+x+y",
                    ), row=row, col=col)
                fig.add_trace(go.Scatter(
                    x=[floor, top], y=[floor, top], mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=ZERO_LINE["line_color"], width=1, dash="dot"),
                ), row=row, col=col)
        # Decades from 1, beside 0: one below it crowds the 0 at print size,
        # and the top decade, beside the next panel's 0, reads as one number
        decades = [10.0 ** i for i in range(0, round(np.log10(top)))]
        axis = dict(
            type="log", range=[np.log10(floor) - 0.15, np.log10(top)], tickangle=0,
            tickvals=[floor, *decades], ticktext=["0", *[f"{d:g}" for d in decades]],
        )
        fig.update_xaxes(**axis)
        fig.update_yaxes(**axis)
        for i in range(n):
            fig.update_xaxes(title_text=labels[bins[i]], row=n, col=i + 1)
            fig.update_yaxes(title_text=labels[bins[i + 1]], row=i + 1, col=1)
        # The upper triangle has no panels; its empty axes are hidden
        for row in range(1, n + 1):
            for col in range(row + 1, n + 1):
                fig.update_xaxes(visible=False, row=row, col=col)
                fig.update_yaxes(visible=False, row=row, col=col)
        margin = dict(t=50, b=60, l=75, r=10)
        fig.update_layout(
            template=TEMPLATE,
            width=margin["l"] + margin["r"] + n * panel_px + (n - 1) * PAIR_GAP_PX,
            height=margin["t"] + margin["b"] + n * panel_px + (n - 1) * PAIR_GAP_PX,
            margin=margin,
            legend=dict(TOP_LEGEND, itemsizing="constant"),
        )
        save_image(fig, file_prefix)
        if file_prefix is not None:
            pd.DataFrame(statistics).to_csv(file_prefix + ".csv", index=False)
        return fig

    def plot_feature_positivity(
        self,
        features: pd.MultiIndex | pd.DataFrame | None = None,
        samples: pd.Index | None = None,
        group: str = "disease",
        **kwargs: Any,
    ) -> go.Figure:
        """Samples ranked by how many of the given bins they carry."""
        rpkm, metadata = self._subset(features, samples)
        kwargs.setdefault("group_order", self._order(group))
        return plot_feature_positivity(rpkm, metadata[group], **kwargs)

    def plot_positivity_heatmap(
        self,
        features: pd.MultiIndex | pd.DataFrame | None = None,
        samples: pd.Index | None = None,
        groups: Iterable[str] = ("disease",),
        **kwargs: Any,
    ) -> go.Figure:
        """Per-sample detection of each bin, annotated by sample group."""
        rpkm, metadata = self._subset(features, samples)
        kwargs.setdefault("group_orders", {group: self._order(group) for group in groups})
        return plot_positivity_heatmap(rpkm, metadata.reindex(columns=list(groups)), **kwargs)

    def _subset(
        self,
        features: pd.MultiIndex | pd.DataFrame | None,
        samples: pd.Index | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        rpkm = self.features(features)
        metadata = self.sample_metadata
        if samples is not None:
            rpkm = rpkm.reindex(index=samples)
            metadata = metadata.reindex(index=samples)
        rpkm = rpkm.set_axis(rpkm.columns.map(" - ".join), axis=1)
        return rpkm, metadata



    def classify_by_organism(
        self,
        n_replicates: int = 10,
        n_interaction_features: int = 10,
    ) -> Dict[str, pd.DataFrame]:
        """
        For each organism, fit a classifier per study separating cases from
        controls on that organism's bin abundance, with every validation split
        made by participant.

        Returns three tables: ``replicates`` (validation ROC-AUC per split),
        ``shap`` (mean absolute SHAP per bin, one column per study, plus their
        geometric mean), and ``interactions`` (pairwise SHAP interaction
        strengths among each model's most important bins).
        """
        organisms = [
            organism for organism in self.studies[0].organisms
            if all(organism in study.contrast_dirs for study in self.studies)
        ]

        replicates, shap_panels, interactions = [], [], []
        for organism in organisms:
            per_study = {}
            for study in self.studies:
                contrast = study.contrast(organism)
                people = study.sample_metadata(["study", "participant"])
                result = fit_classifier(
                    contrast.abund,
                    contrast.metadata[study.parameter],
                    # Qualified by cohort, so two cohorts' participant IDs cannot meet
                    (people["study"].astype(str) + "/" + people["participant"].astype(str))
                    .where(people["participant"].notna()),
                    n_replicates=n_replicates,
                    n_interaction_features=n_interaction_features,
                )
                if result is None:
                    continue
                per_study[study.label] = result.shap
                replicates.extend(
                    {
                        "organism": organism,
                        "study": study.label,
                        "replicate": replicate,
                        "roc_auc": auc,
                        "n_samples": result.n_samples,
                    }
                    for replicate, auc in enumerate(result.replicate_auc)
                )
                if result.interactions is not None:
                    interactions.append(
                        result.interactions
                        .rename_axis(index="bin_a", columns="bin_b")
                        .stack()
                        .rename("mean_abs_interaction")
                        .reset_index()
                        .assign(organism=organism, study=study.label)
                    )

            # A bin can only be compared across studies if every study modelled it
            if len(per_study) == len(self.studies):
                shap_panels.append(
                    pd.DataFrame(per_study).fillna(0.0).rename_axis(index="bin")
                    .assign(organism=organism)
                    .reset_index()
                )

        shap = pd.concat(shap_panels, ignore_index=True)
        labels = [study.label for study in self.studies]
        shap["combined"] = np.exp(np.log(shap[labels].clip(lower=1e-12)).mean(axis=1))

        return {
            "replicates": pd.DataFrame(replicates),
            "shap": shap.sort_values(
                ["combined", "organism", "bin"], ascending=[False, True, True]
            ),
            "interactions": pd.concat(interactions, ignore_index=True),
        }

    def plot_classifier_performance(
        self,
        replicates: pd.DataFrame,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """ROC-AUC per organism and study, with the spread across replicates."""
        summary = (
            replicates
            .groupby(["organism", "study"])
            .agg(auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"))
            .reset_index()
        )
        fig = self._organism_study_bars(
            summary, y="auc_mean", study_order=[study.label for study in self.studies],
            labels={"auc_mean": "Validation ROC-AUC"}, hover_data={"auc_std": ":.3f"},
            width=width, height=height, error_y="auc_std",
        )
        fig.update_traces(error_y=dict(thickness=1, width=4))
        # The line at 0.5 is chance; like the other reference lines it carries
        # no label of its own
        fig.add_hline(y=0.5, **THRESHOLD_LINE)
        ceiling = (summary["auc_mean"] + summary["auc_std"]).max()
        fig.update_yaxes(range=[0.4, min(1.0, ceiling + 0.05)])
        save_image(fig, file_prefix)
        return fig

    def plot_shap_comparison(
        self,
        shap: pd.DataFrame,
        organism: str,
        n_labelled: int = 5,
        width: int = 540,
        height: int = 520,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Importance of one organism's bins in each study's model, against each
        other. Bins near the diagonal carry signal in both.
        """
        df = shap.loc[shap["organism"] == organism].sort_values(["combined", "bin"], ascending=[False, True])
        fig, x_label, y_label, limit = self._shap_scatter(
            df, width=width, height=height,
        )
        fig.update_traces(marker=dict(size=6, opacity=DENSE_MARKER_OPACITY, color=PRIMARY))
        _label_top_bins(fig, df.head(n_labelled), x_label, y_label, limit, lambda row: row["bin"])
        save_image(fig, file_prefix)
        return fig

    def _shap_scatter(self, df: pd.DataFrame, width: int, height: int, **scatter_kwargs):
        """
        Importance to the first study's model against importance to the
        second's, on equal axes with the diagonal drawn. Returns the figure,
        the two axis columns and the axis limit.
        """
        if len(self.studies) != 2:
            raise ValueError("SHAP comparisons need exactly two studies")
        x_label, y_label = (study.label for study in self.studies)
        limit = max(df[x_label].max(), df[y_label].max()) * 1.08
        fig = px.scatter(
            data_frame=df,
            x=x_label,
            y=y_label,
            hover_name="bin",
            template=TEMPLATE,
            labels={
                x_label: f"Mean |SHAP|, {x_label}",
                y_label: f"Mean |SHAP|, {y_label}",
                "organism": "Organism",
            },
            width=width,
            height=height,
            range_x=[0, limit],
            range_y=[0, limit],
            **scatter_kwargs,
        )
        fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit,
                      line=dict(color="#b0b0b0", dash="dash", width=1))
        # No title or legend above, so the top margin only clears the last tick
        fig.update_layout(margin=dict(t=20))
        return fig, x_label, y_label, limit

    def plot_shap_comparison_all(
        self,
        shap: pd.DataFrame,
        n_labelled: int = 8,
        width: int = 720,
        height: int = 560,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        Every organism's bins on one plot: importance to the first study's
        model against importance to the second's, colored by organism, with
        the bins ranking highest on the combined importance named.
        """
        df = shap.sort_values(["combined", "organism", "bin"], ascending=[False, True, True])
        fig, x_label, y_label, limit = self._shap_scatter(
            df, width=width, height=height,
            color="organism",
            color_discrete_map=organism_colors(df["organism"]),
            category_orders={"organism": organism_order(df["organism"])},
            hover_data={"combined": ":.4f", "organism": True},
        )
        fig.update_traces(marker=dict(size=6, opacity=DENSE_MARKER_OPACITY, line_width=0))
        _label_top_bins(
            fig, df.head(n_labelled), x_label, y_label, limit,
            lambda row: f"{row['organism']} {row['bin']}",
        )
        save_image(fig, file_prefix)
        return fig

    def importance_enrichment(
        self,
        shap: pd.DataFrame,
        top_fraction: float = 0.1,
    ) -> pd.DataFrame:
        """
        Whether each organism is over-represented among the bins each study's
        models rely on most: for each study, the bins in the top
        ``top_fraction`` of mean |SHAP| across every modelled bin, tested
        against the organisms' shares of all the modelled bins. One row per
        organism per study, labeled by a ``group`` column.
        """
        universe = pd.MultiIndex.from_frame(shap[["organism", "bin"]])
        organisms = organism_order(shap["organism"])
        n_top = max(1, int(round(top_fraction * len(shap))))
        panels = []
        for study in self.studies:
            top = shap.nlargest(n_top, study.label, keep="all")
            foreground = pd.MultiIndex.from_frame(top[["organism", "bin"]])
            panels.append(enrich_organisms(foreground, universe, organisms).assign(group=study.label))
        return pd.concat(panels, ignore_index=True)

    def plot_importance_enrichment(
        self,
        enrichment: pd.DataFrame,
        qvalue_threshold: float = 0.2,
        width: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """The output of :meth:`importance_enrichment`, drawn like the association enrichment."""
        return plot_enrichment(
            enrichment,
            label="organism",
            axis_title="Organism",
            qvalue_threshold=qvalue_threshold,
            order=organism_order(enrichment["organism"]),
            width=width,
            height=None,
            file_prefix=file_prefix,
        )

    def plot_interaction_share(
        self,
        interactions: pd.DataFrame,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        How much of each model's attribution among its top bins comes from
        bins acting jointly rather than on their own: the off-diagonal SHAP
        interaction attribution as a share of the total, one bar per organism
        and study. The strongest pair of bins in each model is in the hover.

        A share near zero means the bins add up independently; the higher it
        is, the more the model's signal lies in combinations of bins. With a
        ``file_prefix`` the shares and strongest pairs are also written as CSV.
        """
        rows = []
        for (organism, study), model in interactions.groupby(["organism", "study"]):
            own = model["bin_a"] == model["bin_b"]
            main = model.loc[own, "mean_abs_interaction"].sum()
            joint = model.loc[~own, "mean_abs_interaction"].sum()
            pairs = model.loc[model["bin_a"] < model["bin_b"]].sort_values(
                ["mean_abs_interaction", "bin_a", "bin_b"], ascending=[False, True, True]
            )
            strongest = pairs.iloc[0]
            rows.append({
                "organism": organism,
                "study": study,
                "share": joint / (main + joint),
                "strongest_pair": f"{strongest['bin_a']} x {strongest['bin_b']}",
                "strongest_over_main": strongest["mean_abs_interaction"] / model.loc[own, "mean_abs_interaction"].max(),
            })
        summary = pd.DataFrame(rows)
        if file_prefix is not None:
            summary.to_csv(file_prefix + ".csv", index=False)
        n_top = interactions.groupby(["organism", "study"])["bin_a"].nunique().max()
        fig = self._organism_study_bars(
            summary, y="share", study_order=[study.label for study in self.studies],
            labels={
                "share": "Share of attribution<br>from bin interactions",
                "strongest_over_main": "Strongest pair / strongest main effect",
                "strongest_pair": "Strongest pair",
            },
            hover_data={"share": ":.2f", "strongest_pair": True, "strongest_over_main": ":.2f"},
            footnote=f"Attribution among each model's {n_top} most important bins, split into main effects and pairwise interactions",
            width=width, height=height,
        )
        fig.update_yaxes(range=[0, min(1.0, summary["share"].max() * 1.1)], tickformat=".0%")
        save_image(fig, file_prefix)
        return fig



def _label_top_bins(fig: go.Figure, top: pd.DataFrame, x_label: str, y_label: str, limit: float, text) -> None:
    """
    Name the bins in ``top`` on a SHAP scatter. The named bins crowd the
    lower-left corner, so each label is set out to the right, spaced evenly
    down the empty side of the plot, and tied back to its point with an
    arrow.
    """
    top = top.sort_values([y_label, x_label], ascending=False).reset_index(drop=True)
    for i, row in top.iterrows():
        fig.add_annotation(
            x=row[x_label], y=row[y_label],
            ax=limit * 0.55,
            ay=limit * (0.95 - 0.5 * i / max(len(top) - 1, 1)),
            axref="x", ayref="y",
            text=text(row),
            showarrow=True, arrowhead=2, arrowwidth=1, arrowcolor="#444444",
            font=dict(size=11), bgcolor="rgba(255,255,255,0.85)", xanchor="left",
        )


def _significance_stars(p_value: float) -> str:
    for threshold, stars in [(0.001, "***"), (0.01, "**"), (0.05, "*")]:
        if p_value < threshold:
            return stars
    return ""


def _sorted_clusters(values: pd.Series) -> List[str]:
    labels = values.drop_duplicates().tolist()
    labels.sort(key=lambda name: int(name.split(" ")[1]))
    return labels
