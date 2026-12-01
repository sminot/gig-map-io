"""
Study: a named set of gig-map outputs that are analyzed together.

A study ties together the contrast-metagenomes, pangenome, and phylogeny
outputs for one comparison (e.g. "GvHD - Fredricks"), keyed by organism. It is
serialized as JSON holding relative paths, so that a study definition can be
checked in alongside the analysis code and re-resolved against a downloaded
copy of the data.
"""

from __future__ import annotations

import json
import logging
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from Bio import SeqIO
from plotly import graph_objects as go

from .contrast_metagenomes import ContrastMetagenomes
from .contrast_metagenomes_set import ContrastMetagenomesSet
from .pangenome import Pangenome
from .pangenome_set import PangenomeSet
from .phylogeny import PangenomePhylogeny
from .phylogeny_set import PangenomePhylogenySet
from .sample_group import SampleGroup
from ..helpers.enrichment import enrich_organisms, plot_enrichment
from ..helpers.ncbi import genome_names
from ..helpers.significance import ALL_COHORTS, call_direction
from ..helpers.style import FDR_THRESH, organism_order

logger = logging.getLogger(__name__)

#: A species is taken to be in a sample where at least half of its core
#: genome's genes have reads, as a genome carries a bin where it has half of
#: its genes, and to be carried by a participant where it is in at least half
#: of their samples
SPECIES_GENES_DETECTED = 0.5
SPECIES_PRESENT_SHARE = 0.5
#: A bin is carried in a sample with its species where its RPKM is at least
#: this share of the species' core genome's, as in ``bin_contingency``
BIN_CARRIED_RATIO = 0.25

#: The two sets the significant bins are split into, by the sign of their
#: effect, labeled "<side> in <cases>"
DIRECTIONS = {"Higher": "positive", "Lower": "negative"}


class Study:
    """
    A named collection of gig-map workflow outputs analyzed as a unit.

    Parameters
    ----------
    name:
        Short slug identifying the study (matches the JSON file name).
    label:
        Display name used in figure titles and axis labels.
    parameter:
        Name of the association parameter tested in the contrasts. ``None``
        for studies that hold only pangenome/phylogeny outputs.
    contrasts, pangenomes, phylogenies:
        Maps of organism name to the output directory for that workflow,
        named relative to the root of the dataset collection rather than to
        any particular filesystem.
    datasets:
        Where that collection lives. Defaults to ``datasets`` in the current
        working directory; pass it explicitly to read the same definition
        against a copy of the data somewhere else.
    sample_groups:
        Named recodings of the contrast metadata into labeled categoricals
        (see :class:`~gig_map_io.models.sample_group.SampleGroup`).
    taxonomic_profiles:
        MetaPhlAn tables of the study's samples, named relative to the
        dataset collection like the outputs above, each with one row per
        clade named by its lineage and one column of percentages per sample,
        named as the contrasts name it. A study with several cohorts lists
        one per cohort that has one.
    """

    def __init__(
        self,
        name: str,
        label: str | None = None,
        parameter: str | None = None,
        contrasts: Dict[str, str] | None = None,
        pangenomes: Dict[str, str] | None = None,
        phylogenies: Dict[str, str] | None = None,
        sample_groups: Dict[str, SampleGroup] | None = None,
        taxonomic_profiles: List[str] | None = None,
        datasets: str | Path = "datasets",
    ) -> None:
        self.name = name
        self.label = label if label is not None else name
        self.parameter = parameter
        self.contrast_dirs = dict(contrasts or {})
        self.pangenome_dirs = dict(pangenomes or {})
        self.phylogeny_dirs = dict(phylogenies or {})
        self.sample_groups = dict(sample_groups or {})
        self.taxonomic_profile_paths = list(taxonomic_profiles or [])
        self.datasets = Path(datasets)

        if self.contrast_dirs and self.parameter is None:
            raise ValueError(f"Study {name!r} defines contrasts but no parameter")


    @classmethod
    def from_json(cls, path: str | Path, datasets: str | Path = "datasets") -> "Study":
        """
        Read a study definition from a JSON file.

        The dataset directories named inside the file are resolved against
        ``datasets``, not against the location of the JSON file, so a
        definition stays valid wherever the data has been copied to.
        """
        with Path(path).open() as handle:
            spec = json.load(handle)

        return cls(
            name=spec["name"],
            label=spec.get("label"),
            parameter=spec.get("parameter"),
            contrasts=spec.get("contrasts"),
            pangenomes=spec.get("pangenomes"),
            phylogenies=spec.get("phylogenies"),
            sample_groups={
                key: SampleGroup.from_dict(val)
                for key, val in spec.get("sample_groups", {}).items()
            },
            taxonomic_profiles=spec.get("taxonomic_profiles"),
            datasets=datasets,
        )

    def to_json(self, path: str | Path) -> None:
        """Write this study definition to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")

    def to_dict(self) -> dict:
        spec: dict = {"name": self.name, "label": self.label}
        if self.parameter is not None:
            spec["parameter"] = self.parameter
        for key, val in [
            ("contrasts", self.contrast_dirs),
            ("pangenomes", self.pangenome_dirs),
            ("phylogenies", self.phylogeny_dirs),
        ]:
            if val:
                spec[key] = val
        if self.sample_groups:
            spec["sample_groups"] = {
                key: val.to_dict() for key, val in self.sample_groups.items()
            }
        if self.taxonomic_profile_paths:
            spec["taxonomic_profiles"] = self.taxonomic_profile_paths
        return spec

    def __repr__(self) -> str:
        return (
            f"Study(name={self.name!r}, parameter={self.parameter!r}, "
            f"organisms={len(self.organisms)})"
        )


    def _resolve(self, dirs: Dict[str, str]) -> Dict[str, Path]:
        return {name: self.datasets / path for name, path in dirs.items()}

    @cached_property
    def contrasts(self) -> ContrastMetagenomesSet:
        if not self.contrast_dirs:
            raise ValueError(f"Study {self.name!r} defines no contrasts")
        return ContrastMetagenomesSet(self._resolve(self.contrast_dirs), self.parameter)

    @cached_property
    def pangenomes(self) -> PangenomeSet:
        if not self.pangenome_dirs:
            raise ValueError(f"Study {self.name!r} defines no pangenomes")
        return PangenomeSet(self._resolve(self.pangenome_dirs))

    @cached_property
    def phylogenies(self) -> PangenomePhylogenySet:
        if not self.phylogeny_dirs:
            raise ValueError(f"Study {self.name!r} defines no phylogenies")
        return PangenomePhylogenySet(self._resolve(self.phylogeny_dirs))

    @property
    def organisms(self) -> List[str]:
        """Organism names, in the order they appear in the study definition."""
        for dirs in (self.contrast_dirs, self.pangenome_dirs, self.phylogeny_dirs):
            if dirs:
                return list(dirs)
        return []

    def contrast(self, organism: str) -> ContrastMetagenomes:
        return self.contrasts[organism]

    def pangenome(self, organism: str) -> Pangenome:
        return self.pangenomes[organism]

    def phylogeny(self, organism: str) -> PangenomePhylogeny:
        return self.phylogenies[organism]


    def sample_metadata(self, groups: Iterable[str] | None = None) -> pd.DataFrame:
        """
        Resolve the study's sample groups against the contrast metadata.

        Returns one column per sample group, indexed by sample.
        """
        metadata = self.contrasts.metadata
        names = list(groups) if groups is not None else list(self.sample_groups)
        missing = [name for name in names if name not in self.sample_groups]
        if missing:
            raise KeyError(f"Study {self.name!r} defines no sample group(s) {missing}")
        return pd.DataFrame(
            {name: self.sample_groups[name].resolve(metadata) for name in names}
        )

    def group_order(self, group: str) -> List[str]:
        """Category order declared for one sample group."""
        return list(self.sample_groups[group].order)

    @cached_property
    def taxonomic_profile(self) -> pd.DataFrame:
        """
        The species rows of the study's MetaPhlAn tables, one column per
        sample, each column a share of the sample's classified species that
        sums to 1. MetaPhlAn reports the reads it cannot assign as an
        ``UNCLASSIFIED`` (or ``UNKNOWN``) row, a share that differs between
        its versions and with host contamination, so those are left out and
        the rest scaled to the whole. A sample with no classified species is
        left out. Empty where the study names no tables.
        """
        tables = [
            pd.read_csv(self.datasets / path, sep="\t", comment="#", index_col="clade_name")
            for path in self.taxonomic_profile_paths
        ]
        if not tables:
            return pd.DataFrame()
        # Every rank above a species row repeats its sum, and the strain
        # rows below it split it, so the species rows alone hold each read once
        profile = pd.concat(
            [table[table.index.str.split("|").str[-1].str.startswith("s__")] for table in tables],
            axis=1,
        ).fillna(0)
        if profile.columns.duplicated().any():
            raise ValueError(f"Study {self.name!r}: a sample appears in two taxonomic profiles")
        classified = profile.sum()
        return profile.loc[:, classified > 0] / classified[classified > 0]

    def clade_share(self, clade: str) -> pd.Series:
        """
        The share of each sample's classified species that belong to
        ``clade``, a MetaPhlAn clade name such as ``g__Alistipes``, from
        :attr:`taxonomic_profile`; NaN for a sample without a profile.
        """
        profile = self.taxonomic_profile
        samples = self.contrasts.metadata.index
        if profile.empty:
            return pd.Series(np.nan, index=samples)
        in_clade = profile.index.to_series().str.split("|").apply(lambda lineage: clade in lineage)
        return profile[in_clade.values].sum().reindex(samples)


    @property
    def association(self) -> pd.DataFrame:
        return self.contrasts.association

    def bin_associations(self) -> pd.DataFrame:
        """
        Every tested bin: its ``log2_fold_change``, ``qvalue`` and ``call``
        (``<``, ``=`` or ``>``), indexed by (pangenome, bin).
        """
        association = self.association
        return (
            association.assign(call=call_direction(association))
            .set_index(["pangenome", "feature"])[["log2_fold_change", "qvalue", "call"]]
        )

    def significant_bins(
        self,
        fdr_thresh: float = FDR_THRESH,
        direction: str | None = None,
    ) -> pd.DataFrame:
        """
        Association results for the bins called higher or lower in cases by
        ``helpers.significance.call_direction``, with the call in ``call``.

        Parameters
        ----------
        fdr_thresh:
            Maximum FDR-adjusted q-value.
        direction:
            ``"positive"`` or ``"negative"`` to keep only the bins higher or
            lower in cases; ``None`` (default) keeps both.

        Returns
        -------
        DataFrame indexed by (pangenome, feature), in order of p-value.
        """
        if direction not in (None, "positive", "negative"):
            raise ValueError("direction must be 'positive', 'negative', or None")
        df = (
            self.association
            .assign(call=lambda d: call_direction(d, sig_thresh=fdr_thresh))
            .set_index(["pangenome", "feature"])
        )
        keep = {None: [">", "<"], "positive": [">"], "negative": ["<"]}[direction]
        # Stable, so that bins tied on p-value keep the association's order
        return df.loc[df["call"].isin(keep)].sort_values(by="pvalue", kind="stable")

    @cached_property
    def tested_bins(self) -> pd.MultiIndex:
        """
        The (pangenome, bin) pairs the association analysis tested: those
        passing the abundance filter, the bins the FDR correction covers.

        This is the right background for asking what is over-represented among
        the bins it called significant: a bin that was never tested -- below
        the filter, it is always called "=" -- had no chance of being called.
        """
        tested = self.association.loc[~self.association["low_abundance"]]
        return pd.MultiIndex.from_frame(tested[["pangenome", "feature"]], names=["pangenome", "bin"])

    def significant_bins_by_direction(self, cases: str = "cases") -> Dict[str, pd.MultiIndex]:
        """
        The significant bins split by the direction of their effect, as a map
        of label ("Higher in cases", or in whatever ``cases`` names the
        case-like group) to (pangenome, bin) pairs.
        """
        return {
            f"{side} in {cases}": self.significant_bins(direction=direction).index
            for side, direction in DIRECTIONS.items()
        }


    def find_enriched_organisms(
        self,
        features: pd.MultiIndex | pd.DataFrame,
        alternative: str = "greater",
    ) -> pd.DataFrame:
        """
        Test whether each organism contributed more bins to the given set than
        its share of the bins this study tested.

        Fisher's exact test per organism, FDR-corrected across organisms.

        Returns
        -------
        DataFrame with one row per organism: the number of its bins in the
        foreground and in the background, the totals, the odds ratio, and the
        p- and q-values.
        """
        index = features.index if isinstance(features, pd.DataFrame) else features
        return enrich_organisms(index, self.tested_bins, self.organisms, alternative)

    def organism_enrichment(self, cases: str = "cases") -> pd.DataFrame:
        """
        Organism enrichment among the positively and among the negatively
        associated bins, tested independently and labeled by a ``group``
        column (see :meth:`significant_bins_by_direction` for ``cases``).
        """
        return pd.concat(
            [
                self.find_enriched_organisms(index).assign(group=label)
                for label, index in self.significant_bins_by_direction(cases).items()
            ],
            ignore_index=True,
        )

    def annotation_enrichment(self, cases: str = "cases") -> pd.DataFrame:
        """
        Annotation term enrichment among the positively and among the
        negatively associated bins, tested independently against the bins
        this study covered and labeled by a ``group`` column (see
        :meth:`significant_bins_by_direction` for ``cases``).
        """
        return pd.concat(
            [
                self.pangenomes.find_enriched_annotation_terms(index, universe=self.tested_bins).assign(group=label)
                for label, index in self.significant_bins_by_direction(cases).items()
            ],
            ignore_index=True,
        )

    def plot_organism_enrichment(
        self,
        enrichment: pd.DataFrame,
        qvalue_threshold: float = 0.2,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        The output of :meth:`organism_enrichment`: how many bins each organism
        contributed to each set, and how far that is from its share of the
        bins this study tested.
        """
        return plot_enrichment(
            enrichment,
            label="organism",
            axis_title="Organism",
            qvalue_threshold=qvalue_threshold,
            order=organism_order(self.organisms),
            width=width,
            height=height,
            file_prefix=file_prefix,
        )

    def plot_annotation_enrichment(
        self,
        enrichment: pd.DataFrame,
        qvalue_threshold: float = 0.2,
        max_terms: int = 20,
        width: int | None = None,
        height: int | None = None,
        file_prefix: str | None = None,
    ) -> go.Figure:
        """
        The output of :meth:`annotation_enrichment`: the terms over-represented
        in each set of bins, relative to the bins this study tested, up to
        ``max_terms`` of them. The height follows the number of terms shown
        unless given.
        """
        significant = enrichment.loc[enrichment["qvalue"] < qvalue_threshold]
        # Break ties on the term itself, so that which terms make the cut does
        # not depend on the order they happened to be collected in
        keep = (
            significant.groupby("term")["pvalue"].min()
            .reset_index()
            .sort_values(["pvalue", "term"])
            .head(max_terms)["term"]
        )
        return plot_enrichment(
            enrichment.loc[enrichment["term"].isin(keep)],
            label="term",
            axis_title="Annotation term",
            qvalue_threshold=qvalue_threshold,
            order=None,
            width=width,
            height=height,
            file_prefix=file_prefix,
        )


    @cached_property
    def core_genomes(self) -> Dict[str, str]:
        """The bin representing the core genome of each organism."""
        return self.pangenomes.core_genomes

    def bin_genome_heatmap(self, **kwargs: Any) -> go.Figure:
        return self.pangenomes.bin_genome_heatmap(**kwargs)

    def rarefaction_curve(self, **kwargs: Any) -> go.Figure:
        return self.pangenomes.rarefaction_curve(**kwargs)

    def bin_size_histogram(self, **kwargs: Any) -> go.Figure:
        return self.pangenomes.bin_size_histogram(**kwargs)

    def plot_enriched_annotation_terms(self, features, **kwargs: Any) -> go.Figure:
        return self.pangenomes.plot_enriched_annotation_terms(features, **kwargs)

    def plot_enriched_organisms(self, features, **kwargs: Any) -> go.Figure:
        return self.pangenomes.plot_enriched_organisms(features, **kwargs)

    def compare_membership_vs_distance(self, organism: str, **kwargs: Any) -> go.Figure:
        return self.pangenome(organism).compare_membership_vs_distance(**kwargs)

    def bin_gene_map(self, organism: str, bin: str, **kwargs: Any) -> go.Figure:
        return self.pangenome(organism).bin_gene_map(bin, **kwargs)

    def bin_context_map(self, organism: str, bin: str, **kwargs: Any):
        return self.pangenome(organism).bin_context_map(bin, **kwargs)

    def bin_tree_map(self, organism: str, bins: List[str], tree, **kwargs: Any):
        return self.pangenome(organism).bin_tree_map(bins, tree, **kwargs)

    def bin_presence_tree(self, organism: str, tree, groups, **kwargs: Any):
        return self.pangenome(organism).bin_presence_tree(tree, groups, **kwargs)

    def bin_tree_shares(self, organism: str, bins: List[str], tree, **kwargs: Any) -> tuple:
        """``Pangenome.bin_tree_shares``, its columns named by (organism, bin)."""
        clade, shares, labels = self.pangenome(organism).bin_tree_shares(bins, tree, **kwargs)
        shares.columns = pd.MultiIndex.from_tuples([(organism, bin_id) for bin_id in shares.columns])
        return clade, shares, labels

    def genome_names(self, cache: str | Path) -> pd.DataFrame:
        """
        A display name for every genome in the study's pangenomes, built from
        NCBI's record of each assembly; see ``helpers.ncbi.genome_names``.
        """
        return genome_names(self.pangenomes.genomes, cache)

    def bin_presence_heatmap(self, organism: str, bins, **kwargs: Any) -> go.Figure:
        return self.pangenome(organism).bin_presence_heatmap(bins, **kwargs)

    def species_present(
        self, organism: str, species_core: str, genes_detected: float = SPECIES_GENES_DETECTED,
    ) -> pd.Series:
        """
        Whether a species is present in each sample the contrast modeled:
        where at least ``genes_detected`` of the genes of its core genome
        ``species_core`` have reads. A few of a core genome's genes can draw
        many reads from related organisms where the species is absent, so
        its RPKM alone cannot say.
        """
        contrast = self.contrast(organism)
        return contrast.prop_genes_detected[species_core].reindex(contrast.rpkm.index, fill_value=0) >= genes_detected

    def species_bin_odds(
        self,
        organism: str,
        species_core: str,
        bins: Iterable[str],
        genes_detected: float = SPECIES_GENES_DETECTED,
        carried_ratio: float = BIN_CARRIED_RATIO,
    ) -> pd.DataFrame:
        """
        Whether a species' association with disease is the whole species' or
        that of the strains carrying particular bins, with one value per
        participant so that repeated samples of one person's strains count
        once. Only the samples the contrast modeled are used: those it left
        out for too few alignments are neither with nor without the species.

        A species is present in a sample as ``species_present`` says, at
        ``genes_detected``. A bin is carried
        in a sample with the species where its RPKM is at least
        ``carried_ratio`` of the core genome's and at least half of its own
        genes have reads, so that reads other organisms place on a few of its
        genes do not count. A participant carries the species, or a bin,
        where it is present in at least ``SPECIES_PRESENT_SHARE`` of their
        samples (for a bin, of their samples with the species).

        Rows are a bin and a ``stratum``: ``ALL_COHORTS``, the Mantel-Haenszel
        odds ratio, cases over controls, stratified by the ``study`` sample
        group, with ``homogeneity_pvalue`` from the Breslow-Day test of
        equal odds ratios across cohorts; or one cohort, its own odds ratio.
        The ``species_core`` rows ask whether cases carry the species less or
        more often than controls, and, in the ``abundance_*`` columns of its
        ``ALL_COHORTS`` row, whether the species is less or more abundant in
        the cases who carry it: the ratio of the geometric mean of each
        carrier's median core-genome RPKM over their samples with the
        species, cases over controls, from a regression of its logarithm on
        case status and cohort. Each other bin's rows ask whether the
        strains of cases who carry the species carry the bin less or more
        often than those of controls; ``background_rpkm`` is the bin's median
        RPKM in the samples with reads on the organism but without the
        species, the reads it draws from other organisms.

        Each odds ratio has its 95% confidence interval and the Wald p-value
        from the same variance, so that the interval excludes 1 where
        p < 0.05; a cohort lacking cases, controls, carriers or non-carriers
        is left out, and 0.5 is added to every cell of a cohort's table with
        an empty one. Odds ratios with no cohort left are missing. The bins'
        q-values are Benjamini-Hochberg across ``bins`` within each stratum;
        the species' rows' are their p-values. ``n_cases``/``n_controls``
        count the participants tested, ``carried_cases``/``carried_controls``
        those carrying. A participant recorded as both case and control is
        left out, with a warning.
        """
        import statsmodels.formula.api as smf
        from statsmodels.stats.multitest import multipletests

        bins = list(bins)
        person, rpkm, present, people, bin_carried = self._carriage(
            organism, species_core, bins, genes_detected, carried_ratio,
        )
        with_species = present & person.isin(bin_carried.index)
        by_carrier = person[with_species]
        core = np.log10(rpkm.loc[with_species, species_core].groupby(by_carrier).median())
        without_species = ~present & (rpkm.sum(axis=1) > 0)

        tables = {species_core: people}
        for bin_id in bins:
            tables[bin_id] = people.loc[bin_carried.index].assign(carried=bin_carried[bin_id])
        rows = []
        for bin_id, table in tables.items():
            rows.append(dict(
                bin=bin_id, stratum=ALL_COHORTS, **_stratified_odds(table),
                background_rpkm=np.nan if bin_id == species_core else rpkm.loc[without_species, bin_id].median(),
            ))
            for cohort, stratum in table.groupby("study"):
                rows.append(dict(bin=bin_id, stratum=cohort, **_stratified_odds(stratum)))
        result = pd.DataFrame(rows)

        abundance = smf.ols(
            "core ~ case + C(study)", people.loc[core.index].assign(core=core, case=lambda d: d["case"].astype(int)),
        ).fit()
        species_row = (result["bin"] == species_core) & (result["stratum"] == ALL_COHORTS)
        result.loc[species_row, "abundance_fold_change"] = 10 ** abundance.params["case"]
        result.loc[species_row, "abundance_ci_low"] = 10 ** abundance.conf_int().at["case", 0]
        result.loc[species_row, "abundance_ci_high"] = 10 ** abundance.conf_int().at["case", 1]
        result.loc[species_row, "abundance_pvalue"] = abundance.pvalues["case"]

        result["qvalue"] = result["pvalue"]
        for _, rows_of_stratum in result.loc[result["bin"].isin(bins)].groupby("stratum"):
            tested = rows_of_stratum["pvalue"].dropna().index
            result.loc[tested, "qvalue"] = multipletests(result.loc[tested, "pvalue"], method="fdr_bh")[1]
        return result.set_index("bin")

    def _carriage(
        self, organism: str, species_core: str, bins: List[str], genes_detected: float, carried_ratio: float,
    ) -> tuple:
        """
        Carriage of a species and of its ``bins`` by each participant, as
        ``species_bin_odds`` describes: the participant of each modeled
        sample, the samples' RPKM, whether each holds the species, one row
        per participant (``study``, ``case``, ``carried``), and, for each
        carrier, whether their strains carry each bin.
        """
        contrast = self.contrast(organism)
        metadata = self.sample_metadata(["study", "participant", "disease"])
        metadata = metadata.loc[metadata.index.isin(contrast.rpkm.index)]
        case = self.group_order("disease")[0]
        person = metadata["study"].astype(str) + "/" + metadata["participant"].astype(str)
        statuses = metadata["disease"].groupby(person).nunique()
        if (statuses > 1).any():
            logger.warning(f"Leaving out participants recorded as both case and control: {sorted(statuses.index[statuses > 1])}")
            keep = person.map(statuses == 1)
            metadata, person = metadata.loc[keep], person.loc[keep]
        rpkm = contrast.rpkm.reindex(metadata.index)
        detected = contrast.prop_genes_detected.reindex(index=metadata.index, columns=bins).fillna(0)
        present = self.species_present(organism, species_core, genes_detected).reindex(metadata.index)
        people = pd.DataFrame({
            "study": metadata["study"].groupby(person).first(),
            "case": (metadata["disease"] == case).groupby(person).first(),
            "carried": present.groupby(person).mean() >= SPECIES_PRESENT_SHARE,
        })
        with_species = present & person.isin(people.index[people["carried"]])
        bin_carried = (
            rpkm.loc[with_species, bins].ge(carried_ratio * rpkm.loc[with_species, species_core], axis=0)
            & (detected.loc[with_species, bins] >= 0.5)
        ).groupby(person[with_species]).mean() >= SPECIES_PRESENT_SHARE
        return person, rpkm, present, people, bin_carried

    def strain_odds(
        self,
        organism: str,
        species_core: str,
        bins: Iterable[str],
        genes_detected: float = SPECIES_GENES_DETECTED,
        carried_ratio: float = BIN_CARRIED_RATIO,
    ) -> pd.DataFrame:
        """
        Whether cases carry a species, or the strains of it carrying each of
        ``bins``, less or more often than controls, over every participant:
        where ``species_bin_odds`` compares bins among the species' carriers,
        this counts a participant as carrying a bin's strains only where they
        carry the species and its strains carry the bin, so that the strains
        marked by a bin can be set beside the species as a whole. Carriage is
        called as ``species_bin_odds`` calls it, at the same cutoffs.

        Rows are a bin (``species_core`` for the species) and a ``stratum``:
        ``ALL_COHORTS``, the Mantel-Haenszel odds ratio, cases over controls,
        stratified by the ``study`` sample group, with ``homogeneity_pvalue``
        from the Breslow-Day test of equal odds ratios across cohorts; or one
        cohort, its own odds ratio; each with its 95% confidence interval and
        Wald p-value, and the counts of participants tested and carrying, as
        in ``species_bin_odds``.
        """
        bins = list(bins)
        _, _, _, people, bin_carried = self._carriage(organism, species_core, bins, genes_detected, carried_ratio)
        tables = {species_core: people} | {
            bin_id: people.assign(
                carried=bin_carried[bin_id].reindex(people.index, fill_value=False).astype(bool),
            )
            for bin_id in bins
        }
        rows = []
        for bin_id, table in tables.items():
            rows.append(dict(bin=bin_id, stratum=ALL_COHORTS, **_stratified_odds(table)))
            for cohort, stratum in table.groupby("study", sort=True):
                rows.append(dict(bin=bin_id, stratum=cohort, **_stratified_odds(stratum)))
        return pd.DataFrame(rows).set_index("bin")

    def write_bin_proteins(self, features: Iterable[tuple], directory: Path) -> None:
        """
        Write the protein sequences of each (pangenome, bin) pair in
        ``features`` to ``<directory>/<pangenome> <bin>.faa``, one record per
        gene (``Pangenome.bin_proteins``).
        """
        by_organism: Dict[str, List[str]] = {}
        for organism, bin_id in features:
            by_organism.setdefault(organism, []).append(bin_id)
        for organism, bins in sorted(by_organism.items()):
            for bin_id, records in self.pangenome(organism).bin_proteins(bins).items():
                SeqIO.write(records, Path(directory) / f"{organism} {bin_id}.faa", "fasta")

    def bin_carriers(self, features: Iterable[tuple], genome_names: pd.DataFrame) -> pd.DataFrame:
        """
        Every genome carrying any gene of the (pangenome, bin) pairs in
        ``features``: one row per genome and one column per bin, holding how
        many of the bin's genes gig-map detected in it. A genome of the bin's
        own organism without any of its genes holds 0; another organism's
        genome is left blank. Bins run by organism, then by bin number, and the
        rows by organism, species and accession.

        A genome NCBI publishes under both a GenBank (GCA_) and a RefSeq (GCF_)
        accession is one row naming both; the two copies' counts are the same.
        ``genome_names`` is the table ``genome_names`` writes, which gives each
        row its species, NCBI organism name, strain and assembly level.
        """
        features = sorted(features, key=lambda f: (f[0], int(f[1].split()[-1])))
        columns = {
            (organism, bin_id): f"{organism} {bin_id} ({int(self.pangenome(organism).bin_size[bin_id])} genes)"
            for organism, bin_id in features
        }
        names = genome_names.set_index("genome")
        detected = pd.concat([
            self.pangenome(organism).genome_content
            .loc[lambda df: (df["bin"] == bin_id) & (df["n_genes_detected"] > 0), ["genome", "n_genes_detected"]]
            .assign(pangenome=organism, column=columns[(organism, bin_id)])
            for organism, bin_id in features
        ])
        detected["accession"] = detected["genome"].map(names["accession"])
        # The accession less its GCA_/GCF_ prefix, which the two copies share
        detected["assembly"] = detected["accession"].str[4:]

        wide = detected.pivot_table(
            index=["pangenome", "assembly"], columns="column", values="n_genes_detected", aggfunc="max",
        ).reindex(columns=list(columns.values()))
        for organism in organism_order(f[0] for f in features):
            own = [column for (bin_organism, _), column in columns.items() if bin_organism == organism]
            rows = wide.index.get_level_values("pangenome") == organism
            wide.loc[rows, own] = wide.loc[rows, own].fillna(0)

        copies = detected.drop_duplicates("genome").join(names.drop(columns="accession"), on="genome")
        accessions = copies.pivot_table(
            index="assembly", columns=copies["accession"].str[:3], values="accession", aggfunc="first",
        ).reindex(columns=["GCF"])
        # The GenBank copy of an assembly with a RefSeq one is no longer
        # counted, as a twin, so its accession is found by assembly instead
        genbank = names.loc[names["accession"].str.startswith("GCA_"), "accession"]
        genbank = pd.Series(genbank.values, index=genbank.str[4:].values).groupby(level=0).first()
        # Each genome described from its RefSeq record where it has one
        record = copies.sort_values("accession", ascending=False).drop_duplicates("assembly").set_index("assembly")
        annotations = pd.DataFrame({
            # NCBI's organism name can carry a strain other than the record's own
            # (a re-sequenced isolate of DSM 17242), so the species is its first two words
            "species": record["organism_name"].str.split().str[:2].str.join(" "),
            "organism_name": record["organism_name"],
            "strain": record["strain"].fillna(record["isolate"]),
            "refseq_accession": accessions["GCF"],
            "genbank_accession": genbank.reindex(record.index),
            "assembly_level": record["assembly_level"],
        }, index=record.index)

        counts = list(columns.values())
        table = (
            wide.reset_index()
            .join(annotations, on="assembly")
            .sort_values(["pangenome", "species", "assembly"])
        )
        table[counts] = table[counts].astype("Int64")
        return table[["pangenome", *annotations.columns, *counts]].reset_index(drop=True)

    def bin_carrier_shares(self, features: Iterable[tuple], genome_names: pd.DataFrame) -> pd.DataFrame:
        """
        The genomes of ``bin_carriers`` with the share of each bin's genes
        detected in them, to draw beneath the bins' abundance
        (``bin_abundance_heatmap(carriers=...)``): one column per
        (pangenome, bin), indexed by the genome's species ("A. finegoldii",
        or its organism where NCBI names none) and a label of species, strain
        and accession. Another organism's genome holds NaN.
        """
        features = list(features)
        table = self.bin_carriers(features, genome_names)
        sizes = {(organism, bin_id): int(self.pangenome(organism).bin_size[bin_id]) for organism, bin_id in features}
        shares = pd.DataFrame({
            feature: table[f"{feature[0]} {feature[1]} ({size} genes)"].astype(float) / size
            for feature, size in sizes.items()
        })
        words = table["species"].str.split()
        species = (words.str[0].str[0] + ". " + words.str[1]).fillna(table["pangenome"])
        accession = table["refseq_accession"].fillna(table["genbank_accession"])
        strain = (" " + table["strain"]).fillna("")
        label = species + strain + " (" + accession + ")"
        shares.index = pd.MultiIndex.from_arrays([species, label], names=["species", "genome"])
        return shares


    def volcano_plot(self, **kwargs: Any) -> go.Figure:
        return self.contrasts.volcano_plot(**kwargs)

    def ma_plot(self, **kwargs: Any) -> go.Figure:
        return self.contrasts.ma_plot(**kwargs)

    def bin_abundance_heatmap(self, features, **kwargs: Any) -> go.Figure:
        """
        The sample annotations named in ``annotation_cols`` are shown with the
        display names and order the study's sample groups give them.
        """
        annotation_cols = kwargs.get("annotation_cols")
        if isinstance(annotation_cols, dict):
            labels, orders = {}, {}
            for column, display in annotation_cols.items():
                group_labels, group_order = self._metadata_group(column)
                if group_labels:
                    labels[display] = group_labels
                if group_order:
                    orders[display] = group_order
            kwargs.setdefault("annotation_labels", labels)
            kwargs.setdefault("annotation_orders", orders)
        return self.contrasts.bin_abundance_heatmap(features, **kwargs)

    def plot_bin_abundance(self, organism: str, bin: str, **kwargs: Any) -> go.Figure:
        """
        The metadata column used for ``color`` or ``facet_row`` is shown with
        the display names and order the study's sample groups give it.
        """
        columns = {kwargs.get(key) for key in ("color", "facet_row", "facet_col")} - {None}
        if len(columns) == 1:
            labels, order = self._metadata_group(next(iter(columns)))
            kwargs.setdefault("group_labels", labels)
            kwargs.setdefault("group_order", order or None)
        return self.contrast(organism).plot_bin_abundance(bin, **kwargs)

    def plot_bin_contingency(self, organism: str, bin: str, **kwargs: Any) -> go.Figure:
        kwargs.setdefault("metadata_col", self.parameter)
        kwargs.setdefault("group_labels", self._metadata_group(kwargs["metadata_col"])[0])
        return self.contrast(organism).plot_bin_contingency(bin, **kwargs)

    def plot_bin_contingency_heatmap(self, organism: str, bin: str, **kwargs: Any) -> go.Figure:
        kwargs.setdefault("metadata_col", self.parameter)
        kwargs.setdefault("group_labels", self._metadata_group(kwargs["metadata_col"])[0])
        return self.contrast(organism).plot_bin_contingency_heatmap(bin, **kwargs)

    def _metadata_group(self, metadata_col: str) -> tuple[Dict[str, str], List[str]]:
        """
        Display names for the values of a metadata column, and the order to
        show them in, taken from whichever sample group reads that column.
        Lets a figure say "BSI" where the contrast says 1, without the
        analysis script repeating the mapping the study definition already
        carries. Empty when no sample group labels the column.
        """
        for group in self.sample_groups.values():
            for source in group.sources:
                if source.column == metadata_col and source.labels:
                    return dict(source.labels), list(group.order)
        return {}, []

    def _compare(self, method: str, comparator: "Study", kwargs: dict) -> go.Figure:
        kwargs.setdefault("self_label", self.label)
        kwargs.setdefault("comparator_label", comparator.label)
        return getattr(self.contrasts, method)(comparator.contrasts, **kwargs)

    def compare_sig_scatter(self, comparator: "Study", **kwargs: Any) -> go.Figure:
        return self._compare("compare_sig_scatter", comparator, kwargs)

    def compare_sig_categories(self, comparator: "Study", **kwargs: Any) -> go.Figure:
        return self._compare("compare_sig_categories", comparator, kwargs)

    def compare_sig_heatmap(self, comparator: "Study", **kwargs: Any) -> go.Figure:
        return self._compare("compare_sig_heatmap", comparator, kwargs)

    def compare_association_scatter(self, comparator: "Study", **kwargs: Any) -> go.Figure:
        return self._compare("compare_association_scatter", comparator, kwargs)

    def compare_volcano_with_estimate(self, comparator: "Study", **kwargs: Any) -> go.Figure:
        return self._compare("compare_volcano_with_estimate", comparator, kwargs)


    def describe_bins(
        self,
        features: pd.MultiIndex | pd.DataFrame,
        odds_by: str | None = None,
        ref_group: Any = 1,
        comp_group: Any = 0,
        threshold: float | str = 10.0,
    ) -> pd.DataFrame:
        """
        Summarize a set of pangenome bins: size, prevalence, and log2 odds
        ratio of detection between the contrast groups.

        Parameters
        ----------
        features:
            (pangenome, bin) pairs to describe.
        odds_by:
            Name of a sample group; the odds ratio is computed separately
            within each of its levels, one column per level. When ``None``,
            a single odds ratio is computed across all samples.
        ref_group, comp_group:
            Values of the contrast parameter to use as the reference and
            comparison groups. A positive log2 odds ratio means the bin is
            more often detected in ``comp_group``.
        threshold:
            RPKM at or above which a bin counts as detected.
        """
        index = features.index if isinstance(features, pd.DataFrame) else features
        subsets: Dict[str, pd.Index | None] = {"log2_odds_ratio": None}
        if odds_by is not None:
            labels = self.sample_metadata([odds_by])[odds_by]
            order = self.group_order(odds_by) or sorted(labels.dropna().unique())
            subsets = {level: labels.index[labels == level] for level in order}

        rows = []
        for organism, bin_id in index:
            pangenome = self.pangenome(organism)
            contrast = self.contrast(organism)
            row = {
                "n_genes": int(pangenome.bin_size[bin_id]),
                "n_genomes": int(pangenome.bin_presence_wide[bin_id].sum()),
                "n_genomes_total": pangenome.bin_presence_wide.shape[0],
            }
            for label, samples in subsets.items():
                row[label] = np.log2(
                    contrast.calc_odds_ratio(
                        metadata_col=self.parameter,
                        ref_group=ref_group,
                        comp_group=comp_group,
                        bin_id=bin_id,
                        samples=samples,
                        threshold=threshold,
                    )
                )
            rows.append(row)

        return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(
            list(index), names=["pangenome", "bin"]
        ))


def _stratified_odds(people: pd.DataFrame) -> dict:
    """
    The Mantel-Haenszel odds of ``carried`` in cases over controls (boolean
    columns of ``people``), stratified by ``study``, as
    ``Study.species_bin_odds`` describes, with the Breslow-Day p-value of
    equal odds ratios where two or more cohorts are left.
    """
    from scipy.stats import norm
    from statsmodels.stats.contingency_tables import StratifiedTable

    tables, counts = [], []
    for _, stratum in people.groupby("study"):
        table = (
            pd.crosstab(stratum["case"], stratum["carried"])
            .reindex(index=[True, False], columns=[True, False], fill_value=0)
        )
        counts.append(table)
        if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
            continue
        values = table.values.astype(float)
        tables.append(values + 0.5 if (values == 0).any() else values)
    total = sum(counts)
    tallies = dict(
        n_cases=int(total.loc[True].sum()), n_controls=int(total.loc[False].sum()),
        carried_cases=int(total.at[True, True]), carried_controls=int(total.at[False, True]),
    )
    if not tables:
        return dict(odds_ratio=np.nan, ci_low=np.nan, ci_high=np.nan, pvalue=np.nan, homogeneity_pvalue=np.nan, **tallies)
    stratified = StratifiedTable(tables)
    low, high = stratified.oddsratio_pooled_confint()
    return dict(
        odds_ratio=stratified.oddsratio_pooled, ci_low=low, ci_high=high,
        pvalue=2 * norm.sf(abs(stratified.logodds_pooled / stratified.logodds_pooled_se)),
        homogeneity_pvalue=stratified.test_equal_odds().pvalue if len(tables) > 1 else np.nan,
        **tallies,
    )
