# gig-map-io

Python library for reading the outputs of the [gig-map](https://github.com/fredhutch/gig-map)
workflow (genes-in-genomes map) and running the analyses built on them.

## Overview

- **Reader objects** — one per gig-map workflow, each reading that workflow's
  key outputs:
  - **`Pangenome`** — gene bins, genome content, gene coordinates, ANI distances
  - **`ContrastMetagenomes`** — association results, bin abundance, sample metadata
  - **`PangenomePhylogeny`** — per-bin gene trees

  Each has a `*Set` counterpart (`PangenomeSet`, `ContrastMetagenomesSet`,
  `PangenomePhylogenySet`) wrapping a dict of readers keyed by organism, so an
  analysis can span several pangenomes at once.

- **`Study`** — names the gig-map outputs belonging to one comparison, keyed by
  organism, along with the recoding that turns raw contrast metadata into
  labeled sample groups. A study is serialized as JSON holding relative paths,
  so a definition can be checked in next to the analysis code and re-resolved
  against a downloaded copy of the data. **`StudySet`** spans several studies
  for community-level analyses.

- **Analysis methods** on those objects, rather than free functions: volcano
  plots and contrast comparisons, pangenome summaries and gene maps, community
  ordination and PERMANOVA, Leiden community types, and supervised models with
  SHAP attribution. Every plotting method takes a `file_prefix` and writes PNG,
  trimmed PNG, PDF, HTML and JSON (PNG and PDF for the matplotlib gene maps).

## Installation

```bash
pip install "gig-map-io @ git+https://github.com/sminot/gig-map-io.git"
```

For development:

```bash
git clone https://github.com/sminot/gig-map-io.git
cd gig-map-io
pip install -e ".[dev]"
```

## Quick start

### Reader objects

```python
from pathlib import Path
from gig_map_io import Pangenome, ContrastMetagenomes, PangenomePhylogeny

pangenome = Pangenome(directory=Path("/path/to/pangenome"))
pangenome.gene_bins
pangenome.genome_content
pangenome.core_genome()

contrast = ContrastMetagenomes(directory=Path("/path/to/contrast"), parameter="disease")
contrast.association
contrast.rpkm
contrast.metadata
```

### Studies

A study definition lists the dataset directories that belong together:

```json
{
  "name": "gvhd_combined",
  "label": "GvHD - Combined",
  "parameter": "disease",
  "contrasts": {"Alistipes": "Contrast - GvHD Cohorts - Alistipes (n=414) - .../data"},
  "pangenomes": {"Alistipes": "Pangenome - Alistipes (n=414) (9540b5)/data"},
  "phylogenies": {"Alistipes": "Phylogenies - Alistipes (n=414) (a057ba)/data"},
  "sample_groups": {
    "disease": {
      "sources": [{"column": "disease", "labels": {"1": "Case", "0": "Control"}}],
      "order": ["Case", "Control"]
    }
  }
}
```

Each dataset is named relative to the root of the collection, and that root is
supplied when the study is loaded (`datasets="datasets"` by default). The same
definition therefore resolves against a checkout, a download somewhere else, or
a workflow task with the data staged beside it.

A definition may also list `taxonomic_profiles`: MetaPhlAn tables of its
samples, one row per clade named by its lineage and one column of percentages
per sample, named as the contrasts name it. The contrasts' RPKM is relative
to the reads aligned to each pangenome, not to the sample, so a share of the
whole community comes from these instead: `study.clade_share("g__Alistipes")`
is that genus's share of each sample's classified species, the unclassified
share MetaPhlAn reports being left out.

```python
from gig_map_io import Study

study = Study.from_json("studies/gvhd_combined.json", datasets="/data/pangenomes")

study.volcano_plot(file_prefix="out/volcano")                              # bins kept, by q-value
study.volcano_plot(show_low_abundance=True, file_prefix="out/volcano_all")  # every bin, by p-value
study.ma_plot(file_prefix="out/ma")
study.significant_bins(fdr_thresh=0.2, direction="negative")
study.describe_bins(bins, odds_by="cohort")
study.bin_gene_map("Alistipes", "Bin 100", file_prefix="out/gene_map")
```

How a bin is called is defined once, in `helpers/significance.py`, and every
method that calls, counts or draws bins uses it:

1. **Abundance filter.** A bin whose mean RPKM across the study's samples is
   below `MIN_MEAN_RPKM` (5) is not tested. The filter ignores which samples
   are cases, so the FDR correction over the remaining bins stays valid.
2. **FDR.** Benjamini–Hochberg across the kept bins of every organism in the
   study. Low-abundance bins have no q-value.
3. **Direction** is the sign of `t value`. The association model is a linear
   regression of abundance, and gig-map reports its coefficient divided by
   the intercept (the fitted control mean) as `Estimate`. Where a fit puts
   that mean below zero, the sign of `Estimate` is the opposite of the
   association's, so it is never used for direction.
4. **Fold change.** `log2_fold_change` is log2(1 + `Estimate`), fitted case
   mean over fitted control mean. Where exactly one fitted mean is at or below
   zero, it is ±infinity in the direction of the association.
5. **Call.** Higher (`>`) or lower (`<`) in cases when the bin is kept, its
   q-value is below `FDR_THRESH` (0.2), and its fold change is at least
   `MIN_FOLD_CHANGE` (1.25) either way; otherwise `=`, unassociated.

Comparisons take another study, and label themselves from the two studies'
labels:

```python
ibd = Study.from_json("studies/ibd_combined.json")

study.compare_sig_scatter(ibd, file_prefix="out/scatter")
study.compare_sig_categories(ibd, file_prefix="out/categories")  # also out/categories.csv, the test
study.compare_sig_heatmap(ibd, file_prefix="out/categories_heatmap")
study.compare_volcano_with_estimate(ibd, file_prefix="out/joint_volcano")
```

### Sample groups

Cohorts encode the same facts differently — one study's `batch_1` is another's
`study_name`, and the study a contrast was assembled around often leaves its
own samples unlabelled. A `SampleGroup` describes that recoding declaratively:
one or more source columns tried in order, the labels to map their values onto,
an optional `default` for nulls, and the category order to use in plots.

```python
study.sample_metadata(["study", "cohort", "disease", "participant"])
study.group_order("cohort")
```

### Several studies at once

```python
from gig_map_io import StudySet

studies = StudySet.from_json("studies/gvhd_combined.json", "studies/ibd_combined.json")

studies.significant_bins()                          # bins called in every study
studies.tsne_plot("disease", file_prefix="out/tsne")
studies.permanova(file_prefix="out/permanova")
studies.pangenome_clusters("Alistipes")             # Leiden community types
studies.classify_by_organism()                      # XGBoost + SHAP per organism
```

### A species or its strains

Whether cases carry a species less often, or only the strains of it that carry
some bins, is counted by participant from each sample's share of genes
detected (`Study.species_present`: at least half of the core genome's genes
with reads), not from RPKM, which a core genome draws from relatives where
the species is absent. Odds ratios are Mantel–Haenszel, stratified by cohort,
with a Breslow–Day test of whether the cohorts agree.

```python
studies.species_bin_odds("Alistipes", "Bin 7", ["Bin 150", "Bin 199"])  # among the species' carriers
odds = studies.strain_odds("Alistipes", "Bin 7", ["Bin 199", "Bin 45"])  # over every participant, by cohort
studies.plot_strain_odds(odds, {"Bin 7": "A. finegoldii", "Bin 199": "Strains with Bin 199", "Bin 45": "Strains with Bin 45"}, file_prefix="out/forest")
```

### Running an analysis as a script

`AnalysisScript` gives a script the same command line whether it runs from a
checkout or inside a workflow that stages its inputs somewhere else:

```python
from gig_map_io import AnalysisScript

script = AnalysisScript(
    __file__,
    inputs={"bins": "associated_bins/candidate_bins/02_negative_in_both/bins.csv"},
    description=__doc__,
)

study = script.study("gvhd_combined")
bins = pd.read_csv(script.input("bins"), index_col=[0, 1])
study.bin_abundance_heatmap(bins.index, file_prefix=script.output("figure"))
```

`bin_abundance_heatmap` draws the bins' correlation beneath their abundance;
given `correlation_prefix` it writes the correlation as a figure of its own
instead, at the same width and with the same columns, so the two stacked as
separate panels still line up bin for bin.

It exposes `--datasets`, `--studies`, `--output-dir`, and one option per
declared input, each defaulting to where that thing sits in a checkout.

## Gene maps and their context

`Pangenome.bin_gene_map` draws the genes of one bin along a line, placed by
their median position across the contigs that carry at least half of them.
`Pangenome.bin_context_map` puts that map over one row per genome: the stretch
of contig around the bin with every gene on it drawn as an arrow, colored by
gene identity so that conserved synteny shows as columns of matching color,
with the bin's genes outlined. The genomes whose contigs span most of the
window are shown, a GenBank copy of a RefSeq assembly is dropped, and rows are
ordered by clustering on the genes they carry. Both use `helpers.coords.Coords`
to build the shared coordinate space, and both cover the same window
(`Pangenome._bin_window`): the largest run of the bin's genes with no gap
over `max_gap` bp, saying in a footnote how many lie elsewhere. They are drawn at print size, 7 pt text and at most 6.5 in wide (a
gene map 0.2 in per gene plus 0.6 in by default), and when the labels would
not fit at that size the hypothetical proteins go unlabeled.

## Genome names

`helpers.ncbi.genome_names` gives every assembly in a pangenome a readable
name, "A. finegoldii CE91-St15 (GCF_022846055.1)", from NCBI's Datasets record
of the accession: the genus reduced to its initial, the strain from the strain
field, the isolate, a designation the organism name carries, or a
submitter-given assembly name, in that order. Records are fetched once and
kept in a JSON cache the caller names, so a complete cache needs no network.
`Study.genome_names(cache)` covers a study's pangenomes; the context map and
`Phylogeny.newick` take the resulting mapping. `Study.bin_carriers(bins, names)`
lists every genome carrying any of the bins, one column per bin holding how
many of its genes the genome carries, with each GenBank/RefSeq pair as one row.

## Trees

A `Phylogeny` drops the GenBank leaf of any assembly also present under its
RefSeq accession when it is built, so every tree drawn shows each genome once.
`Phylogeny.compare` draws one bin's tanglegram against the core genome;
`Phylogeny.subtree(leaves, collapse_others=True)` cuts a tree to the clade
holding `leaves`, each clade without any of them drawn as one leaf, and
`Phylogeny.compare_several` sets several bins' trees beside it, leaves colored
by group (such as species) and those joined to none packed closer.

## Multi-panel figures

`gig_map_io.helpers.panels.compose_panels` places the PDFs that several
plotting methods wrote onto one page as lettered panels, laid out left to right
in a grid of a given number of columns and wrapping into rows. Each panel is
scaled to its cell's width (optionally spanning several columns) and, if it
would be too tall, to a height cap, so a tall narrow panel does not stretch its
row.

A plotly figure is drawn for the screen, and shrinking its PDF into a 55 mm
cell leaves the text unreadable. So when the `.json` that `save_image` wrote
sits beside a panel's PDF, the panel is drawn again for print: on a canvas
larger than its cell by the ratio of the figure's font size to `font_pt`
(default 7), then scaled into the cell, so the text lands at `font_pt`. The
data region keeps the shape it had on screen, and the panel is as tall as that
region plus its margins (and at least as tall as a legend down its right side
needs), so a narrow cell does not flatten the plot. A y axis is never drawn
shorter than its title, and scatter markers shrink with the square root of
the data region's shrinkage. Kaleido prints a figure inside a margin and
shrinks it to fit, so the page is cropped back to the canvas, and the white
plotly leaves above and below the plot is then cut back to what it draws: by
the same amount for every panel hung from the top of a row, so they stay
level, and never into the corner the panel's letter covers. A panel may carry its own
`font_pt`, `height_mm` to override the height, `aspect` to give its data
region that height over width (measured from a trial render, since margins
grow to fit legends and long titles), `plot_height_mm` to give its data
region that height, measured the same way, and `"legend": false` to drop
its legend where another panel's already names the same traces. A cell may
hold `{"stack": [...], "span": n}` instead of one panel: its panels drawn one
above another at the cell's width and lettered in turn, so that one tall
panel can run beside several shorter ones. A cell carrying
`"align": "bottom"` sits on the bottom of its row, so that panels of
different heights share a baseline. A PDF with no
specification beside it, such as a matplotlib figure drawn in inches, is placed
as it is. Either way the content stays vector.

```python
from gig_map_io.helpers.panels import compose_panels

compose_panels(
    {
        "width_mm": 170,
        "columns": 3,
        "max_panel_height_mm": 60,
        "panels": [
            {"pdf": "analysis/pangenome_database/rarefaction_curve/figure.pdf"},
            {"pdf": "analysis/combined_studies/gvhd_volcano/figure.pdf", "span": 2},
        ],
    },
    root="path/to/analysis/repo",
    output="figure.pdf",
)
```

## Figure style

Every plotting method draws with the template and colors in
`gig_map_io.helpers.style`, so that figures from different methods read as one
set. `TEMPLATE` (a light grid) and `SIMPLE_TEMPLATE` (axis lines only, for
heatmaps and trees) layer the shared fonts and layout over plotly's own
templates. `organism_order` lists organisms alphabetically by display name, which is the
order every figure uses, `organism_colors` gives every organism a fixed color
by name, and
`group_colors` colors the levels of a sample group in the order the study
declares them, with the first level of a two-level group -- the case-like one
-- in the warm color. `save_image` exports PNGs at twice the layout size.

## Reproducibility

Anything that subsamples takes a `random_state` and defaults to a fixed seed,
so re-running a figure reproduces it. Note that t-SNE and Leiden are both
sensitive to the order of rows and columns in the input, so a study definition
that lists its organisms in a stable order matters for more than tidiness.

Plotly's static image export renders text through a browser, so PNG and PDF
output differs slightly between machines with different font stacks even when
the underlying figure is identical, and PDFs carry a creation timestamp so they
differ on every run regardless. The JSON that `save_image` writes alongside them
is the exact figure specification: compare that when you need to know whether a
figure really changed.

## License

See the LICENSE file for details.
