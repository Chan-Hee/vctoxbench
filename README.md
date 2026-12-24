# VCtoxBench

**Do virtual cell predictions improve structure-based QSAR?**

[Chanhee Lee](https://orcid.org/0000-0001-9643-7159) and [Jae Yong Ryu](https://orcid.org/0000-0003-0603-1599) · Soongsil University

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25588701.svg)](https://doi.org/10.5281/zenodo.25588701)
[![Data release 1.0](https://img.shields.io/badge/Data-v1.0-087F8C.svg?logo=github&logoColor=white)](https://github.com/Chan-Hee/vctoxbench/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](study/benchmark/env/analysis.txt)
[![CPU tests: 10 of 10 verified](https://img.shields.io/badge/CPU%20tests-10%2F10-23856B.svg?logo=linux&logoColor=white)](REPRODUCE.md#verified-snapshot)
[![Cite this software](https://img.shields.io/badge/Cite-CFF-65589F.svg?logo=github&logoColor=white)](CITATION.cff)

[**Download data**](#download-the-data) · [Run the benchmark](#quick-start) · [Analysis code](#analysis-code) · [Data sources](#data-sources) · [Cite](#citation)

We evaluated **13 model families** across **six assays** in HepaRG and MCF-7 cells. Eight families shared a common set of genes and exposure conditions. In pairs that QSAR ranked consecutively, measured expression helped distinguish active from inactive chemicals more often than predicted expression did.

<p align="center">
  <a href="results/_paper/Figure1.png"><img width="720" src="results/_paper/Figure1.png" alt="Acetaminophen illustrates the two expression screens, assay coverage, validation on held-out scaffolds and selection for follow-up testing."></a>
</p>

**Figure 1. From exposure to chemical selection.** The example follows acetaminophen from the HepaRG and MCF-7 screens to a ranked list for follow-up testing.

## Download the data

[**VCtoxBench data, version 1.0**](https://github.com/Chan-Hee/vctoxbench/releases/tag/v1.0.0) covers 1,839 chemicals and 11,097 held-out chemical–task pairs. Choose a file based on your question.

| Goal | Download | Size |
|---|---|---:|
| Recalculate the 12 primary comparisons or other score-level analyses | [Scores and standalone scripts](https://github.com/Chan-Hee/vctoxbench/releases/download/v1.0.0/VCtoxBench_scores_v1.0.zip) | 52.9 MB |
| Inspect an individual panel or table | [Excel workbook](https://github.com/Chan-Hee/vctoxbench/releases/download/v1.0.0/VCtoxBench_source_data_v1.0.xlsx) | 17.3 MB |
| Explore intermediate results, model selections and sensitivity analyses | [Extended derived data](https://github.com/Chan-Hee/vctoxbench/releases/download/v1.0.0/VCtoxBench_derived_v1.0.zip) | 1.61 GB |

[SHA-256 checksums](https://github.com/Chan-Hee/vctoxbench/releases/download/v1.0.0/SHA256SUMS.txt) · [Release notes](https://github.com/Chan-Hee/vctoxbench/releases/tag/v1.0.0)

For a standalone analysis, extract the scores ZIP and follow its README. To use the repository instead, keep the ZIP outside the checkout and run the following command after [setup](#quick-start).

~~~bash
make scores SCORES=/path/to/VCtoxBench_scores_v1.0.zip
~~~

The [reproduction guide](REPRODUCE.md#article-results) includes a shorter check and explains which steps require the original providers’ resources. The score-level analysis runs on a CPU with no model downloads.

## Quick start

The CPU example uses synthetic data. Run it on Linux with Python 3.11. For exact reproduction of data version 1.0, use the [v1.0.0 software release](https://github.com/Chan-Hee/vctoxbench/tree/v1.0.0).

~~~bash
git clone https://github.com/Chan-Hee/vctoxbench.git
cd vctoxbench
make setup
make test
make example
~~~

## Analysis code

| Research question | Entry points |
|---|---|
| Does predicted RNA improve on QSAR? | [Protocol](study/benchmark/src/protocol.json) · [Primary tests](study/benchmark/run.py) · [Model selection](study/figure2/) |
| Does adaptation improve toxicity prediction? | [Adaptation](study/benchmark/src/adapt.py) · [Direct readouts](study/panels/direct/) · [Training checks](study/benchmark/verify_training.py) |
| Can RNA resolve close QSAR rankings? | [Chemical ranking](study/panels/ranking/rerank.py) · [Culture comparisons](study/panels/ranking/culture_orders.py) |
| Do models recover pathway responses for individual chemicals? | [Pathway analyses](study/panels/biology/) · [Profile exchange](study/audit_exchange.py) |
| Which chemicals are selected at a fixed testing budget? | [Selection](study/panels/ranking/sampling.py) · [Budget sensitivity](study/panels/ranking/budget.py) |

## Data sources

| Cell system | Exposure | Expression screen |
|---|---|---|
| HepaRG | 24 h | [GSE284321](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284321) |
| MCF-7 | 6 h | [GSE272548](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE272548) |

We evaluated LDH release, bacterial mutagenicity (Ames), antioxidant response element activation, mitochondrial membrane potential loss, and activation of the aryl hydrocarbon and oestrogen receptors (AhR and ERα). Each assay and exposure setting defines one task. Chemicals were grouped by scaffold for five outer test folds and four inner validation folds.

See [Study data](REPRODUCE.md#study-data) for the other expression screens and the sources of the assay calls and imaging features.

## Citation

For the dataset, cite Lee C and Ryu JY (2026). [VCtoxBench: held-out predictions and statistical analyses for six bioactivity assays in HepaRG and MCF-7 cells](https://doi.org/10.5281/zenodo.25588701). Zenodo, version 1.0. DOI [`10.5281/zenodo.25588701`](https://doi.org/10.5281/zenodo.25588701). Original data contributions are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Use [CITATION.cff](CITATION.cff) to cite the software and include the Git commit used for your analysis.

[MIT license](LICENSE) · [Credits and third-party terms](NOTICE.md)
