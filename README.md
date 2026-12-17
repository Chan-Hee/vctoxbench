# vctoxbench

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?logo=opensourceinitiative&logoColor=white)](LICENSE) [![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](study/benchmark/env/analysis.txt) [![CPU tests: 10 of 10 verified](https://img.shields.io/badge/CPU%20tests-10%2F10-23856B.svg?logo=linux&logoColor=white)](REPRODUCE.md#verified-snapshot) [![Cite this software](https://img.shields.io/badge/Cite-CFF-65589F.svg?logo=github&logoColor=white)](CITATION.cff)

**Virtual cell predictions of HepaRG and MCF-7 responses add little to structure-based QSAR across six toxicological endpoints**

Chanhee Lee and Jae Yong Ryu · Soongsil University

Can virtual cells distinguish chemicals that receive similar QSAR scores? We evaluated **13 model families** and compared **eight** on a common set of genes and exposure conditions. When QSAR ranked active and inactive chemicals side by side, measured expression separated them more reliably than predicted expression did.

## Quick start

Run the tests and a small screening example on Linux with Python 3.11. It uses synthetic data and runs on a CPU.

~~~bash
git clone https://github.com/Chan-Hee/vctoxbench.git
cd vctoxbench
make setup
make test
make example
~~~

[Reproduction guide](REPRODUCE.md) · [Analysis code](#analysis-code) · [Data sources](#data-sources) · [Citation](#citation)

To check the paper from held-out predictions, use the [score replay](REPRODUCE.md#article-results) with the companion data package. The [figure exporter](tools/export_plates.py) maps the full graphics archive to the six main and 18 supplementary figures.

## Study design

<p align="center">
  <a href="results/_paper/Figure1.png"><img width="720" src="results/_paper/Figure1.png" alt="Acetaminophen illustrates the two expression screens, assay coverage, validation on held-out scaffolds and selection for follow-up testing."></a>
</p>

**Figure 1. From exposure to chemical selection.** The example follows acetaminophen from the HepaRG and MCF-7 screens to a ranked list for follow-up testing.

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

The [reproduction guide](REPRODUCE.md#study-data) links the other expression studies and explains how to request scaffold assignments, held-out predictions or data for a specific figure.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software and include the Git commit used for your analysis.

[MIT license](LICENSE) · [Credits and third-party terms](NOTICE.md)
