# vctoxbench

**Do virtual cells help prioritise chemicals for toxicity testing when molecular structure is already known?**

[Figure 1](results/_paper/Figure1.png) · [Quick start](#quick-start) · [Reproduce the study](REPRODUCE.md) · [Cite this software](CITATION.cff)

We compare structure-based QSAR with the same models augmented by predicted or measured transcriptional responses. All three approaches are evaluated on the same held-out chemicals within each task.

<p align="center">
  <a href="results/_paper/Figure1.png"><img width="830" src="results/_paper/Figure1.png" alt="Acetaminophen exemplifies the two cell screens, assay coverage, comparison of RNA sources and chemical selection at a fixed testing budget."></a>
</p>

**Figure 1. From exposure to chemical selection.** The example follows acetaminophen through the HepaRG and MCF-7 screens to a ranked list for follow-up testing. [Artwork credit](#artwork)

## Benchmark

| | Scope |
|---|---|
| Exposure settings | HepaRG at 24 h and MCF-7 at 6 h |
| Endpoints | LDH release, Ames mutagenicity, ARE activation, mitochondrial membrane potential loss, AhR activation and ERα activation |
| Response models | 13 families evaluated, eight with matching genes, concentrations and settings |
| Validation | Five outer scaffold folds and four inner folds, with comparisons paired within tasks |
| Decisions | Discrimination, adaptation, resolution of close chemical ranks, pathway recovery and screening yield |

## Quick start

Linux and Python 3.11 are sufficient for the CPU tests. The example uses invented ranks and labels. It runs the same shortlist function used in the study without downloading any experimental records.

~~~bash
make setup
make test
make example
~~~

With the study's **Online Resource 4** available locally, run the primary analysis from held-out predictions.

~~~bash
make prepare ARCHIVE=/path/to/ESM_4.zip
make reproduce
~~~

The first command checks every source and input against the manifest for this edition. The second verifies the 12 task-level comparisons, adjusted probabilities and confidence limits. No GPU is needed. [Reproduction instructions](REPRODUCE.md) cover additional analyses, figures, the workbook and refitting.

## Where to start reading the code

| Question | Entry points |
|---|---|
| How were chemicals and models compared? | [Protocol](study/benchmark/src/protocol.json) · [Primary comparison](study/benchmark/run.py) · [Model selection](study/figure2/) |
| What changes after adaptation? | [Adaptation](study/benchmark/src/adapt.py) · [Direct readouts](study/panels/direct/) · [Training records](study/benchmark/verify_training.py) |
| Can RNA separate chemicals with similar QSAR scores? | [Ranking](study/panels/ranking/rerank.py) · [Culture comparisons](study/panels/ranking/culture_orders.py) |
| Are pathway responses preserved? | [Biological analyses](study/panels/biology/) · [Exchange control](study/audit_exchange.py) |
| Which chemicals get tested? | [Allocation and selection](study/panels/ranking/sampling.py) · [Sensitivity to budget](study/panels/ranking/budget.py) |

## Citation

Chanhee Lee and Jae Yong Ryu, School of Systems Biomedical Science, Soongsil University. Please identify the Git commit used in any reproduction. The [citation file](CITATION.cff) provides the software record.

## Artwork

The culture plates in Figure 1 are by Ryan Kissinger, NIAID Visual & Medical Arts, [NIH BioArt Source, BIOART-000838](https://bioart.niaid.nih.gov/bioart/838), public domain. OpenAI Codex assisted with plotting code. Figure 1 is the image embedded in the manuscript.
