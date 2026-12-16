# Reproducing the benchmark

## Start with one environment

Use Linux, GNU Make and CPython 3.11. The [analysis environment](study/benchmark/env/analysis.txt) pins the versions used for CPU evaluation. If Python is outside your search path, pass its full path to the setup command.

~~~bash
make setup PYTHON=python3.11
make check
make test
make example
~~~

The ten tests cover equal weighting across tasks, incomplete task sets, integer allocation across folds, the reranking window, scaffold multiplicities in pair resampling and checks on input integrity. In the synthetic example, two of four assay slots are fixed. Only four candidates compete for the last two slots. A highly ranked chemical outside that window cannot displace them.

## Verified snapshot

The CPU badge reports a recorded run on 16 December 2026 using Linux and CPython 3.11.15. All ten [tests](tests/) passed on [the study code at 356b169](https://github.com/Chan-Hee/vctoxbench/tree/356b169b5b70bca63be122dc1a332a3c4872a772). Re-run them locally with <code>make test</code>.

| Check | Input | Verified result |
|---|---|---|
| Integrity and scoring | Checkout and synthetic cases | 10 tests passed |
| Primary comparisons | Online Resource 4 | 12 paired tests matched, including adjusted probabilities and confidence limits |
| Statistical tables | Archived predictions and observations | 74 recalculated files matched by SHA-256 |
| Figure sources | Online Resources 3 and 4 | 209 tables checked across 47 figures |

The [study manifest](MANIFEST.sha256) identifies the code and configuration files used for this record. Changes to documentation and citation metadata do not affect the manifest.

## Match code to inputs

Use the copy of Online Resource 4 distributed with this manuscript. Access to the study archive is separate from access to the repository. The archive contains experimental records and unpublished manuscript sources. Keep it outside Git.

~~~bash
make prepare ARCHIVE="/path/to/ESM_4.zip"
make reproduce
make audits
make estimates JOBS=4
~~~

* **prepare** reads [RESOURCE.sha256](RESOURCE.sha256), which pins the digest of the manifest inside the archive. It verifies each of the 6,191 files and materialises a local workspace under <code>.work/Toxicology/</code>. The 379 files in [MANIFEST.sha256](MANIFEST.sha256) come from this checkout and must match their archived counterparts byte for byte. This includes the analysis and plotting code, protocol settings and environment files. The exporter containing the full supplementary file description and correspondence details stays in the archive.
* **reproduce** checks saved predictions and model choices, then verifies the 12 primary tests. The comparison using eight matched families is an additional analysis with a separate selection rule.
* **audits** checks the reference, adaptation, transfer, culture, calibration, selection, screening and pathway controls. For the optional panel-level source check, run the command below.
* **estimates** recalculates 74 numerical tables in 17 groups from the archived observations and predictions. The run record is <code>.work/estimates/verified.json</code>. Each group can also be run separately with [estimates.py](study/estimates.py).

~~~bash
.venv/bin/python .work/Toxicology/audit.py --sources /path/to/ESM_3.zip
.venv/bin/python .work/Toxicology/estimates.py --only ranking --output .work/ranking
~~~

Use a new absolute directory for repeated runs, passing the same <code>WORK=/path/to/new-run</code> to each make command starting with <code>prepare</code>. Existing study folders are protected against replacement. Keep Python assertions enabled.

## Figures and workbook

Figure generation uses a separate [Python 3.10 environment](study/benchmark/env/figures.txt). EPS export requires Linux libraries for Cairo, Poppler GLib and GObject. Online Resource 4 includes the fonts, illustration assets, figure legends and the file mapping for each panel and table.

~~~bash
make setup-figures FIG_PYTHON=python3.10
make figures
make workbook
~~~

The figure directory is <code>.work/graphics/edition/</code>. It includes six main figures, 41 supplementary figures and a source-data archive of 209 tables. The workbook is <code>.work/workbook/final/ESM_2.xlsx</code>. For the document workflow, see <code>.work/Toxicology/README.md</code>.

## Scope

Recomputing statistics from held-out scores conditions on the fitted models. Full refitting has separate requirements for raw counts, model checkpoints, hardware and software. The archive describes them in <code>benchmark/UPSTREAM.md</code>, alongside the [reconstruction code](study/benchmark/reconstruct.py). The primary expression screens are [GSE284321](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284321) and [GSE272548](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE272548). Follow the terms of the respective data and model providers.
