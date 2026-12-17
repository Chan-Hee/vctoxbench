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

## Study data

The two primary screens are [HepaRG, 24 h](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284321) and [MCF-7, 6 h](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE272548). We checked pathway rankings in a [second HepaRG study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE296254) and examined MCF-7 exposure conditions in [GSE162855](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162855) and [GSE249377](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE249377).

Scaffold assignments, held-out predictions and figure data are available from the corresponding author, Jae Yong Ryu, on reasonable request. Please specify the analysis or figure and panel. For the primary comparison, request predictions for the two-candidate selection rule. The eight-family analysis uses a different selection rule.

### Article results

For the analyses in the article, request **VCtoxBench_data.zip** from the corresponding author. This smaller package contains the scores and panel tables. Keep it outside the checkout. Use the analysis environment above.

~~~bash
make check-scores SCORES=/path/to/VCtoxBench_data.zip
make scores SCORES=/path/to/VCtoxBench_data.zip
~~~

The first command checks the package digest, matches the [score scripts](paper/scores/) to the archived code, verifies 114 files for 24 figures and runs the [article checks](paper/checks/). The second also recomputes the supplementary analyses in [additional](paper/scores/additional/) and [revision](paper/scores/revision/). Each command uses a temporary directory. To retain the 60 fold selections for Table S6A and the validation and test gains for Fig. 2, use a new output directory.

~~~bash
.venv/bin/python -B tools/scores.py /path/to/VCtoxBench_data.zip --quick --output .work/selections
~~~

### Replaying the full analysis

The authors hold the full computational archive separately. The following commands require an authorised copy that matches [RESOURCE.sha256](RESOURCE.sha256). For an individual result, request the relevant table or predictions instead. Keep the archive outside Git. Request **VCtoxBench_inputs.zip** for the commit cited in the paper. Earlier packages have different manifests. This version preserves the final NCATS property in each SDF record, computes within-fold differences before dividing midranks by fold size, and includes the updated ensemble comparisons and plots.

~~~bash
make prepare ARCHIVE="/path/to/VCtoxBench_inputs.zip"
make reproduce
make audits
make estimates JOBS=4
~~~

* **prepare** verifies the archive against [RESOURCE.sha256](RESOURCE.sha256) and checks all 6,191 files. The 379 code and configuration files in [MANIFEST.sha256](MANIFEST.sha256) must match the archived versions byte for byte.
* **reproduce** checks saved predictions and model choices and verifies the 12 primary tests.
* **audits** checks adaptation, culture, calibration, ranking, screening and pathway analyses.
* **estimates** recalculates 74 tables in 17 groups. It records results in <code>.work/estimates/verified.json</code>. To reproduce a single analysis, use [estimates.py](study/estimates.py).

~~~bash
.venv/bin/python .work/Toxicology/estimates.py --only ranking --output .work/ranking
~~~

For a new run pass a fresh absolute path as <code>WORK=/path/to/new-run</code> to each make command, starting with <code>prepare</code>. Keep Python assertions enabled.

### Figures and tables

The archived plotting scripts generate a wider set of analyses than the article reports. They use the original archive numbering. For a figure data request, use the numbering in the article and its supplement. Older filenames in script messages refer to internal archive names.

Generating figures uses a separate [Python 3.10 environment](study/benchmark/env/figures.txt) and the graphics assets in the full archive. EPS export requires Cairo, Poppler GLib and GObject.

~~~bash
make setup-figures FIG_PYTHON=python3.10
make figures
make check-plots
make workbook
~~~

Outputs are written under <code>.work/graphics/edition/</code> and <code>.work/workbook/final/</code>.

The full render includes all 47 graphics. To export only the figures in the paper with their published numbering, use the [export script](tools/export_plates.py) in a separate environment with PyMuPDF 1.28.2. It verifies that renumbering preserves the rendered images and text. The optional workbook uses the full archive numbering. For the article's tables use the score package above.

~~~bash
python -B tools/export_plates.py .work/graphics/edition paper-figures
~~~

### Scope of reproduction

Recalculating statistics from held-out scores conditions on the fitted models. Refitting requires raw counts, model checkpoints and the software and hardware described in the archive’s <code>benchmark/UPSTREAM.md</code>. See the [reconstruction code](study/benchmark/reconstruct.py) and the terms of the respective data and model providers.

## Verified snapshot

The CPU badge records a run on Linux with CPython 3.11.15 on 17 December 2026. All ten [tests](tests/) passed for this [study manifest](MANIFEST.sha256). Re-run them locally with <code>make test</code>.

| Check | Input | Verified result |
|---|---|---|
| Integrity and scoring | Checkout and synthetic cases | 10 tests passed |
| Primary comparisons | Frozen study archive | 12 paired tests matched, including adjusted probabilities and confidence limits |
| Statistical tables | Archived predictions and observations | 74 recalculated files matched by SHA-256 |
| Figure sources | Full analysis archive | 209 source tables checked, including exploratory panels |

The [study manifest](MANIFEST.sha256) identifies the code and configuration files used for this record. Changes to documentation and citation metadata do not affect the manifest.
