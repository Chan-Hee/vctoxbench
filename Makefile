PYTHON ?= python3.11
FIG_PYTHON ?= python3.10
PY ?= $(CURDIR)/.venv/bin/python
RUN_PY = $(if $(wildcard $(PY)),$(PY),$(PYTHON))
FIG_PY ?= $(CURDIR)/.venv-figures/bin/python
WORK ?= $(CURDIR)/.work
ARCHIVE ?=
JOBS ?= 4
DATA := $(WORK)/Toxicology
export PYTHONDONTWRITEBYTECODE = 1
export PYTHONHASHSEED = 0
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export NUMEXPR_NUM_THREADS = 1
export NUMBA_NUM_THREADS = 4
export NUMBA_CACHE_DIR = $(WORK)/cache/numba
export MPLCONFIGDIR = $(WORK)/cache/matplotlib
.DEFAULT_GOAL := check
.PHONY: check setup test example prepare verify reproduce audits estimates setup-figures figures workbook

check:
	"$(RUN_PY)" -I tools/workspace.py

setup:
	"$(PYTHON)" -m venv .venv
	"$(PY)" -m pip install -r study/benchmark/env/analysis.txt
	"$(PY)" -m pip check

test: check
	"$(PY)" -B -m unittest discover -s tests -v

example:
	"$(PY)" -B tools/screening_example.py

prepare: check
	@test -n "$(ARCHIVE)" || { echo 'Set ARCHIVE to the path of VCtoxBench_inputs.zip' >&2; exit 2; }
	"$(RUN_PY)" -I tools/workspace.py --archive "$(ARCHIVE)" --out "$(DATA)"

verify: check
	@test -f "$(DATA)/SHA256SUMS" || { echo 'Run make prepare ARCHIVE=/path/to/VCtoxBench_inputs.zip first' >&2; exit 2; }
	"$(RUN_PY)" -I tools/workspace.py --verify "$(DATA)"
	cd "$(DATA)" && "$(RUN_PY)" -I replay.py check

reproduce: verify
	cd "$(DATA)" && "$(PY)" -B audit.py
	cd "$(DATA)" && "$(PY)" -B benchmark/run.py primary

audits: verify
	cd "$(DATA)" && for script in audit_*.py; do "$(PY)" -B "$$script" || exit 1; done

estimates: verify
	cd "$(DATA)" && "$(PY)" -B estimates.py -j "$(JOBS)" --output "$(WORK)/estimates"

setup-figures:
	"$(FIG_PYTHON)" -m venv .venv-figures
	"$(FIG_PY)" -m pip install -r study/benchmark/env/figures.txt
	"$(FIG_PY)" -m pip check

figures: verify
	cd "$(DATA)" && "$(FIG_PY)" -B replay.py figures --output "$(WORK)/graphics"

workbook: verify
	cd "$(DATA)" && "$(FIG_PY)" -B replay.py workbook --output "$(WORK)/workbook"

.PHONY: scores check-scores check-plots
SCORES ?=
scores check-scores:
	@test -n "$(SCORES)" || { echo 'Set SCORES to the path of VCtoxBench_scores_v1.0.zip' >&2; exit 2; }
	"$(PY)" -B tools/scores.py "$(SCORES)" $(if $(filter check-scores,$@),--quick,)

check-plots: verify
	PYTHONPATH="$(DATA)/figure2" "$(FIG_PY)" -B paper/checks/verify_rows.py 2
	PYTHONPATH="$(DATA)/panels" "$(FIG_PY)" -B paper/checks/verify_rows.py 4
	PYTHONPATH="$(DATA)/panels" "$(FIG_PY)" -B paper/checks/check_labels.py
	"$(PY)" -B paper/checks/check_reversals.py "$(DATA)/panels/ranking/results"
