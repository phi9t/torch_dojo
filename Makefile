PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
UV ?= uv
EVAL_SCRIPTS := $(sort $(wildcard dojo/*_eval.py))
EVAL_TARGETS := $(addprefix check-ref/,$(notdir $(EVAL_SCRIPTS)))

.PHONY: install install-cpu eval test $(EVAL_TARGETS)

install:
	$(UV) sync --locked --extra tui

# Select CPU wheels while keeping the versions selected by the project lock.
install-cpu:
	$(UV) venv --allow-existing .venv
	$(UV) export --locked --extra tui --no-dev --no-hashes --no-emit-project -o .venv/dojo-constraints.txt > /dev/null
	$(UV) pip install --python .venv/bin/python --torch-backend cpu -c .venv/dojo-constraints.txt -e '.[tui]'

eval: $(EVAL_TARGETS)

$(EVAL_TARGETS):
	@PYTHONPATH=. $(PYTHON) dojo/$(@F)

test:
	$(PYTHON) -m unittest discover -s tests -v
