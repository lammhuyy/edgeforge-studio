PYTEST ?= $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)

.PHONY: contracts-check setup-envs setup-datasets
contracts-check:
	$(PYTEST) -v contracts/tools/test_contracts.py contracts/tools/test_validator_self.py

setup-envs:
	bash packages/core/scripts/setup_venvs.sh

setup-datasets:
	bash packages/core/scripts/setup_venvs.sh --datasets-only
