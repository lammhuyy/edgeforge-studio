PYTEST ?= $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)

.PHONY: contracts-check
contracts-check:
	$(PYTEST) -v contracts/tools/test_contracts.py contracts/tools/test_validator_self.py
