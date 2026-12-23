# Regenerate every table and figure from tracked experiment outputs.
#   make            tables and figures
#   make test       run the test suite

MODULES := dataset_characterization detector_validation baseline_comparison \
           quantification multi_model yagis_reproduction organic_validation \
           tables summary_artifacts

all: artifacts

artifacts:
	@for m in $(MODULES); do python3 -m leakaudit.reporting.$$m || exit 1; done

test:
	python3 -m pytest -q

.PHONY: all artifacts test
