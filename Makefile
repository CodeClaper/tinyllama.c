SUBDIRS := src test

NAME    := $(notdir $(CURDIR))
VERSION ?= $(shell git describe --tags --always 2>/dev/null || echo 0.0.0)
ARCHIVE := $(NAME)-$(VERSION).tar.gz

.PHONY: all archive check clean

all:
	$(foreach dir, $(SUBDIRS), $(MAKE) -C $(dir);)

archive:
	@git status --porcelain --untracked-files=no | grep -q . && \
		echo "warning: uncommitted changes are not included; commit them first" >&2 || true
	@git archive --format=tar.gz --prefix=$(NAME)/ -o $(ARCHIVE) HEAD
	@echo "  ARCH $(ARCHIVE)"
	@echo "  Deploy: scp $(ARCHIVE) user@host:/opt/ && tar xzf $(ARCHIVE) && make -C $(NAME)"

check:
	@$(MAKE) -C test check
	@$(MAKE) check-pytest

check-pytest:
	python3 -m pytest test/py -m "not models and not gpu" -v

check-models:
	MODEL_ROOT=$(MODEL_ROOT) python3 -m pytest test/py -m models -v

check-gpu:
	MODEL_ROOT=$(MODEL_ROOT) python3 -m pytest test/py -m gpu -v

clean:
	$(foreach dir, $(SUBDIRS), $(MAKE) -C $(dir) clean;)

