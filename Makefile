CC ?= cc
CFLAGS := -O3 -std=c11 -fPIC -ffp-contract=off -Wall -Wextra
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export VECLIB_MAXIMUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

.PHONY: all check external reference train demo figures
all: model_size/sketch/raster.so model_size/paired/shapes.so

%.so: %.c
	$(CC) $(CFLAGS) -shared $< -o $@ -lm

check: all
	$(PYTHON) -m model_size.evaluate --check --single

external: all
	$(PYTHON) -m model_size.evaluate --check --extra

reference: external
	$(PYTHON) -m model_size.verification.reference
	$(PYTHON) -m model_size.verification.check

train: all model_size/paired/loss.so
	$(PYTHON) -m model_size.evaluate --training-data
	$(PYTHON) -m model_size.sketch.train .work/mnist .work/sketch.bin
	$(PYTHON) -m model_size.paired.train .work/mnist .work/paired.bin
	cmp .work/sketch.bin model_size/sketch/model.bin
	cmp .work/paired.bin model_size/paired/model.bin

demo: all
	$(PYTHON) -m demo.prepare
	PYTHON="$(PYTHON)" node demo/render.mjs

figures: all
	$(PYTHON) -m demo.figures
