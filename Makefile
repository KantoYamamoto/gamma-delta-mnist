CC ?= cc
CFLAGS := -O3 -std=c11 -fPIC -ffp-contract=off -Wall -Wextra
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export VECLIB_MAXIMUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

.PHONY: all check external reference train demo figures
all: sketch/raster.so paired/shapes.so

%.so: %.c
	$(CC) $(CFLAGS) -shared $< -o $@ -lm

check: all
	$(PYTHON) evaluate.py --check --single

external: all
	$(PYTHON) evaluate.py --check --extra

reference: external
	$(PYTHON) verification/reference.py
	$(PYTHON) verification/check.py

train: all paired/loss.so
	$(PYTHON) evaluate.py --training-data
	$(PYTHON) -m sketch.train .work/mnist .work/sketch.bin
	$(PYTHON) -m paired.train .work/mnist .work/paired.bin
	cmp .work/sketch.bin sketch/model.bin
	cmp .work/paired.bin paired/model.bin

demo: all
	$(PYTHON) -m demo.prepare
	PYTHON="$(PYTHON)" node demo/render.mjs

figures: all
	$(PYTHON) -m demo.figures
