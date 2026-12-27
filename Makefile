# SPDX-License-Identifier: Apache-2.0
BUILD_DIR ?= build/dev
JOBS ?= 3
SANITIZERS ?= OFF
.PHONY: configure build test lint sim formal synth regmap bundle deploy smoke

build: configure
	cmake --build "$(BUILD_DIR)" -j $(JOBS)

configure:
	cmake -S . -B "$(BUILD_DIR)" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPENZAI_SANITIZERS=$(SANITIZERS)

test: build
	ctest --test-dir "$(BUILD_DIR)" -L '^host$$' --no-tests=error --output-on-failure

lint sim formal synth: configure
	ctest --test-dir "$(BUILD_DIR)" -L '^$@$$' --no-tests=error --output-on-failure -j $(JOBS)

regmap:
	python3 fpga/scripts/gen_rtl_tables.py

bundle:
	./scripts/build-kr260.sh

deploy:
	./scripts/build-kr260.sh --deploy

smoke:
	./scripts/kr260-smoke.sh
