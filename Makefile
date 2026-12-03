# SPDX-License-Identifier: Apache-2.0
# Thin convenience wrapper over CMake + CTest (labels: cpp, rtl-lint, rtl-sim, rtl-formal, rtl-qor).

BUILD_DIR ?= build/dev
CMAKE_FLAGS ?= -G Ninja -DPENZAI_SANITIZERS=ON -DPENZAI_WITH_VERILATOR=ON
BOARD ?= ubuntu@192.168.1.50

.PHONY: help configure build test test-plugin regmap regmap-check rtl-lint rtl-sim rtl-formal rtl-qor kr260-deploy kr260-deploy-all kr260-smoke clean

help:
	@echo "Penzai v2 targets:"
	@echo "  make test              Build & run C++20 + Verilator ASIC/bridge co-sim tests (ASan+UBSan)"
	@echo "  make test-plugin       Build stock llama.cpp ggml + libggml-penzai and run test_ggml_plugin"
	@echo "  make regmap            Regenerate engine_regs.{hpp,vh}, address map, and Flash LUTs"
	@echo "  make rtl-lint          Run regmap check, source closure, engine & ASIC bridge Verilator lint"
	@echo "  make rtl-sim           Run all FPGA Verilator unit & integration simulations in parallel"
	@echo "  make rtl-formal        Run all SymbiYosys formal proofs in parallel"
	@echo "  make rtl-qor           Run Yosys synthesis QoR checks in parallel"
	@echo "  make kr260-deploy      Cross-compile Penzai v2 on host (~3s) and rsync to $(BOARD)"
	@echo "  make kr260-deploy-all  Cross-compile stock llama.cpp v1.1.0 + Penzai v2 and rsync to $(BOARD)"
	@echo "  make kr260-smoke       Run live KR260 HIL smoke test (penzai_bench + llama-server HTTP)"
	@echo "  make clean             Remove local build/ directory"

configure:
	cmake -B $(BUILD_DIR) $(CMAKE_FLAGS)

build: configure
	cmake --build $(BUILD_DIR) -j

test: build
	ctest --test-dir $(BUILD_DIR) -L cpp --output-on-failure -j

test-plugin:
	@test -n "$(LLAMA_CPP_SRC)" || { echo "Set LLAMA_CPP_SRC=/path/to/llama.cpp (stock v1.1.0+)" >&2; exit 2; }
	cmake -S "$(LLAMA_CPP_SRC)" -B build/ggml-host -G Ninja \
		-DCMAKE_BUILD_TYPE=Release \
		-DBUILD_SHARED_LIBS=ON \
		-DGGML_BACKEND_DL=ON \
		-DGGML_CPU=ON \
		-DGGML_BLAS=OFF \
		-DGGML_METAL=OFF \
		-DGGML_ACCELERATE=OFF \
		-DGGML_OPENMP=OFF \
		-DGGML_NATIVE=OFF \
		-DLLAMA_BUILD_TESTS=OFF \
		-DLLAMA_BUILD_EXAMPLES=OFF \
		-DLLAMA_BUILD_SERVER=OFF \
		-DLLAMA_BUILD_TOOLS=OFF
	cmake --build build/ggml-host --target ggml ggml-base -j
	cmake -B build/plugin $(CMAKE_FLAGS) \
		-DPENZAI_WITH_GGML=ON \
		-DPENZAI_LLAMA_SRC_DIR="$(LLAMA_CPP_SRC)" \
		-DPENZAI_GGML_LIB_DIR="$(CURDIR)/build/ggml-host/bin"
	cmake --build build/plugin --target ggml-penzai test_ggml_plugin -j
	ctest --test-dir build/plugin -R test_ggml_plugin --output-on-failure

regmap:
	python3 fpga/scripts/gen_rtl_tables.py

regmap-check:
	python3 fpga/scripts/gen_rtl_tables.py --check

rtl-lint: configure
	ctest --test-dir $(BUILD_DIR) -L rtl-lint --output-on-failure -j

rtl-sim: configure
	ctest --test-dir $(BUILD_DIR) -L rtl-sim --output-on-failure -j

rtl-formal: configure
	ctest --test-dir $(BUILD_DIR) -L rtl-formal --output-on-failure -j

rtl-qor: configure
	ctest --test-dir $(BUILD_DIR) -L rtl-qor --output-on-failure -j

kr260-deploy:
	BOARD=$(BOARD) ./scripts/build-kr260.sh --penzai-only --deploy

kr260-deploy-all:
	BOARD=$(BOARD) ./scripts/build-kr260.sh --deploy

kr260-smoke:
	BOARD=$(BOARD) ./scripts/kr260-smoke.sh

clean:
	rm -rf build
