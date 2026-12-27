cmake_minimum_required(VERSION 3.22)
project(penzai VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(PENZAI_SANITIZERS "Enable ASan + UBSan on tests and runtime" ON)
option(PENZAI_WITH_VERILATOR "Compile live GF180 Profile 2 Rev 3 RTL via Verilator" ON)
option(PENZAI_WITH_GGML "Build zero-patch libggml-penzai plugin" OFF)
option(PENZAI_BUILD_TESTS "Build unit and co-simulation tests" ON)

set(PENZAI_WAFERSPACE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../penzai-silicon"
    CACHE PATH "Path to penzai-silicon for Shohin RTL")
set(PENZAI_LLAMA_SRC_DIR "" CACHE PATH "Path to stock upstream llama.cpp v1.1.0+ source tree")
set(PENZAI_GGML_INCLUDE_DIR "" CACHE PATH "Path to upstream llama.cpp ggml/include directory")
set(PENZAI_GGML_SRC_DIR "" CACHE PATH "Path to upstream llama.cpp ggml/src directory (for ggml-backend-impl.h)")
set(PENZAI_GGML_LIB_DIR "" CACHE PATH "Path to compiled llama.cpp shared libraries")

if(PENZAI_LLAMA_SRC_DIR)
    if(NOT PENZAI_GGML_INCLUDE_DIR)
        set(PENZAI_GGML_INCLUDE_DIR "${PENZAI_LLAMA_SRC_DIR}/ggml/include")
    endif()
    if(NOT PENZAI_GGML_SRC_DIR)
        set(PENZAI_GGML_SRC_DIR "${PENZAI_LLAMA_SRC_DIR}/ggml/src")
    endif()
endif()

# Strict Modern C++20 compiler flags for all Penzai targets.
add_library(penzai_warnings INTERFACE)
target_compile_options(penzai_warnings INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wshadow
    -Werror
    -fno-exceptions
    -fno-rtti
)

if(PENZAI_SANITIZERS)
    target_compile_options(penzai_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(penzai_warnings INTERFACE -fsanitize=address,undefined)
endif()

# ==================== Optional Verilator GF180 Profile 2 Rev 3 RTL ====================
set(PENZAI_RTL_TARGET "")
if(PENZAI_WITH_VERILATOR)
    find_program(VERILATOR_BIN verilator)
    set(SHOHIN_ACCEL_DIR "${PENZAI_WAFERSPACE_DIR}/hardware/ip/accelerator")
    if(VERILATOR_BIN AND EXISTS "${SHOHIN_ACCEL_DIR}/platform/fp32_matmul_endpoint.sv")
        execute_process(
            COMMAND "${VERILATOR_BIN}" --getenv VERILATOR_ROOT
            OUTPUT_VARIABLE VERILATOR_ROOT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE VERILATOR_ROOT_RC
        )
        if(VERILATOR_ROOT_RC EQUAL 0 AND EXISTS "${VERILATOR_ROOT}/include/verilated.cpp")
            set(RTL_SOURCES
                "${SHOHIN_ACCEL_DIR}/core/fp32_weight_unpack.sv"
                "${SHOHIN_ACCEL_DIR}/core/fp32_block_scaler.sv"
                "${SHOHIN_ACCEL_DIR}/core/fp32_matmul_engine.sv"
                "${SHOHIN_ACCEL_DIR}/core/fp32_memory_controller.sv"
                "${SHOHIN_ACCEL_DIR}/platform/link_frontend.sv"
                "${SHOHIN_ACCEL_DIR}/platform/fp32_bank_arbiter.sv"
                "${SHOHIN_ACCEL_DIR}/platform/matmul_scratchpad.sv"
                "${SHOHIN_ACCEL_DIR}/platform/fp32_matmul_endpoint.sv"
            )
            if(EXISTS "${SHOHIN_ACCEL_DIR}/core/fp32_epilogue.sv")
                list(INSERT RTL_SOURCES 2 "${SHOHIN_ACCEL_DIR}/core/fp32_epilogue.sv")
            endif()
            find_package(verilator REQUIRED HINTS "${VERILATOR_ROOT}")
            add_library(penzai_asic_rtl STATIC)
            # Verilator supplies its own headers. Keep -Werror on all project code.
            target_include_directories(penzai_asic_rtl SYSTEM INTERFACE
                "${VERILATOR_ROOT}/include" "${VERILATOR_ROOT}/include/vltstd")
            set_target_properties(penzai_asic_rtl PROPERTIES
                POSITION_INDEPENDENT_CODE ON
                CXX_VISIBILITY_PRESET hidden
                VISIBILITY_INLINES_HIDDEN ON
            )
            verilate(penzai_asic_rtl
                SOURCES ${RTL_SOURCES}
                TOP_MODULE fp32_matmul_endpoint
                PREFIX Vfp32_matmul_endpoint
                DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/verilated"
                VERILATOR_ARGS -j 0 --Wno-fatal -DBEHAVIORAL_SRAM -DSYNCHRONOUS_STATE_RESET -DMATMUL_SINGLE_LOAD_INGRESS -DFP32_PHASE_GATES
            )
            target_compile_options(penzai_asic_rtl PRIVATE -O2 -fno-exceptions -w)
            if(PENZAI_SANITIZERS)
                target_compile_options(penzai_asic_rtl PRIVATE -fsanitize=address,undefined)
            endif()
            set_source_files_properties(runtime/drivers/asic_verilator.cpp PROPERTIES
                COMPILE_OPTIONS "-frtti"
            )
            set(PENZAI_RTL_TARGET penzai_asic_rtl)
            message(STATUS "Penzai Verilator RTL enabled: ${SHOHIN_ACCEL_DIR}")
        else()
            message(WARNING "Verilator found but VERILATOR_ROOT invalid; disabling PENZAI_WITH_VERILATOR")
            set(PENZAI_WITH_VERILATOR OFF)
        endif()
    else()
        message(STATUS "Verilator or Shohin RTL not found; building without PENZAI_WITH_VERILATOR")
        set(PENZAI_WITH_VERILATOR OFF)
    endif()
endif()

# ==================== Core Runtime Library (libpenzai_runtime) ====================
set(PENZAI_RUNTIME_SOURCES
    runtime/core/packing.cpp
    runtime/core/asic_tiler.cpp
    runtime/drivers/asic_wire.cpp
    runtime/drivers/cpu_ref.cpp
    runtime/drivers/xrt_mmio.cpp
    runtime/drivers/fpga_engine_v9.cpp
    runtime/drivers/asic_kr260.cpp
    runtime/drivers/asic_verilator.cpp
)

add_library(penzai_runtime STATIC ${PENZAI_RUNTIME_SOURCES})
set_target_properties(penzai_runtime PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(penzai_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include")
target_link_libraries(penzai_runtime PRIVATE penzai_warnings)

if(UNIX AND NOT APPLE)
    target_link_libraries(penzai_runtime PUBLIC dl)
endif()

if(PENZAI_RTL_TARGET)
    target_compile_definitions(penzai_runtime PUBLIC PENZAI_WITH_VERILATOR=1)
    target_link_libraries(penzai_runtime PUBLIC ${PENZAI_RTL_TARGET})
endif()

# ==================== Zero-Patch ggml Backend Plugin (libggml-penzai) ====================
if(PENZAI_WITH_GGML AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ggml/ggml_penzai.cpp")
    if(NOT PENZAI_GGML_INCLUDE_DIR)
        message(FATAL_ERROR "PENZAI_WITH_GGML=ON requires PENZAI_GGML_INCLUDE_DIR")
    endif()
    add_library(ggml-penzai SHARED
        runtime/ggml/ggml_buffer.cpp
        runtime/ggml/ggml_penzai.cpp
    )
    set_target_properties(ggml-penzai PROPERTIES
        PREFIX "lib"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(ggml-penzai SYSTEM PRIVATE
        "${PENZAI_GGML_INCLUDE_DIR}"
        "${PENZAI_GGML_SRC_DIR}"
    )
    target_link_libraries(ggml-penzai PRIVATE penzai_runtime penzai_warnings)
    if(PENZAI_GGML_LIB_DIR)
        target_link_directories(ggml-penzai PRIVATE "${PENZAI_GGML_LIB_DIR}")
        target_link_libraries(ggml-penzai PRIVATE ggml-base)
        if(APPLE)
            target_link_options(ggml-penzai PRIVATE
                "-Wl,-exported_symbol,_ggml_backend_init"
                "-Wl,-exported_symbol,_ggml_backend_score"
            )
        else()
            target_link_options(ggml-penzai PRIVATE
                "-Wl,-rpath,$ORIGIN"
                "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/runtime/ggml/exports.map"
            )
        endif()
    elseif(APPLE)
        target_link_options(ggml-penzai PRIVATE "-undefined" "dynamic_lookup")
    endif()
endif()

# ==================== Standalone Apps (Zero llama.cpp Dependency) ====================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/project.cpp")
    add_executable(penzai_project apps/project.cpp)
    target_link_libraries(penzai_project PRIVATE penzai_runtime penzai_warnings)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/penzai_bench.cpp")
    add_executable(penzai_bench apps/penzai_bench.cpp)
    target_link_libraries(penzai_bench PRIVATE penzai_runtime penzai_warnings)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/audio_ffn.cpp")
    add_executable(audio_ffn apps/audio_ffn.cpp)
    target_link_libraries(audio_ffn PRIVATE penzai_runtime penzai_warnings)
endif()

install(PROGRAMS penzai DESTINATION bin)
install(TARGETS penzai_project penzai_bench audio_ffn RUNTIME DESTINATION bin/_penzai)
install(FILES apps/entry.py DESTINATION bin/_penzai)
install(DIRECTORY apps/cli DESTINATION bin/_penzai FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)

# ==================== Unit & Co-Simulation Tests ====================
if(PENZAI_BUILD_TESTS)
    enable_testing()

    if(TARGET audio_ffn)
        add_test(NAME audio_ffn_reuse COMMAND audio_ffn --backend cpu-ref --frames 4)
        set_tests_properties(audio_ffn_reuse PROPERTIES LABELS "cpp")
    endif()

    add_executable(test_packing tests/test_packing.cpp)
    target_link_libraries(test_packing PRIVATE penzai_runtime penzai_warnings)
    add_test(NAME test_packing COMMAND test_packing)
    set_tests_properties(test_packing PROPERTIES LABELS "cpp")

    add_executable(test_asic_wire tests/test_asic_wire.cpp)
    target_link_libraries(test_asic_wire PRIVATE penzai_runtime penzai_warnings)
    add_test(NAME test_asic_wire COMMAND test_asic_wire)
    set_tests_properties(test_asic_wire PROPERTIES LABELS "cpp")

    add_executable(test_fpga_engine_v9 tests/test_fpga_engine_v9.cpp)
    target_link_libraries(test_fpga_engine_v9 PRIVATE penzai_runtime penzai_warnings)
    add_test(NAME test_fpga_engine_v9 COMMAND test_fpga_engine_v9)
    set_tests_properties(test_fpga_engine_v9 PROPERTIES LABELS "cpp")

    if(PENZAI_RTL_TARGET AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_asic_bridge_cosim.cpp")
        add_library(penzai_bridge_rtl STATIC)
        set_target_properties(penzai_bridge_rtl PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
        )
        verilate(penzai_bridge_rtl
            SOURCES
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/asic_bridge_cosim_top.sv"
                "${CMAKE_CURRENT_SOURCE_DIR}/fpga/bridge/axi_asic_bridge.sv"
                ${RTL_SOURCES}
            TOP_MODULE asic_bridge_cosim_top
            PREFIX Vasic_bridge_cosim_top
            DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/verilated_bridge"
            VERILATOR_ARGS -j 0 --Wno-fatal -DBEHAVIORAL_SRAM -DSYNCHRONOUS_STATE_RESET -DMATMUL_SINGLE_LOAD_INGRESS -DFP32_PHASE_GATES
        )
        target_compile_options(penzai_bridge_rtl PRIVATE -O2 -fno-exceptions -w)
        if(PENZAI_SANITIZERS)
            target_compile_options(penzai_bridge_rtl PRIVATE -fsanitize=address,undefined)
        endif()

        add_executable(test_asic_bridge_cosim tests/test_asic_bridge_cosim.cpp)
        set_source_files_properties(tests/test_asic_bridge_cosim.cpp PROPERTIES
            COMPILE_OPTIONS "-frtti"
        )
        target_link_libraries(test_asic_bridge_cosim PRIVATE penzai_runtime penzai_bridge_rtl penzai_warnings)
        add_test(NAME test_asic_bridge_cosim COMMAND test_asic_bridge_cosim)
        set_tests_properties(test_asic_bridge_cosim PROPERTIES LABELS "cpp")
    endif()

    if(PENZAI_WITH_GGML AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ggml_plugin.cpp")
        add_executable(test_ggml_plugin tests/test_ggml_plugin.cpp)
        target_include_directories(test_ggml_plugin SYSTEM PRIVATE "${PENZAI_GGML_INCLUDE_DIR}")
        target_link_libraries(test_ggml_plugin PRIVATE penzai_runtime penzai_warnings)
        if(PENZAI_GGML_LIB_DIR)
            target_link_directories(test_ggml_plugin PRIVATE "${PENZAI_GGML_LIB_DIR}")
            target_link_libraries(test_ggml_plugin PRIVATE ggml ggml-base)
            if(APPLE)
                target_link_options(test_ggml_plugin PRIVATE "-Wl,-rpath,${PENZAI_GGML_LIB_DIR}")
            else()
                target_link_options(test_ggml_plugin PRIVATE "-Wl,-rpath,${PENZAI_GGML_LIB_DIR}")
            endif()
        endif()
        target_compile_definitions(test_ggml_plugin PRIVATE
            PENZAI_PLUGIN_PATH="$<TARGET_FILE:ggml-penzai>"
        )
        add_test(NAME test_ggml_plugin COMMAND test_ggml_plugin)
        set_tests_properties(test_ggml_plugin PROPERTIES LABELS "cpp")
    endif()

    # ==================== FPGA RTL Verification Suites (CTest Labels) ====================
    # Run via `ctest -L rtl-lint`, `ctest -L rtl-sim -j`, `ctest -L rtl-formal -j`, `ctest -L rtl-qor -j`,
    # or single-suite regex `ctest -R <name>` (e.g. `ctest -R attention`).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/lint/run.sh")
        find_program(PYTHON3_BIN python3)
        find_program(BASH_BIN bash)
        find_program(VERILATOR_LINT_BIN verilator)
        find_program(SBY_BIN sby)

        if(PYTHON3_BIN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fpga/scripts/gen_rtl_tables.py")
            add_test(NAME rtl_regmap_check
                COMMAND "${PYTHON3_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/fpga/scripts/gen_rtl_tables.py" --check)
            set_tests_properties(rtl_regmap_check PROPERTIES LABELS "rtl-lint")
        endif()
        if(BASH_BIN)
            add_test(NAME rtl_check_sources
                COMMAND "${BASH_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/check_sources.sh")
            set_tests_properties(rtl_check_sources PROPERTIES LABELS "rtl-lint")

            if(VERILATOR_LINT_BIN)
                add_test(NAME rtl_lint_engine
                    COMMAND "${BASH_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/lint/run.sh")
                set_tests_properties(rtl_lint_engine PROPERTIES LABELS "rtl-lint")

                add_test(NAME rtl_lint_asic_bridge
                    COMMAND "${VERILATOR_LINT_BIN}" --lint-only -Wall
                        "${CMAKE_CURRENT_SOURCE_DIR}/fpga/bridge/axi_asic_bridge.sv")
                set_tests_properties(rtl_lint_asic_bridge PROPERTIES LABELS "rtl-lint")

                file(GLOB_RECURSE RTL_SIM_SCRIPTS CONFIGURE_DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/sim/unit/*/run.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/sim/unit/*/*/run.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/sim/integration/*/run.sh"
                )
                foreach(script IN LISTS RTL_SIM_SCRIPTS)
                    file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/sim" "${script}")
                    get_filename_component(rel_dir "${rel}" DIRECTORY)
                    string(REPLACE "/" "_" tname "rtl_sim_${rel_dir}")
                    add_test(NAME "${tname}" COMMAND "${BASH_BIN}" "${script}")
                    set_tests_properties("${tname}" PROPERTIES LABELS "rtl-sim")
                endforeach()
            endif()

            file(GLOB_RECURSE RTL_QOR_SCRIPTS CONFIGURE_DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/qor/yosys/*/run.sh"
            )
            foreach(script IN LISTS RTL_QOR_SCRIPTS)
                file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/qor/yosys" "${script}")
                get_filename_component(rel_dir "${rel}" DIRECTORY)
                string(REPLACE "/" "_" tname "rtl_qor_${rel_dir}")
                add_test(NAME "${tname}" COMMAND "${BASH_BIN}" "${script}")
                set_tests_properties("${tname}" PROPERTIES LABELS "rtl-qor")
            endforeach()
        endif()

        if(SBY_BIN)
            file(GLOB_RECURSE RTL_FORMAL_SBY CONFIGURE_DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/formal/*.sby"
            )
            foreach(sby_file IN LISTS RTL_FORMAL_SBY)
                file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify/formal" "${sby_file}")
                get_filename_component(rel_dir "${rel}" DIRECTORY)
                string(REPLACE "/" "_" tname "rtl_formal_${rel_dir}")
                # Each suite contains several tasks. Their [files] are
                # relative to the repository root, and each needs its own output.
                add_test(NAME "${tname}"
                    COMMAND "${SBY_BIN}" -f -j 2 --prefix "${CMAKE_CURRENT_BINARY_DIR}/sby/${tname}" "${sby_file}"
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
                set_tests_properties("${tname}" PROPERTIES LABELS "rtl-formal" PROCESSORS 2)
            endforeach()
        endif()
    endif()
endif()
