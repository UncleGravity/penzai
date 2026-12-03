# Cross-compile C/C++20 for KR260 (Ubuntu 24.04 aarch64, glibc 2.39) from macOS/Linux using `zig cc/c++`.
# Zero Zig source code — Zig is used purely as a hermetic LLVM + glibc 2.39 cross-compiler.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

if(NOT DEFINED PENZAI_ZIG_BIN)
    find_program(PENZAI_ZIG_BIN zig REQUIRED)
endif()

set(CMAKE_C_COMPILER "${PENZAI_ZIG_BIN}")
set(CMAKE_C_COMPILER_ARG1 "cc;-target;aarch64-linux-gnu.2.39")
set(CMAKE_CXX_COMPILER "${PENZAI_ZIG_BIN}")
set(CMAKE_CXX_COMPILER_ARG1 "c++;-target;aarch64-linux-gnu.2.39")
set(CMAKE_AR "${PENZAI_ZIG_BIN}" CACHE FILEPATH "")
set(CMAKE_RANLIB "${PENZAI_ZIG_BIN}" CACHE FILEPATH "")

# Use tiny wrapper scripts if CMake invokes AR/RANLIB without subcommand args.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
