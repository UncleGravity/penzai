Never use `path:`/`builtins.path` in Nix; use `pkgs.lib.fileset.toSource` (`penzaiSrc`) so untracked models and build directories never enter the Nix store.

All C++20 code must compile cleanly with `-std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -fno-exceptions -fno-rtti` (Verilator glue excepted for `-frtti`).
Zero `llama.cpp` patches are permitted — pin stock upstream `llama.cpp` (`v1.1.0+`) and integrate strictly through `libggml-penzai` (`extern "C" ggml_backend_init`).

For architecture sweeps, follow [docs/architecture-search.md](docs/architecture-search.md)
and use `penzai bench matmul --batch -`. Keep model-specific search logic outside the runtime.

Reclaim Nix store space only when tight:
```sh
nix store gc && nix store optimise
```
