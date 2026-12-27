Use `nix develop` and run `make test lint` before submitting changes.
Run `make sim` for RTL changes. See [verification](docs/verification.md) for the longer checks.

Keep the benchmark and the ggml plugin on the same model validator, packer
and engine driver. Use stock llama.cpp from `flake.lock`. Keep the plugin
boundary at `ggml_backend_init` and `ggml_backend_score`.

Keep C++20 warnings fatal, exceptions and RTTI disabled. Use
`pkgs.lib.fileset.toSource` in Nix so models and build outputs stay local.

Edit `fpga/regmap/engine.regmap` or the generator for register changes and
run `make regmap`. Keep production RTL listed in `fpga/build/sources.f`.

Hardware tests need an idle KR260 with the resident image already loaded.
Never load an image or overwrite the installed software as part of a host test.
