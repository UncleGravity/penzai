# FPGA verification

`fpga/build/sources.f` is the authoritative production RTL
closure. Simulation, lint, and synthesis scripts must either consume that
manifest or be checked against it by `check_sources.sh`.

CMake registers the verification suites with CTest. From the repository root,
run the checks you need inside the development shell.

```sh
nix develop -c make lint
nix develop -c make sim
nix develop -c make synth
nix develop -c make formal
```

Use `ctest --test-dir build/dev -N -L sim` after configuration to list
individual simulations. Select a test by name with `-R`. Generated artifacts
belong under `build/`.

`formal/` contains only harnesses and proofs for RTL in the production source
manifest. See `formal/README.md` for coverage and known gaps.
