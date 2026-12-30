# zoxide-solver

Solver workspace for the zoxide CFD project.

Current status: S0 / P0 workspace and toolchain setup complete (no solver logic yet).

## S0 workspace (incremental)

- `crates/pde-model`: stable semantic schema for PDE models (PdeModel and expression types).
- `crates/pde-macro`: thin `pde!` proc-macro wrapper (forwarding only).
- `crates/pde-front`: parser, validator, and quote-based builder for `pde!`.
- `crates/pde-dsl`: leaf crate containing the current PDE model definition (`laplace3d`).
- `crates/kernel-macros`: thin `#[kernel]` proc-macro wrapper.
- `crates/kernel-front`: parser, validator and CPU code generator for the kernel DSL.
- `crates/backend`: execution backend trait, `CpuBackend`, `CommBackend`/`SerialComm`.
- `crates/walking-skeleton`: S0 walking-skeleton tests/examples combining PDE DSL, kernel DSL and `CpuBackend`.

Future S0+ crates (`fvm-kernels`, `linalg`, `discretization-fvm`, `solver`, `verification`, `apps/zoxide-laplace`) will be added incrementally as required by later TDD stages.

## Scope boundaries

- Mesh format/read/write live in the separate `zoxide-mesh-generation` repository
  (`mesh-core`, `mesh-toml`). Production solver crates never depend on `mesh-gen`;
  only test/verification layers may use `mesh-gen` as a dev-dependency.
- Mesh topology/geometry validation is owned by this Solver.
- Planning and decision documents are kept outside this repository and are ignored by Git.

## Toolchain and build (Windows + MSYS2 UCRT64)

The workspace pins `stable-x86_64-pc-windows-msvc` so `cargo llvm-cov` works.
The locally installed GNU target lacks `profiler_builtins`. Run commands from an
MSYS2 UCRT64 terminal (ensure `cargo`, `rustc`, and `gcc` are on `PATH`):

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
cargo llvm-cov --workspace --all-targets --summary-only
```

Line coverage target: >= 98%.

Toolchain/coverage verification (P0): `cargo-llvm-cov` captures proc-macro crate
execution lines as well as normal library lines on the pinned MSVC toolchain
(verified with a temporary proc-macro spike).

Status: S0/P0 complete; next is P1 (`pde-model` types and schema) drafted in the
external planning documents.
