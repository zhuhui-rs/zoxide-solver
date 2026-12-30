# zoxide-solver

Solver workspace for the zoxide CFD project (clean-room layered architecture).

Current status: **S0 complete** (P0-P4 implemented, P5 acceptance passed on 2026-12-30).
S0 delivers the frozen interfaces/schemas plus the walking skeleton:
`pde!` laplace3d -> `PdeModel`, `#[kernel]` axpy -> CPU Rust function, and
`Backend`/`CpuBackend`/`SerialComm`. No mesh validation, CaseConfig parsing,
FVM discretization, PCG, or end-to-end solver yet (S1+).

## Crates (S0)

- `crates/pde-model`: stable semantic schema for PDE models (`PdeModel` and expression types).
- `crates/pde-macro`: thin `pde!` proc-macro wrapper (forwarding only).
- `crates/pde-front`: parser, validator, and quote-based builder for `pde!`.
- `crates/pde-dsl`: leaf crate containing the current PDE model definition (`laplace3d`).
- `crates/kernel-macros`: thin `#[kernel]` proc-macro wrapper.
- `crates/kernel-front`: parser, validator and CPU code generator for the kernel DSL.
- `crates/backend`: execution backend trait, `CpuBackend`, `CommBackend`/`SerialComm`.
- `crates/walking-skeleton`: S0 walking-skeleton tests combining kernel DSL and `CpuBackend`.

Future S0+ crates (`fvm-kernels`, `linalg`, `discretization-fvm`, `solver`,
`verification`, `apps/zoxide-laplace`) will be added incrementally as required
by later TDD stages.

## S0 kernel DSL subset and CPU ABI

```rust
#[kernel]
fn axpy(
    x: &CellField<f64>,
    y: &CellField<f64>,
    out: &mut CellField<f64>,
    alpha: f64,
) {
    for c in cells() {
        out[c] = x[c] + alpha * y[c];
    }
}
```

expands to a plain Rust function:

```rust
pub fn axpy(
    cells: std::ops::Range<usize>,
    x: &[f64],
    y: &[f64],
    out: &mut [f64],
    alpha: f64,
) {
    for c in cells {
        out[c] = x[c] + alpha * y[c];
    }
}
```

S0 supports exactly one top-level `for <var> in cells()` loop, parameter modes
`&CellField<f64>`, `&mut CellField<f64>`, and `f64`, field assignments, f64
literals, field indexing, and `+ - * /` expressions. Other syntax is rejected
with structured span-preserving errors.

## Scope boundaries

- Mesh format/read/write live in the separate `zoxide-mesh-generation` repository
  (`mesh-core`, `mesh-toml`). Production solver crates never depend on `mesh-gen`;
  only test/verification layers may use `mesh-gen` as a dev-dependency.
- Mesh topology/geometry validation is owned by this Solver (S1+).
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

S0 verification (2026-12-30): 51 tests passing; `cargo llvm-cov` workspace line
coverage 99.38% (809 lines, 5 missed), with all reported library crates meeting
the 98% line-coverage target.
