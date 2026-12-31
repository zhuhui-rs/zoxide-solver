# zoxide-solver

Solver workspace for the zoxide CFD project (clean-room layered architecture).

Current status: **S0–S5 complete; Solver MVP frozen (2026-12-30)**. The repo
contains the full CPU vertical slice for the steady 3D Laplace MVP:

```text
pde-dsl::laplace3d() -> CaseConfig.toml + mesh.toml
  -> Solver mesh topology/geometry validation
  -> RegionBinding -> ResolvedProblem
  -> FvmDiscretization (orthogonal two-point FVM, Block-CSR)
  -> SolverContext + SteadyLinearSolve (Jacobi-PCG)
  -> residual report + legacy ASCII VTK output
```

## Crates

- `crates/pde-model`: `PdeModel` schema, expression types and Equation View `dump()`.
- `crates/pde-macro`: thin `pde!` proc-macro wrapper.
- `crates/pde-front`: parser, validator and `quote` builder for `pde!`.
- `crates/pde-dsl`: leaf crate defining `laplace3d()`.
- `crates/kernel-macros`: thin `#[kernel]` proc-macro wrapper.
- `crates/kernel-front`: kernel DSL parser/validator/CPU codegen.
- `crates/backend`: `Backend` trait, `CpuBackend`, `CommBackend`/`SerialComm`.
- `crates/linalg`: Block-CSR (BS=1) matrix storage, single-source LinAlg kernels, Jacobi-PCG.
- `crates/fvm-kernels`: single-source FVM flux, boundary and matrix assembly kernels.
- `crates/solver`: CaseConfig parser, mesh validators/geometry builder, region binding,
  `SolverContext`, `SteadyLinearSolve`, model/config dump.
- `crates/discretization-fvm`: `Discretization` interface, capabilities, `PdeModel`
  lowering, `BoundaryGroup`/coloring, `FvmDiscretization` -> `DiscreteProblem`.
- `crates/walking-skeleton`: kernel DSL + `CpuBackend` axpy integration test.
- `crates/verification`: S5 acceptance suite: U=1-x/L exactness, determinism,
  model/case variants, `Discretization`/`SolutionStrategy` test doubles and
  dependency-isolation checks.
- `apps/zoxide-laplace`: end-to-end runner (library + CLI) and VTK writer.

## Run the end-to-end Laplace runner

```bash
cargo run -p zoxide-laplace -- path/to/case.toml
```

The case file points to `mesh.toml` relative to the case directory and configures
Dirichlet/Neumann boundary conditions plus PCG tolerance/max iterations. The
runner prints iterations/residual history and writes the VTK path resolved from
`[output] vtk`. VTK output uses cell centers as vertex cells with a cell-centered
`U` scalar field.

## S5 acceptance evidence

- Numerical: orthogonal hex meshes n=2 and n=4 reproduce `U = 1 - x/L` with max
  error <= `1e-10`; PCG converges with relative residual <= `1e-12`; repeated solves
  are bitwise deterministic; all solution/residual values are finite.
- Layering: verification tests check `Discretization` and `SolutionStrategy` are
  substitutable with test doubles, production crates have no normal dependency on
  `mesh-gen`, `pde-model` has no layer dependencies, `kernel-front` knows no
  FVM/Laplacian terms, `discretization-fvm` has no direct backend/codegen deps,
  and `SteadyLinearSolve` does not reference PdeModel/DSL syntax.
- Variants/errors: renamed scalar field, rescaled BC constants, explicit region names
  and unsupported models are covered by tests; structured errors span all stages.
- Full workspace: **161 tests passing**; `cargo llvm-cov` workspace line coverage
  **99.71%** (2746 lines, 8 missed); every reported library/app crate meets the
  98% line-coverage target.

## Kernel DSL note

S2 extended the single-source `#[kernel]` DSL beyond the S0 axpy subset to
cover face domains (`internal_faces()`, `boundary_faces()`), `FaceField`,
`CellField<usize>`, `Matrix<f64>`, `IndexArray`, scalar locals, nested range
loops, compound assignments and `Reduce<f64, Sum>` reductions. All numerical
MVP kernels are generated from this DSL; no hand-written CPU duplicates exist.

## Scope boundaries

- Mesh format/read/write live in the separate `zoxide-mesh-generation` repository
  (`mesh-core`, `mesh-toml`). Production solver crates never depend on `mesh-gen`;
  only test/verification layers may use `mesh-gen` as a dev-dependency.
- Mesh topology/geometry validation is owned by this Solver.
- Planning and decision documents are kept outside this repository and are ignored by Git.
- No MPI/FFI/GPU backends in the MVP; CPU single-thread via `CpuBackend`/`SerialComm`.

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
