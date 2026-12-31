# zoxide-solver

Solver workspace for **zoxide**, a clean-room, layered **multiphysics simulation
platform** (positioning confirmed 2026-12-31).

Current status: **S0–S5 complete; Solver MVP frozen (tag `s5`, 2026-12-30)**.
Architecture and positioning were realigned with the S0–S5 code on 2026-12-31.
The repo contains the full CPU vertical slice for the steady 3D Laplace MVP:

```text
pde-dsl::laplace3d() + CaseConfig.toml + mesh.toml
  -> solver mesh topology/geometry validation
  -> region binding -> ResolvedProblem
  -> FvmDiscretization (orthogonal two-point FVM, Block-CSR)
  -> SolverContext + SteadyLinearSolve (Jacobi-PCG)
  -> residual report + legacy ASCII VTK output
```

## Architecture at a glance

The target layering is orthogonal along two axes — **discretization method**
(FVM now, FEM later) and **execution platform** (CPU now, GPU later):

- **Layer 1 — PDE DSL / Equation IR**: `pde!` / `PdeModel` describe only the
  continuous equation (fields, parameters, operators); no cells/faces/DOF,
  no BC/IC. `pde-dsl` is the first physics package; `apps/*` are application
  instances.
- **Layer 2 — Discretization**: common contract (`Discretization`) plus
  independent implementations. FVM assembles cell-centered two-point fluxes
  into a fixed-pattern Block-CSR (BS=1) matrix and produces `DiscreteProblem`.
  FEM is a first-class long-term member but not part of the MVP.
- **Layer 2.5 — Solution Strategy**: `SolutionStrategy` /
  `SteadyLinearSolve` (Jacobi-PCG); independent of mesh traversal and kernel
  details. Linear algebra kernels are shared infrastructure.
- **Layer 3 — Translation to Backend**: single-source `#[kernel]` DSL
  (`kernel-front` validates syn AST and generates CPU Rust) plus the
  `Backend` trait / `CpuBackend` resources and queues. `Backend` contains no
  PDE/discretization/kernel vocabulary.

Key dependency rules enforced by tests: `backend` is an independent leaf;
`kernel-front` knows no FVM/PDE terms; `pde-model` has no layer
dependencies; `discretization-fvm` does not depend on backend/codegen;
`SteadyLinearSolve` does not reference `PdeModel`/DSL syntax; production
crates never depend on `mesh-gen`.

## Crates

- `crates/pde-model`: `PdeModel` schema, expression types and Equation View `dump()`.
- `crates/pde-macro`: thin `pde!` proc-macro wrapper.
- `crates/pde-front`: parser, validator and `quote` builder for `pde!`.
- `crates/pde-dsl`: leaf crate defining the current physics package, `laplace3d()`.
- `crates/kernel-macros`: thin `#[kernel]` proc-macro wrapper.
- `crates/kernel-front`: kernel DSL parser/validator and CPU `quote` codegen
  (no heavy IR, no JIT, no interpreter).
- `crates/backend`: `Backend` trait, `CpuBackend`, `CommBackend`/`SerialComm`.
- `crates/linalg`: Block-CSR (BS=1) storage, single-source LinAlg kernels,
  Jacobi-PCG and Jacobi-BiCGStab.
- `crates/fvm-kernels`: single-source FVM flux, boundary and matrix assembly kernels.
- `crates/solver`: CaseConfig parser and config dump, mesh topology/geometry
  validators, region binding, `SolverContext`, `SteadyLinearSolve`.
- `crates/discretization-fvm`: `Discretization` interface, capabilities, `PdeModel`
  lowering, `BoundaryGroup`/`ColoredBoundaryGroup`, `FvmDiscretization` -> `DiscreteProblem`.
- `crates/walking-skeleton`: S0 kernel DSL + `CpuBackend` axpy integration test.
- `crates/verification`: S5 acceptance suite: U=1-x/L exactness, determinism,
  model/case variants, `Discretization`/`SolutionStrategy` test doubles and
  dependency-isolation checks.
- `apps/zoxide-laplace`: end-to-end runner (library + CLI) and VTK writer.

## Run the end-to-end Laplace runner

```bash
cargo run -p zoxide-laplace -- path/to/case.toml
```

The case file points to `mesh.toml` relative to the case directory. Example:

```toml
schema_version = 1

[mesh]
path = "mesh.toml"

[boundaries.left]
field = "U"
kind = "dirichlet"
value = 1.0

[boundaries.right]
field = "U"
kind = "dirichlet"
value = 0.0

[boundaries.other]
field = "U"
kind = "neumann"
value = 0.0

[solver]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000

[output]
vtk = "out/laplace.vtk"
```

`other` is the reserved catch-all region; all other boundary keys must match
mesh boundary patch names. Unknown keys are rejected. The runner prints
iterations/residual history and writes the VTK path resolved from
`[output] vtk`. VTK output uses cell centers as vertex cells with a
cell-centered `U` scalar field.

## MVP acceptance evidence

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

The single-source `#[kernel]` DSL covers cell, internal-face and boundary-face
domains, `CellField`/`FaceField` (f64/usize), `Matrix<f64>`, `IndexArray`,
`Reduce<f64, Sum>`, scalar locals with explicit types, nested range loops and
compound assignments (`+=` / `-=`). All numerical MVP kernels are generated from
this DSL; no hand-written CPU duplicates exist. Validation and CPU codegen live
in the ordinary library crate `kernel-front` (the proc-macro is a thin forwarder).
The exact accepted subset and its limits (no unary minus, intrinsics, `if`, or
parameter-as-index yet; compile-time strategy parameters reserved) are specified
in the external `kernel-dsl-syntax.md`.

## Known limitations

These are explicit MVP limitations (not defects) recorded in the architecture
document:

1. `SolverConfig.method` is parsed but not dispatched: `pcg` is the only
   variant and `SteadyLinearSolve` always runs PCG.
2. VTK output is a point cloud (cell centers as vertex cells), not real cell
   topology.
3. Matrix assembly uses face-scattering `+=` into shared diagonal slots:
   correct serially, but GPU execution will need atomics, face coloring, or a
   cell-row rewrite.
4. Non-orthogonal meshes are accepted (no orthogonality check) and approximated
   with the two-point flux; only orthogonal hex grids are verified.
5. `PdeModel` has no serde serialization yet; only the text `dump()` exists.

## Roadmap

`ROADMAP.md` (in-repo) records the next two sequential steps:

- **Step 1 — FVM pressure-based CFD (incompressible Navier–Stokes, SIMPLE
  family)**: additive PDE vocabulary (`grad`/`div`, vector concept via
  component SoA fields and a `vectors` declaration), first-order upwind as the
  first compile-time strategy parameter, BiCGStab + `SolverConfig.method`
  dispatch, WLS cell gradient and over-relaxed non-orthogonal correction,
  Rhie–Chow face flux and pressure correction, SIMPLE as a new
  `SolutionStrategy` (including the planned `SolverContext` orchestration
  split), explicit capability negotiation, and NS acceptance cases (duct
  Poiseuille, cavity flows, 3D recirculating case).
- **Step 2 — Conjugate heat transfer (CHT)**: fluid energy equation, solid
  conduction, `Region`/`Selection`/`Interface` as first-class concepts,
  interface temperature/flux continuity, segregated then coupled solve
  sequences, and consolidation of the physics-package contract.

Shared roadmap non-goals: turbulence, compressibility, multiphase, species
transport, non-Newtonian models, density-based CFD, FEM, GPU, multithreading,
MPI, LBM, 0D/DAE, weak-form IR rewrite, transient PISO, moving meshes, AMR.
Stages S6–S13 for Step 1 are detailed in the external plan
`plans/solver-step1-ns-plan.md`.

## Platform directions (long-term, not commitments)

`platform-directions.md` records directions that hold under the multiphysics
positioning, each with an explicit trigger condition and kept out of code until
triggered:

- **Physics / contribution layer**: physics packages as kernel/BC/material/
  coupling contributions with registration and composition (current minimal
  form: `pde-dsl` packages + `apps/*`); a second physics package (for example
  Poisson source / convection–diffusion) is the near-term validation step.
- **Form families**: `Variational` (weak/integral) as canonical; `Kinetic`
  (LBM) and `LumpedDAE` (0D) as candidates.
- **Weak form as canonical IR** when FEM is triggered; strong form stays the
  front-end input.
- **CHT, Region / Selection / Interface**, and **per-region discretization**
  (e.g. FVM fluid + FEM solid).
- **Study / solver sequence** layer above `SolutionStrategy`.
- **CUDA Graphs** as a backend-internal artifact; **multi-GPU / multi-node**
  via `CommBackend`.
- **Runtime shell**: `PdeModel` serialization and runtime model loading from
  the same `pde!` syntax (the macro and `.pde` text are compile-time and
  runtime fronts of one vocabulary).

## Scope boundaries

- Mesh format/read/write live in the separate `zoxide-mesh-generation`
  repository (`mesh-core`, `mesh-toml`). Production solver crates depend on
  `mesh-core`/`mesh-toml` only and never on `mesh-gen`; only
  test/verification layers may use `mesh-gen` as a dev-dependency.
- Mesh topology/geometry validation is owned by this Solver
  (`MeshTopologyValidator` -> `TopologyValidatedMesh`,
  `MeshGeometryBuilder` -> `ValidatedGeometry`); `mesh-core`/`mesh-toml`
  do not validate topology.
- Clean-room: only architectural principles from `Design.pptx` and public
  reference documentation (PyFR, FEniCSx, deal.II, Kokkos) are used; no old
  project source is read or copied. Clean-room rule: `architecture.md` §14.
- Current baseline has no MPI/FFI/GPU backends and no multithreading: CPU
  single-thread via `CpuBackend`/`SerialComm`. `CommBackend` is designed as
  the seam for a future pure-Rust MPI implementation; GPU is deferred until
  `cuda-oxide`-class tooling matures.
- Architecture, design and plan documents are kept outside this repository in
  `../markdown` (ignored by Git by convention). `ROADMAP.md` is the in-repo
  roadmap.

## Documentation map (external, under `../markdown`)

- `architecture/architecture.md` — authoritative architecture, S0–S5 reality,
  confirmed decisions and open questions (2026-12-31 revision).
- `architecture/platform-directions.md` — long-term directions and triggers.
- `plans/solver-mvp-plan.md` — Solver MVP plan and S0–S5 freeze record.
- `plans/solver-step1-ns-plan.md` — Step 1 pressure-based CFD plan (S6–S13).
- `plans/mvp-plan.md` — index of mesh/solver plans.
- `plans/mesh-generation-plan.md`, `plans/mesh-generation-tdd-plan.md` — mesh repo plans.
- `design/pde-dsl-design.md`, `design/kernel-dsl-syntax.md` — DSL designs
  (kernel-dsl-syntax is implementation-synchronized).
- `design/backend-gpu-ecosystem.md` — GPU/heterogeneous backend assessment.
- `design/fenics-reference.md`, `design/dealii-reference.md`,
  `design/kokkos-reference.md` — public-library comparison references.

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

Line coverage target: >= 98%. Development discipline: TDD
(RED-GREEN-REFACTOR).

On Linux hosts, override the toolchain for the working copy only (do not commit):
`RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu cargo test --workspace`.
