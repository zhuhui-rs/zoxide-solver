# zoxide-solver

Solver workspace for **zoxide**, a clean-room, layered **multiphysics simulation
platform** (positioning confirmed 2026-12-31).

Current status: **S0–S8 complete**. S0–S5 form the frozen Solver MVP (tag `s5`,
2026-12-30); S6 (BiCGStab + method dispatch), S7 (kernel-DSL compile-time
strategy parameters) and S8 (PdeModel schema v2 + scalar advection–diffusion,
second physics package) are merged to `main` (S8 via PR #3, 2027-01-01).
Architecture and positioning were realigned with the S0–S8 code on 2027-01-01.

The repo contains the full CPU vertical slice for two steady 3D scalar models,
`laplace3d` and `advection_diffusion`:

~~~text
pde-dsl model + CaseConfig.toml (optional [flow] velocity) + mesh.toml
  -> solver mesh topology/geometry validation
  -> region binding -> ResolvedProblem
  -> FvmDiscretization (orthogonal two-point FVM + first-order upwind, Block-CSR)
  -> SolverContext + SteadyLinearSolve (Jacobi-PCG / Jacobi-BiCGStab by method)
  -> residual report + legacy ASCII VTK output
~~~

## Architecture at a glance

The target layering is orthogonal along two axes — **discretization method**
(FVM now, FEM later) and **execution platform** (CPU now, GPU later):

- **Layer 1 — PDE DSL / Equation IR**: `pde!` / `PdeModel` (schema version 3)
  describe only the continuous equation: `fields`, `vectors` (metadata
  grouping scalar components), `parameters`, equation residual
  expressions, operators `Laplacian`, `Div` and `Grad`; no cells/faces/DOF
  and no BC/IC. The same parser supports compile-time (`pde!`) and runtime
  (`parse_pde_str`) construction. `pde-dsl` is the first physics package
  (one crate, multiple models: `laplace3d`, `advection_diffusion` and
  `navier_stokes`); `apps/*` are application instances.
- **Layer 2 — Discretization**: common contract (`Discretization`) plus
  independent implementations. FVM lowers steady scalar diffusion and
  convection–diffusion models, assembles cell-centered two-point diffusion
  fluxes and first-order upwind convection into a fixed-pattern Block-CSR
  (BS=1) matrix, and produces `DiscreteProblem`. FEM is a first-class
  long-term member but not part of the MVP.
- **Layer 2.5 — Solution Strategy**: `SolutionStrategy` / `SteadyLinearSolve`
  dispatches on `SolverConfig.method`: Jacobi-PCG (`pcg`) for symmetric
  systems and Jacobi-BiCGStab (`bicgstab`) for non-symmetric systems;
  independent of mesh traversal and kernel details. Linear algebra kernels are
  shared infrastructure.
- **Layer 3 — Translation to Backend**: single-source `#[kernel]` DSL
  (`kernel-front` validates the syn AST, expands compile-time strategy
  parameters per strategy, and generates CPU Rust) plus the `Backend` trait /
  `CpuBackend` resources and queues. `Backend` contains no
  PDE/discretization/kernel vocabulary.

Key dependency rules enforced by tests: `backend` is an independent leaf;
`kernel-front` knows no FVM/PDE terms; `pde-model` has no layer
dependencies; `discretization-fvm` does not depend on backend/codegen;
`SteadyLinearSolve` does not reference `PdeModel`/DSL syntax; production
crates never depend on `mesh-gen`; the dependency guard covers both apps.

## Crates

- `crates/pde-model`: `PdeModel` schema version 3 (`fields`, `vectors`/
  `VectorDecl`, `parameters`, expressions, `Laplacian`/`Div`/`Grad`,
  `FieldTuple`/`Index`) and Equation View `dump()`.
- `crates/pde-macro`: thin `pde!` proc-macro wrapper.
- `crates/pde-front`: parser, validator and `quote` builder for `pde!`
  (and runtime `parse_pde_str`): `vectors{}` declarations, precedence
  expression parser, `ParamRef`, field tuples, one/two-argument `div`, and
  `grad(field, component)`.
- `crates/pde-dsl`: leaf crate defining the current physics packages,
  `laplace3d()`, `advection_diffusion()` and `navier_stokes()`.
- `crates/kernel-macros`: thin `#[kernel]` proc-macro wrapper.
- `crates/kernel-front`: kernel DSL parser/validator, strategy family
  registry (`Interp`: `FirstOrderUpwind`, `Central`), per-strategy name-mangled
  expansion, and CPU `quote` codegen (no heavy IR, no JIT, no interpreter).
- `crates/backend`: `Backend` trait, `CpuBackend`, `CommBackend`/`SerialComm`.
- `crates/linalg`: Block-CSR (BS=1) storage, single-source LinAlg kernels,
  Jacobi-PCG and Jacobi-BiCGStab.
- `crates/fvm-kernels`: single-source FVM flux, mass-flux, convection
  assembly (strategy-parameterized), boundary and matrix assembly kernels.
- `crates/solver`: CaseConfig parser and config dump (including optional
  `[flow] velocity`), mesh topology/geometry validators, region binding,
  `SolverContext`, `SteadyLinearSolve` (method dispatch).
- `crates/discretization-fvm`: `Discretization` interface, capabilities
  (including `convection`), `PdeModel` lowering (diffusion and
  convection–diffusion), `BoundaryGroup`/`ColoredBoundaryGroup`,
  `FvmDiscretization` -> `DiscreteProblem`.
- `crates/walking-skeleton`: S0 kernel DSL + `CpuBackend` axpy integration test.
- `crates/verification`: acceptance suite — Laplace exactness, determinism,
  model/case variants, test doubles for `Discretization`/`SolutionStrategy`,
  dependency-isolation checks, and S8 advection–diffusion acceptance.
- `apps/zoxide-laplace`: generic runner library (`run_case(case_path, model)`
  plus CLI) and VTK writer.
- `apps/zoxide-advection`: thin CLI for `advection_diffusion`, built on the
  `zoxide-laplace` runner.

## Run the end-to-end runners

~~~bash
cargo run -p zoxide-laplace -- path/to/case.toml
cargo run -p zoxide-advection -- path/to/advection_case.toml
~~~

The case file points to `mesh.toml` relative to the case directory. Example
(Laplace):

~~~toml
schema_version = 2

[mesh]
path = "mesh.toml"

[boundaries.left]
kind = "dirichlet"

[boundaries.left.values]
U = 1.0

[boundaries.right]
kind = "dirichlet"

[boundaries.right.values]
U = 0.0

[boundaries.other]
kind = "neumann"

[boundaries.other.values]
U = 0.0

[solver.scalar]
method = "pcg"
tolerance = 1e-12
max_iterations = 1000
relaxation = 1.0

[output]
vtk = "out/laplace.vtk"
~~~

For advection–diffusion, add `[flow] velocity = [1.0, 0.0, 0.0]` and use
`method = "bicgstab"` in `[solver.scalar]`. Schema v1 case files are rejected
with an explicit version error.

`other` is the reserved catch-all region; all other boundary keys must match
mesh boundary patch names. Unknown keys are rejected. The runner prints
iterations/residual history and writes the VTK path resolved from
`[output] vtk`. VTK output uses cell centers as vertex cells with a
cell-centered scalar field.

## Acceptance evidence

- Numerical (Laplace): orthogonal hex meshes n=2 and n=4 reproduce `U = 1 - x/L`
  with max error <= `1e-10`; PCG converges with relative residual <= `1e-12`;
  repeated solves are bitwise deterministic; all values are finite.
- Numerical (S8 advection–diffusion, Pe=10 duct): uniform velocity (1,0,0),
  Gamma=0.1, hex nx=16/32/64 (ny=nz=2); L2 error 3.70e-2 / 2.11e-2 / 1.14e-2
  with frozen threshold <= `0.025` at nx=32; asymptotic convergence order
  0.81/0.89 (>=0.8); boundary-flux balance <= `1e-12` recomputed from the solved
  field; bitwise deterministic; reversed-flow Neumann-outlet uniform-field test.
- Layering: verification tests check `Discretization` and `SolutionStrategy` are
  substitutable with test doubles, production crates have no normal dependency on
  `mesh-gen`, `pde-model` has no layer dependencies, `kernel-front` knows no
  FVM/Laplacian terms, `discretization-fvm` has no direct backend/codegen deps,
  and `SteadyLinearSolve` does not reference PdeModel/DSL syntax.
- Variants/errors: renamed scalar field, rescaled BC constants, explicit region
  names, Laplace/advection–diffusion models and unsupported models are covered
  by tests; structured errors span all stages.
- Full workspace: **66 test suites passing**; `cargo llvm-cov` workspace line
  coverage **98.84%** (S8 final; line-coverage target 98%).

## Kernel DSL note

The single-source `#[kernel]` DSL covers cell, internal-face and boundary-face
domains, `CellField`/`FaceField` (f64/usize), `Matrix<f64>`, `IndexArray`,
`Reduce<f64, Sum>`, scalar locals with explicit types, nested range loops and
compound assignments (`+=` / `-=`). S7 adds restricted compile-time strategy
parameters: at most one type parameter bound to a registered family
(`<S: Interp>`), whitelisted `S::face_value(flux, a, b) -> f64` calls, and
per-strategy monomorphized expansion with name mangling
(`*__first_order_upwind` / `*__central`). All numerical kernels are generated
from this DSL; no hand-written CPU duplicates exist. Validation and CPU codegen
live in the ordinary library crate `kernel-front` (the proc-macro is a thin
forwarder). The exact accepted subset and its limits (no unary minus, intrinsics,
`if` or parameter-as-index; strategy parameters only in the whitelisted form)
are specified in the external `kernel-dsl-syntax.md` (including section 4.5 on
strategy parameters).

## Known limitations

These are explicit limitations recorded in the architecture document:

1. VTK output is a legacy ASCII point cloud (cell centers as vertex cells), not
   real cell topology; Step 1 S11 plans `.vtu` real topology and Tecplot output.
2. Matrix assembly uses face-scattering `+=` into shared diagonal slots
   (including convection kernels): correct serially, but GPU execution will need
   atomics, face coloring, or a cell-row rewrite.
3. Non-orthogonal meshes are accepted (no orthogonality check) and approximated
   with the two-point flux; only orthogonal hex grids are verified.
4. `PdeModel` has no serde serialization yet; only the text `dump()` exists.
5. No explicit `Workspace`: linear solvers allocate temporary buffers per solve;
   multi-stage strategies (SIMPLE) will introduce one.
6. Convection scope: the discretization layer uses first-order upwind only
   (`Central` is registered in the DSL but not wired); `[flow]` provides a
   constant velocity only (no spatial/analytic/file given fields).
7. Expression/lowering subset: no unary minus; `grad`/`FieldTuple`/`Index`
   are parsed and dumped, but the scalar discretization lowering still accepts
   a single equation, 3D, single scalar field (NS lowering lands with S11);
   `vectors{}` is metadata only (no `Vec3` storage).
8. Preconditioners: PCG and BiCGStab use built-in Jacobi preconditioning only.

## Roadmap

`ROADMAP.md` (in-repo) records the next two sequential steps:

- **Step 1 — FVM pressure-based CFD (incompressible Navier–Stokes, SIMPLE
  family)** — *in progress*. Completed (S6–S8): PdeModel schema v2
  (`vectors`/`div`, precedence expression parser, `ParamRef`), first-order upwind
  via compile-time strategy parameters, BiCGStab + `SolverConfig.method`
  dispatch, second physics package `advection_diffusion` (Pe=10 duct
  acceptance) with `apps/zoxide-advection` and a generic runner. Remaining
  (S9–S13): WLS cell gradient; SIMPLE core (Rhie–Chow, shared momentum matrix,
  pressure correction, orchestration split); CaseConfig v2 + NS package +
  `io` crate (`.vtu` real topology + Tecplot); non-orthogonal correction;
  NS acceptance cases (duct Poiseuille, cavity flows, 3D recirculating case).
- **Step 2 — Conjugate heat transfer (CHT)**: fluid energy equation, solid
  conduction, `Region`/`Selection`/`Interface` as first-class concepts,
  interface temperature/flux continuity, segregated then coupled solve
  sequences, and consolidation of the physics-package contract.

Shared roadmap non-goals: turbulence, compressibility, multiphase, species
transport, non-Newtonian models, density-based CFD, FEM, GPU, multithreading,
MPI, LBM, 0D/DAE, weak-form IR rewrite, transient PISO, moving meshes, AMR.
Stages S6–S13 for Step 1 are detailed in the external plan
`plans/solver-step1-ns-plan.md` (S6–S8 complete, S9–S13 pending).

## Platform directions (long-term, not commitments)

`platform-directions.md` records directions that hold under the multiphysics
positioning, each with an explicit trigger condition and kept out of code until
triggered:

- **Physics / contribution layer**: physics packages as kernel/BC/material/
  coupling contributions with registration and composition (current minimal
  form: `pde-dsl` packages + `apps/*`); the second physics package
  (`advection_diffusion`) validated one-crate-multiple-models in S8; a
  coupled case or a contribution-combiner requirement is the next trigger.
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
  project source is read or copied. Clean-room rule: `architecture.md` section 14.
- Current baseline has no MPI/FFI/GPU backends and no multithreading: CPU
  single-thread via `CpuBackend`/`SerialComm`. `CommBackend` is designed as
  the seam for a future pure-Rust MPI implementation; GPU is deferred until
  `cuda-oxide`-class tooling matures.
- Architecture, design and plan documents are kept outside this repository in
  `../markdown` (ignored by Git by convention). `ROADMAP.md` is the in-repo
  roadmap.

## Documentation map (external, under `../markdown`)

- `architecture/architecture.md` — authoritative architecture, S0–S8 reality,
  confirmed decisions and open questions (2027-01-01 revision).
- `architecture/platform-directions.md` — long-term directions and triggers.
- `plans/solver-mvp-plan.md` — Solver MVP plan and S0–S5 freeze record.
- `plans/solver-step1-ns-plan.md` — Step 1 pressure-based CFD plan
  (S6–S13: S6–S8 complete, S9–S13 pending).
- `plans/mvp-plan.md` — index of mesh/solver plans.
- `plans/mesh-generation-plan.md`, `plans/mesh-generation-tdd-plan.md` — mesh repo plans.
- `design/pde-dsl-design.md` (schema v2 synced), `design/kernel-dsl-syntax.md`
  (implementation-synchronized, including section 4.5 strategy parameters).
- `design/backend-gpu-ecosystem.md` — GPU/heterogeneous backend assessment.
- `design/fenics-reference.md`, `design/dealii-reference.md`,
  `design/kokkos-reference.md` — public-library comparison references.

## Toolchain and build (Windows + MSYS2 UCRT64)

The workspace pins `stable-x86_64-pc-windows-msvc` so `cargo llvm-cov` works.
The locally installed GNU target lacks `profiler_builtins`. Run commands from an
MSYS2 UCRT64 terminal (ensure `cargo`, `rustc`, and `gcc` are on `PATH`):

~~~bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
cargo llvm-cov --workspace --all-targets --summary-only
~~~

Line coverage target: >= 98%. Development discipline: TDD
(RED-GREEN-REFACTOR).

On Linux hosts, override the toolchain for the working copy only (do not commit):
`RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu cargo test --workspace`.
