# zoxide-solver Roadmap

- Status: committed roadmap (this file is tracked in git; Step 1 detailed plan S6–S13 is in the external `../markdown/plans/solver-step1-ns-plan.md`)
- Date: 2026-12-31 (updated 2027-01-01)
- Positioning: multiphysics simulation platform (confirmed 2026-12-31)
- Current baseline: **S0–S8 complete**. S0–S5 = frozen Solver MVP (steady 3D Laplace vertical slice; layered architecture feasibility proven); S6 = Jacobi-BiCGStab + `SolverConfig.method` dispatch; S7 = kernel-DSL compile-time strategy parameters (`Interp`: `FirstOrderUpwind`/`Central`); S8 = PdeModel schema v2 (`vectors{}`/`div`/precedence expression parser/`ParamRef`) + scalar advection–diffusion (second physics package `advection_diffusion`, Pe=10 duct acceptance, `apps/zoxide-advection`). S6/S7/S8 merged to `main` (S8 via PR #3, 2027-01-01). Current verification: 66 test suites green, workspace line coverage 98.84%.
- Architecture and direction documents (outside this repository): `../markdown/architecture/architecture.md`, `../markdown/architecture/platform-directions.md`, `../markdown/design/` (kernel-dsl-syntax / pde-dsl-design / backend-gpu-ecosystem / fenics-reference / dealii-reference / kokkos-reference)

---

This roadmap records two sequential steps: **first, extend FVM to pressure-based CFD; second, build conjugate heat transfer (CHT) on top of it.**

---

## Step 1: FVM pressure-based CFD (incompressible Navier–Stokes, SIMPLE family)

**Goal**: move from the scalar Laplacian to steady incompressible Navier–Stokes using cell-centered collocated FVM with pressure correction (SIMPLE/SIMPLEC, PISO reserved). All kernels remain single-source via the `#[kernel]` DSL.

**Status**: in progress — S6–S8 complete and merged; S9–S13 pending (external plan `../markdown/plans/solver-step1-ns-plan.md`).

**Completed (S6–S8)**:

- **S6**: `linalg::solve_bicgstab` (Jacobi-preconditioned non-symmetric solver, breakdown detection); `SolverMethod::Bicgstab`; `SteadyLinearSolve` dispatches on `SolverConfig.method` (`pcg`/`bicgstab`), retiring `architecture.md` §11.5 #1.
- **S7**: kernel-DSL compile-time strategy parameters — restricted `<S: Interp>`, whitelisted `S::face_value(flux, a, b)`, per-strategy monomorphized expansion with name mangling (`FirstOrderUpwind`/`Central`).
- **S8**: `PdeModel` schema version 2 (`vectors{}` metadata, `OperatorId::Div`, precedence expression parser, `ParamRef`), optional `[flow] velocity`, mass-flux and convection kernels, `FvmDiscretization` convection–diffusion lowering/assembly, `pde-dsl::advection_diffusion()`, generic runner `run_case(case, model)` + `apps/zoxide-advection`, Pe=10 duct acceptance (threshold 0.025@nx=32, order 0.81/0.89, conservation <= 1e-12, determinism); Q3 frozen: one crate multiple models.

**Remaining work items (S9–S13)**:

1. **S9 — WLS cell gradient**: geometric precomputation (per-cell weighted least-squares weights) + gradient kernel (`cells()` domain); linear-field gradient accuracy on orthogonal and twisted meshes.
2. **S10 — SIMPLE core (orthogonal grid)**: Rhie–Chow face flux (using the S9 pressure gradient); momentum assembly (three components share one coefficient matrix, BS=1, symmetric pattern/non-symmetric values; implicit under-relaxation; BiCGStab via method dispatch); pressure-correction equation (SPD, PCG); flux/velocity/pressure correction; SIMPLE outer loop as a new `SolutionStrategy`; perform the `SolverContext` orchestration split (view trait C2). Frozen decisions: standard Rhie–Chow first (R3), relative initial-residual convergence criterion (N2), associated output type D1 (`NsDiscreteProblem`), total shared momentum matrix + capability rejection (S1), explicit pressure reference (Q7), re-assemble momentum each outer iteration (Q4b).
3. **S11 — CaseConfig v2 + NS package + runner + io crate**: materials (rho/nu), per-equation-role solver configuration (V2), relaxation factors, initial fields, physical composite boundary kinds (wall/velocity_inlet/pressure_outlet, B1), hard schema switch with clear version error (Q4); NS model in `pde-dsl` (velocity tuple, `grad` operator; Q2.1/Q2.2), `apps/zoxide-simple` reusing the generalized runner; new host-side `io` crate with `OutputGrid`, cell-to-node reconstruction, `.vtu` XML emitter (real topology, inline ASCII first) and Tecplot ASCII `.dat` emitter; `[output]` gains `vtu`/`tecplot` keys.
4. **S12 — non-orthogonal correction** (may run in parallel with S13): over-relaxed decomposition (implicit orthogonal part + explicit non-orthogonal correction in the outer-loop source); sheared/skewed cube verification (requires mesh-generation repository support).
5. **S13 — NS acceptance and Step 1 freeze**: 3D duct Poiseuille (>=3 mesh refinement levels, error decays at the theoretical rate); 2D lid-driven cavity at Re=100/400 against Ghia centerline profiles; 3D lid-driven cavity at Re=100; SIMPLE residuals decrease steadily by >=4 orders of magnitude; determinism (fixed reduction order); line coverage >=98%; Q6 acceptance thresholds frozen here; documentation/roadmap/plan status freeze.

**Verification and acceptance**:

- 3D duct Poiseuille flow against the analytical solution (>=3 mesh refinement levels, error decays at the theoretical rate);
- 2D lid-driven cavity at Re=100/400 (one-layer-thick extruded 3D mesh, compared against Ghia et al. centerline profiles);
- at least one genuinely 3D recirculating case (3D lid-driven cavity at Re=100, literature comparison);
- SIMPLE residuals decrease steadily by >=4 orders of magnitude; determinism (fixed reduction order) and the >=98% line-coverage discipline remain unchanged.

**Definition of done**: pressure-based incompressible NS passes the acceptance cases; layering boundaries (single-source kernels, zero CFD vocabulary in `Backend`, discretization/strategy separation) remain frozen by tests.

---

## Step 2: Conjugate heat transfer (CHT)

**Goal**: on top of pressure-based CFD, add solid heat conduction and fluid–solid interface coupling, computing conjugate heat transfer across fluid regions (momentum + energy) and solid regions (pure diffusion) within a single case. CHT is the first multiphysics case of the platform direction and will force the contracts of `platform-directions.md` §1 (physics layer) and §4 (Region/Interface) in one shot.

**Prerequisites and work items**:

1. **Energy equation**: temperature field in fluid regions (convection–diffusion), reusing Step 1 machinery.
2. **Region / Selection / Interface as first-class concepts** (`platform-directions.md` §4): fluid and solid regions carry different variable sets and material properties; mesh schema extension (cell zones, not only boundary patches) — involves the mesh repository schema and must follow version management.
3. **Solid region**: pure diffusion, reusing the Laplacian machinery (a genuine test of discretization-layer reuse).
4. **Interface coupling operator**: temperature continuity + heat-flux continuity at fluid–solid interfaces; conformal interfaces first, non-conformal mapping deferred.
5. **Solve sequences** (`platform-directions.md` §5): segregated first (per-region solves + interface relaxation iteration); a fully coupled block system (`[K_s K_sf; K_fs K_f]`) as a later option; evaluate first-class block matrices per `fenics-reference.md` §3.2.
6. **Physics-layer contract consolidation**: a flow package + a heat package + coupling terms exercise the `pde-dsl` physics-package pattern; the minimal contract for a shared symbol namespace and cross-interface references is defined here (the combiner itself is still not built ahead of need, per `platform-directions.md` §1).

**Verification and acceptance**:

- Heated duct / backward-facing step with conjugate walls: comparison against Nusselt-number correlations, interface temperature and flux continuity checks, grid-convergence study (GCI);
- interface heat-budget conservation threshold for segregated iterations; per-region convergence monitoring.

**Definition of done**: CHT acceptance cases pass; `Region → Discretization` per-region mapping lands in its minimal form (both regions FVM in this step; mixed FVM/FEM per region remains a future direction, `platform-directions.md` §9).

---

## Explicit non-goals (shared by both steps)

- Turbulence, compressibility, multiphase flow, species transport, non-Newtonian models; density-based CFD (the fork belongs to the solution-strategy layer — this roadmap is pressure-based first, see `architecture.md` §2.5);
- FEM, GPU, multithreading, MPI (future directions; trigger conditions in `platform-directions.md`);
- LBM, 0D/DAE, weak-form IR rewrite (evaluated when FEM is triggered);
- Transient PISO, moving meshes, AMR (reserved, outside both steps).

## Dependencies

- **Completed for Step 1**: S6 (BiCGStab + method dispatch), S7 (compile-time strategy parameters), S8 (schema v2, convection–diffusion vocabulary/kernels/discretization, second physics package and generic runner).
- **Remaining for Step 1**: S9 WLS gradient -> S10 SIMPLE core -> S11 CaseConfig v2 + NS package + `io` crate -> S13 NS acceptance; S12 non-orthogonal correction may run in parallel with S13 after S11 and needs mesh-repository twisted-grid support.
- **Step 2 depends on**: Step 1 complete + the Region concept (mesh-repository schema) + energy equation + interface coupling + solve sequences.
- Within each step, work proceeds in TDD stages following the S0–S5 rhythm; every stage keeps `cargo test --workspace` green, line coverage >=98%, and the dependency-direction tests intact.
