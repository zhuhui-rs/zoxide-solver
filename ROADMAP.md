# zoxide-solver Roadmap

- Status: committed roadmap (this file is tracked in git; Step 1 detailed plan S6–S13 is in the external `../markdown/plans/solver-step1-ns-plan.md`)
- Date: 2026-12-31
- Positioning: multiphysics simulation platform (confirmed 2026-12-31)
- Current baseline: S0–S5 complete, Solver MVP frozen (steady 3D Laplacian vertical slice; layered architecture feasibility proven); post-freeze review fixes committed in `2ea80c3` (161 tests, 99.71% line coverage)
- Architecture and direction documents (outside this repository): `../markdown/architecture/architecture.md`, `../markdown/architecture/platform-directions.md`, `../markdown/design/` (kernel-dsl-syntax / backend-gpu-ecosystem / fenics-reference / dealii-reference / kokkos-reference)

This roadmap records two sequential steps: **first, extend FVM to pressure-based CFD; second, build conjugate heat transfer (CHT) on top of it.**

---

## Step 1: FVM pressure-based CFD (incompressible Navier–Stokes, SIMPLE family)

**Goal**: move from the scalar Laplacian to steady incompressible Navier–Stokes using cell-centered collocated FVM with pressure correction (SIMPLE/SIMPLEC, PISO reserved). All kernels remain single-source via the `#[kernel]` DSL.

**Work items (each lands as a TDD stage, following the S0–S5 rhythm)**:

1. **Vector fields and convection**: additive vocabulary growth in `PdeModel` (`grad`/`div` operators, a `Vector` field-kind variant); first-order upwind convection — the first instance of a compile-time strategy parameter (`architecture.md` §8.4, Option A).
2. **Momentum equation assembly**: non-symmetric matrices; BiCGStab joins `linalg` (near-term item, §13); `SolverConfig.method` dispatch implemented (retires known limitation §11.5 #1).
3. **Gradients and non-orthogonality**: WLS cell gradient and over-relaxed non-orthogonal correction (post-MVP backlog, see `solver-mvp-plan.md` §8); non-orthogonal meshes enter the verification scope.
4. **Rhie–Chow and pressure correction**: face-flux momentum interpolation (face kernel); pressure-correction equation (SPD, PCG); closed domains require an explicit pressure reference point per the standing decision.
5. **SIMPLE outer loop**: grow the `SolutionStrategy` family with a segregated/SIMPLE strategy; momentum/pressure under-relaxation; residual and convergence criteria; perform the `SolverContext` orchestration split per the §6.1 evolution note (strategies borrow the context; the context does not own `solve`).
6. **Transient reservation**: steady-state first; the time term (`ddt`) and PISO remain vocabulary/strategy reservations, not implemented in this step.
7. **Capability negotiation (§2.5)**: the combination "SIMPLE requires FVM + collocated grid + Rhie–Chow" is checked explicitly at setup; unsupported combinations fail with structured errors.

**Verification and acceptance**:

- 3D duct Poiseuille flow against the analytical solution (≥3 mesh refinement levels, error decays at the theoretical rate);
- 2D lid-driven cavity at Re=100/400 (one-layer-thick extruded 3D mesh, compared against Ghia et al. centerline profiles);
- at least one genuinely 3D recirculating case (3D lid-driven cavity at Re=100, literature comparison);
- SIMPLE residuals decrease steadily by ≥4 orders of magnitude; determinism (fixed reduction order) and the ≥98% line-coverage discipline remain unchanged.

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

- Step 1 depends on: BiCGStab, method dispatch, vector fields, convection strategy, WLS/non-orthogonal correction, Rhie–Chow, and the SIMPLE strategy (all already tracked as near/mid-term items).
- Step 2 depends on: Step 1 complete + the Region concept (mesh-repository schema) + energy equation + interface coupling + solve sequences.
- Within each step, work proceeds in TDD stages following the S0–S5 rhythm; every stage keeps `cargo test --workspace` green, line coverage ≥98%, and the dependency-direction tests intact.
