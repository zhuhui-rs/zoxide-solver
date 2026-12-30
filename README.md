# zoxide-solver

Solver workspace for the zoxide CFD project.

Planned scope (MVP): PDE DSL -> PdeModel -> FVM Discretization -> SolutionStrategy,
starting with a 3D scalar Laplace equation on regular hexahedral meshes.

- Mesh format/reader/writer are provided by the separate `zoxide-mesh-generation` repository.
- Validation of mesh topology and geometry is owned by this Solver.
- Planning and decision documents are intentionally kept outside this repository and ignored by Git.

Status: initial repository setup (no solver code yet).
