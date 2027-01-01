//! Command-line entry point for the zoxide advection-diffusion runner.

fn main() -> std::process::ExitCode {
    zoxide_laplace::run_cli("zoxide-advection", |case_path| {
        zoxide_laplace::run_case(case_path, pde_dsl::advection_diffusion())
    })
}
