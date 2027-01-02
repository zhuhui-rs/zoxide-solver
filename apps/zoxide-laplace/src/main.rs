//! Command-line entry point for the zoxide Laplace runner.

fn main() -> std::process::ExitCode {
    zoxide_laplace::run_cli("zoxide-laplace", |case_path| {
        zoxide_laplace::run_laplace_case(case_path)
    })
}
