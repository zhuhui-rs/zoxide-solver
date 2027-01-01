//! Command-line entry point for the zoxide advection-diffusion runner.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(case_arg) = args.next() else {
        eprintln!("usage: zoxide-advection <case.toml>");
        return ExitCode::FAILURE;
    };
    if args.next().is_some() {
        eprintln!("usage: zoxide-advection <case.toml>");
        return ExitCode::FAILURE;
    }
    let case_path = PathBuf::from(case_arg);
    match zoxide_laplace::run_case(&case_path, pde_dsl::advection_diffusion()) {
        Ok(report) => {
            zoxide_laplace::print_report(&report);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
