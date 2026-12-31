//! Command-line entry point for the zoxide Laplace runner.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(case_arg) = args.next() else {
        eprintln!("usage: zoxide-laplace <case.toml>");
        return ExitCode::FAILURE;
    };
    if args.next().is_some() {
        eprintln!("usage: zoxide-laplace <case.toml>");
        return ExitCode::FAILURE;
    }
    let case_path = PathBuf::from(case_arg);
    match zoxide_laplace::run_laplace_case(&case_path) {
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
