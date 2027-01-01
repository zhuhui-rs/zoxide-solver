#![allow(dead_code)]

use std::path::{Path, PathBuf};

pub use test_support::DEFAULT_SOLVER_BLOCK as DEFAULT_SOLVER;

pub fn unique_temp_dir(tag: &str) -> PathBuf {
    test_support::unique_temp_dir("zoxide-laplace", tag)
}

pub fn valid_case_text(solver_block: &str) -> String {
    test_support::pipeline_case_text(solver_block)
}

pub fn write_case(dir: &Path, case_text: &str) -> PathBuf {
    test_support::write_hex_case(dir, [2, 2, 2], case_text)
}
