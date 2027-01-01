#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mesh_core::MeshData;
use mesh_gen::{generate_hex_box, HexParams};
use mesh_toml::write_mesh_toml_file;

pub use test_support::DEFAULT_SOLVER_BLOCK as DEFAULT_SOLVER;

pub fn unique_temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "zoxide-laplace-{tag}-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

pub fn valid_case_text(solver_block: &str) -> String {
    test_support::pipeline_case_text(solver_block)
}

pub fn write_case(dir: &Path, case_text: &str) -> PathBuf {
    let mesh: MeshData = generate_hex_box(&HexParams::cube(2)).expect("mesh generation");
    write_mesh_toml_file(dir.join("cube.toml"), &mesh).expect("write mesh");
    let case_path = dir.join("case.toml");
    fs::write(&case_path, case_text).expect("write case");
    case_path
}
