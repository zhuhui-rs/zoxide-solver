mod common;
use common::{assert_block, assert_signature, block, expand_item, expect_rejected, signature};

const SPMV_BODY: &str = r#"for c in cells() {
        let mut sum: f64 = 0.0;
        for k in row_offsets[c]..row_offsets[c + 1] {
            sum += values[k] * x[col_indices[k]];
        }
        y[c] = sum;
    }"#;

#[test]
fn expands_spmv_with_nested_range_loop_and_locals() {
    let source = format!(
        r#"
fn spmv(
    row_offsets: &IndexArray,
    col_indices: &IndexArray,
    values: &Matrix<f64>,
    x: &CellField<f64>,
    y: &mut CellField<f64>,
) {{
    {SPMV_BODY}
}}
"#
    );
    let item = expand_item(&source);
    assert_signature(
        &item,
        &signature("fn spmv(cells: std::ops::Range<usize>, row_offsets: &[usize], col_indices: &[usize], values: &[f64], x: &[f64], y: &mut [f64])"),
    );
    let expected_body = SPMV_BODY.replace("cells()", "cells");
    assert_block(&item, &block(&format!("{{ {expected_body} }}")));
}

#[test]
fn expands_reduction_dot_kernel() {
    let item = expand_item(
        r#"
fn dot(
    a: &CellField<f64>,
    b: &CellField<f64>,
    sum: &mut Reduce<f64, Sum>,
) {
    for c in cells() {
        sum += a[c] * b[c];
    }
}
"#,
    );
    assert_signature(
        &item,
        &signature("fn dot(cells: std::ops::Range<usize>, a: &[f64], b: &[f64], sum: &mut f64)"),
    );
    assert_block(&item, &block("{ for c in cells { *sum += a[c] * b[c]; } }"));
}

#[test]
fn expands_internal_face_kernel() {
    let item = expand_item(include_str!("fixtures/internal_face_flux.kernel"));
    assert_signature(
        &item,
        &signature("fn internal_face_flux(internal_faces: std::ops::Range<usize>, owner: &[usize], neighbour: &[usize], conductance: &[f64], phi: &[f64], flux: &mut [f64])"),
    );
    assert_block(
        &item,
        &block("{ for f in internal_faces { let o: usize = owner[f]; let n: usize = neighbour[f]; flux[f] = conductance[f] * (phi[n] - phi[o]); } }"),
    );
}

#[test]
fn expands_boundary_face_assembly_kernel_with_mutable_matrix() {
    let item = expand_item(include_str!("fixtures/assemble_dirichlet.kernel"));
    assert_signature(
        &item,
        &signature("fn assemble_dirichlet(boundary_faces: std::ops::Range<usize>, owner: &[usize], conductance: &[f64], boundary_value: &[f64], diag_slot: &[usize], values: &mut [f64], rhs: &mut [f64])"),
    );
    assert_block(
        &item,
        &block("{ for f in boundary_faces { let o: usize = owner[f]; let g: f64 = conductance[f]; values[diag_slot[o]] += g; rhs[o] += g * boundary_value[f]; } }"),
    );
}

#[test]
fn rejects_invalid_reduction_usage() {
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>, sum: &mut Reduce<f64, Sum>) {
    for c in cells() {
        sum -= x[c];
    }
}
"#,
        "reduction",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>, out: &mut CellField<f64>, sum: &mut Reduce<f64, Sum>) {
    for c in cells() {
        out[c] = sum;
    }
}
"#,
        "reduction",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>, sum: &mut Reduce<f64, Sum>) {
    for c in cells() {
        sum = 1.0;
    }
}
"#,
        "reduction",
    );
}

#[test]
fn rejects_invalid_local_declarations_and_assignments() {
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>) {
    for c in cells() {
        let v = x[c];
    }
}
"#,
        "type",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>) {
    for c in cells() {
        let v: bool = true;
    }
}
"#,
        "type",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>) {
    for c in cells() {
        let v: f64 = 0.0;
        v = 1.0;
    }
}
"#,
        "immutable",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>) {
    for c in cells() {
        let (a, b): f64 = 0.0;
    }
}
"#,
        "pattern",
    );
}

#[test]
fn rejects_invalid_nested_loops() {
    let base = "fn bad(x: &CellField<f64>, out: &mut CellField<f64>) { for c in cells() { BODY } }";
    for (body, needle) in [
        ("for k in 0..=1 { out[c] = x[c]; }", "range"),
        ("for k in .. { out[c] = x[c]; }", "range"),
        ("for k in cells() { out[c] = x[c]; }", "range"),
        ("for _ in 0..1 { out[c] = x[c]; }", "loop variable"),
    ] {
        let input = base.replace("BODY", body);
        expect_rejected(&input, needle);
    }
}

#[test]
fn rejects_view_reads_and_writes_with_invalid_modes() {
    expect_rejected(
        r#"
fn bad(values: &Matrix<f64>) {
    for c in cells() {
        values[c] += 1.0;
    }
}
"#,
        "read-only",
    );
    expect_rejected(
        r#"
fn bad(x: &CellField<f64>, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = x;
    }
}
"#,
        "must be indexed",
    );
}

#[test]
fn rejects_index_array_read_without_index() {
    expect_rejected(
        r#"
fn bad(offsets: &IndexArray, out: &mut CellField<f64>) {
    for c in cells() {
        out[c] = offsets;
    }
}
"#,
        "must be indexed",
    );
}
