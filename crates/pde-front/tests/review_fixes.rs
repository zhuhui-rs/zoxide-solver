use pde_front::parse_pde_str;

fn expect_error(input: &str, needle: &str) {
    let err = parse_pde_str(input).expect_err("model must be rejected");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(&needle.to_ascii_lowercase()),
        "message: {}",
        err.message()
    );
}

#[test]
fn rejects_duplicate_top_level_sections() {
    let cases = [
        (
            "name",
            r#"name = "a"; name = "b"; dimension = 3; fields { U: Scalar } equation { laplacian(U) = 0; }"#,
        ),
        (
            "dimension",
            r#"name = "a"; dimension = 3; dimension = 4; fields { U: Scalar } equation { laplacian(U) = 0; }"#,
        ),
        (
            "fields",
            r#"name = "a"; dimension = 3; fields { U: Scalar } fields { V: Scalar } equation { laplacian(U) = 0; }"#,
        ),
        (
            "parameters",
            r#"name = "a"; dimension = 3; fields { U: Scalar } parameters { } parameters { } equation { laplacian(U) = 0; }"#,
        ),
        (
            "equation",
            r#"name = "a"; dimension = 3; fields { U: Scalar } equation { laplacian(U) = 0; } equation { laplacian(U) = 0; }"#,
        ),
    ];
    for (section, input) in cases {
        let err = parse_pde_str(input).expect_err("duplicate section must be rejected");
        let message = err.message().to_ascii_lowercase();
        assert!(
            message.contains("duplicate") && message.contains(section),
            "{section}: {}",
            err.message()
        );
    }
}

#[test]
fn rejects_duplicate_field_names() {
    expect_error(
        r#"name = "a"; dimension = 3; fields { U: Scalar, U: Scalar } equation { laplacian(U) = 0; }"#,
        "duplicate",
    );
}

#[test]
fn rejects_duplicate_parameter_names() {
    expect_error(
        r#"name = "a"; dimension = 3; fields { U: Scalar } parameters { k: f64, k: f64 } equation { laplacian(U) = 0; }"#,
        "duplicate",
    );
}
