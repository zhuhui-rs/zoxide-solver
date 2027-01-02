#![allow(dead_code)]

use pde_front::parse_pde_str;

pub fn named_model_text(name: &str, fields: &str, parameters: &str, equation: &str) -> String {
    format!(
        "name = \"{name}\";\ndimension = 3;\nfields {{ {fields} }}\nparameters {{ {parameters} }}\nequation {{ {equation} }}\n"
    )
}

pub fn model_text(fields: &str, parameters: &str, equation: &str) -> String {
    named_model_text("m", fields, parameters, equation)
}

pub fn expect_parse_error(input: &str, needle: &str) {
    let err = parse_pde_str(input).expect_err("model must be rejected");
    let message = err.message().to_ascii_lowercase();
    assert!(
        message.contains(&needle.to_ascii_lowercase()),
        "message: {}",
        err.message()
    );
}
