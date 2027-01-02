//! Property-based tests for the PDE DSL parser.

use pde_front::{parse_pde_str, parse_pde_tokens};
use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, VectorDecl, VectorId,
};
use proc_macro2::TokenStream;
use proptest::prelude::*;

fn binary_op_strategy() -> impl Strategy<Value = BinaryOp> {
    (0u8..4).prop_map(|kind| match kind {
        0 => BinaryOp::Add,
        1 => BinaryOp::Sub,
        2 => BinaryOp::Mul,
        _ => BinaryOp::Div,
    })
}

fn expression_strategy(
    n_fields: usize,
    n_params: usize,
    has_vector: bool,
) -> BoxedStrategy<PdeExpr> {
    let leaf = (0usize..(n_fields + n_params + 1), 0i64..=64)
        .prop_map(move |(kind, raw)| {
            if kind < n_fields {
                PdeExpr::FieldRef(FieldId::new(kind as u32))
            } else if kind < n_fields + n_params {
                PdeExpr::ParamRef(ParamId::new((kind - n_fields) as u32))
            } else {
                PdeExpr::Const(raw as f64 / 4.0)
            }
        })
        .boxed();

    leaf.prop_recursive(4, 48, 3, move |inner| {
        let binary = (binary_op_strategy(), inner.clone(), inner.clone())
            .prop_map(|(op, lhs, rhs)| PdeExpr::Binary(op, Box::new(lhs), Box::new(rhs)));
        let laplacian = (0usize..n_fields).prop_map(move |field| {
            PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(FieldId::new(field as u32))],
            )
        });
        if has_vector {
            let div = (0usize..n_fields).prop_map(move |field| {
                PdeExpr::Call(
                    OperatorId::Div,
                    vec![
                        PdeExpr::FieldRef(FieldId::new(field as u32)),
                        PdeExpr::VectorRef(VectorId::new(0)),
                    ],
                )
            });
            prop_oneof![binary, laplacian, div].boxed()
        } else {
            prop_oneof![binary, laplacian].boxed()
        }
    })
    .boxed()
}

fn binary_symbol(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
    }
}

fn render_expr(expr: &PdeExpr) -> String {
    match expr {
        PdeExpr::Const(value) => format!("{value:?}"),
        PdeExpr::FieldRef(id) => format!("F{}", id.0),
        PdeExpr::ParamRef(id) => format!("P{}", id.0),
        PdeExpr::VectorRef(id) => format!("V{}", id.0),
        PdeExpr::Unary(_, operand) => format!("-{}", render_expr(operand)),
        PdeExpr::Binary(op, lhs, rhs) => format!(
            "({} {} {})",
            render_expr(lhs),
            binary_symbol(*op),
            render_expr(rhs)
        ),
        PdeExpr::Call(OperatorId::Laplacian, args) => {
            format!("laplacian({})", render_expr(&args[0]))
        }
        PdeExpr::Call(OperatorId::Div, args) => {
            let PdeExpr::VectorRef(vector_id) = &args[1] else {
                unreachable!("generated div calls always reference a vector group")
            };
            format!("div({}, V{})", render_expr(&args[0]), vector_id.0)
        }
    }
}

fn model_source(
    n_fields: usize,
    n_params: usize,
    vector_components: &[usize],
    lhs: &PdeExpr,
    rhs: &PdeExpr,
) -> String {
    let mut source = String::from("name = \"generated\";\ndimension = 3;\nfields {\n");
    for index in 0..n_fields {
        source.push_str(&format!("    F{index}: Scalar,\n"));
    }
    source.push_str("}\nvectors {\n");
    if !vector_components.is_empty() {
        let rendered: Vec<String> = vector_components
            .iter()
            .map(|index| format!("F{index}"))
            .collect();
        source.push_str(&format!("    V0 = ({}),\n", rendered.join(", ")));
    }
    source.push_str("}\nparameters {\n");
    for index in 0..n_params {
        source.push_str(&format!("    P{index}: f64,\n"));
    }
    source.push_str("}\nequation {\n    ");
    source.push_str(&render_expr(lhs));
    source.push_str(" = ");
    source.push_str(&render_expr(rhs));
    source.push_str(";\n}\n");
    source
}

fn generated_model_case() -> impl Strategy<Value = (String, PdeModel)> {
    (3usize..=5, 0usize..=3, any::<bool>()).prop_flat_map(|(n_fields, n_params, has_vector)| {
        let components = if has_vector {
            prop::collection::vec(0usize..n_fields, 3).boxed()
        } else {
            Just(Vec::new()).boxed()
        };
        let lhs = expression_strategy(n_fields, n_params, has_vector);
        let rhs = expression_strategy(n_fields, n_params, has_vector);
        (components, lhs, rhs).prop_map(move |(components, lhs, rhs)| {
            let fields = (0..n_fields)
                .map(|index| FieldDecl {
                    id: FieldId::new(index as u32),
                    name: format!("F{index}"),
                    kind: FieldKind::Scalar,
                })
                .collect();
            let vectors = if has_vector {
                vec![VectorDecl {
                    id: VectorId::new(0),
                    name: "V0".to_owned(),
                    components: components
                        .iter()
                        .map(|&index| FieldId::new(index as u32))
                        .collect(),
                }]
            } else {
                Vec::new()
            };
            let parameters = (0..n_params)
                .map(|index| ParameterDecl {
                    id: ParamId::new(index as u32),
                    name: format!("P{index}"),
                    ty: ScalarType::F64,
                })
                .collect();
            let source = model_source(n_fields, n_params, &components, &lhs, &rhs);
            let residual = PdeExpr::Binary(BinaryOp::Sub, Box::new(lhs), Box::new(rhs));
            let expected = PdeModel::new(
                "generated",
                3,
                fields,
                vectors,
                parameters,
                vec![Equation::new(residual)],
            );
            (source, expected)
        })
    })
}

fn atom_expr() -> impl Strategy<Value = (String, PdeExpr)> {
    prop_oneof![
        (0usize..3).prop_map(|index| {
            (
                format!("F{index}"),
                PdeExpr::FieldRef(FieldId::new(index as u32)),
            )
        }),
        Just(("P0".to_owned(), PdeExpr::ParamRef(ParamId::new(0)),)),
        (0i64..=16).prop_map(|raw| {
            let value = raw as f64 / 4.0;
            (format!("{value:?}"), PdeExpr::Const(value))
        }),
    ]
}

type PrecedenceCase = (Vec<Vec<(String, PdeExpr)>>, Vec<u8>, Vec<u8>);

fn precedence_case() -> impl Strategy<Value = PrecedenceCase> {
    (2usize..=4).prop_flat_map(|n_terms| {
        let terms = prop::collection::vec(
            (1usize..=3).prop_flat_map(|n_factors| prop::collection::vec(atom_expr(), n_factors)),
            n_terms,
        );
        terms.prop_flat_map(move |terms| {
            let factor_ops: usize = terms.iter().map(|term| term.len().saturating_sub(1)).sum();
            (
                Just(terms),
                prop::collection::vec(0u8..2, factor_ops),
                prop::collection::vec(0u8..2, n_terms - 1),
            )
        })
    })
}

fn malformed_case(mutation: usize) -> (String, &'static str) {
    let source = |fields: &str, vectors: &str, parameters: &str, equation: &str| {
        format!(
            "name = \"m\";\ndimension = 3;\nfields {{ {fields} }}\nvectors {{ {vectors} }}\nparameters {{ {parameters} }}\nequation {{ {equation} }}\n"
        )
    };
    let base_fields = "F0: Scalar, F1: Scalar, F2: Scalar,";
    let base_vectors = "V0 = (F0, F1, F2),";
    let base_parameters = "P0: f64,";
    let base_equation = "laplacian(F0) = 0;";
    match mutation {
        0 => (
            source(
                "F0: Scalar, F0: Scalar, F1: Scalar, F2: Scalar,",
                base_vectors,
                base_parameters,
                base_equation,
            ),
            "duplicate",
        ),
        1 => (
            source(
                "F0: Vector, F1: Scalar, F2: Scalar,",
                base_vectors,
                base_parameters,
                base_equation,
            ),
            "unsupported",
        ),
        2 => (
            source(base_fields, base_vectors, "P0: i32,", base_equation),
            "unsupported",
        ),
        3 => (
            source(
                base_fields,
                base_vectors,
                "P0: f64, P0: f64,",
                base_equation,
            ),
            "duplicate",
        ),
        4 => (
            source(
                base_fields,
                "V0 = (F0, F1),",
                base_parameters,
                base_equation,
            ),
            "components",
        ),
        5 => (
            source(
                base_fields,
                "V0 = (F0, F1, F9),",
                base_parameters,
                base_equation,
            ),
            "undeclared",
        ),
        6 => (
            source(
                base_fields,
                base_vectors,
                base_parameters,
                "div(F0, F1) = 0;",
            ),
            "vector group",
        ),
        7 => (
            source(
                base_fields,
                base_vectors,
                base_parameters,
                "div(F0, V9) = 0;",
            ),
            "undeclared",
        ),
        8 => (
            source(
                base_fields,
                base_vectors,
                base_parameters,
                "laplacian(F0, F1) = 0;",
            ),
            "exactly 1",
        ),
        9 => (
            source(base_fields, base_vectors, base_parameters, "div(F0) = 0;"),
            "exactly 2",
        ),
        10 => (
            source(base_fields, base_vectors, base_parameters, "grad(F0) = 0;"),
            "unsupported operator",
        ),
        11 => (
            source(
                base_fields,
                base_vectors,
                base_parameters,
                "laplacian(F9) = 0;",
            ),
            "undeclared field",
        ),
        12 => (
            source(
                base_fields,
                base_vectors,
                base_parameters,
                "laplacian(F0) 0;",
            ),
            "expected",
        ),
        _ => (
            source(base_fields, base_vectors, base_parameters, "(F0 F1) = 0;"),
            "trailing",
        ),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn generated_models_parse_roundtrip((source, expected) in generated_model_case()) {
        let parsed = parse_pde_str(&source).expect("generated model must parse");
        prop_assert_eq!(&parsed, &expected);
        let tokens: TokenStream = source
            .parse()
            .expect("generated model must tokenize");
        let parsed_tokens =
            parse_pde_tokens(tokens).expect("generated token stream must parse");
        prop_assert_eq!(&parsed_tokens, &expected);
    }

    #[test]
    fn unparenthesized_expressions_follow_precedence_and_left_associativity(
        (terms, factor_ops, add_ops) in precedence_case(),
    ) {
        let mut factor_cursor = 0;
        let mut term_exprs = Vec::new();
        let mut term_sources = Vec::new();
        for term in &terms {
            let (first_source, first_expr) = term[0].clone();
            let mut expr = first_expr;
            let mut source = first_source;
            for (atom_source, atom_expr) in term.iter().skip(1) {
                let is_div = factor_ops[factor_cursor] == 1;
                factor_cursor += 1;
                let op = if is_div { BinaryOp::Div } else { BinaryOp::Mul };
                expr = PdeExpr::Binary(op, Box::new(expr), Box::new(atom_expr.clone()));
                source = format!(
                    "{} {} {}",
                    source,
                    if is_div { "/" } else { "*" },
                    atom_source
                );
            }
            term_exprs.push(expr);
            term_sources.push(source);
        }
        let mut expected_expr = term_exprs[0].clone();
        let mut source = term_sources[0].clone();
        for index in 1..term_exprs.len() {
            let is_sub = add_ops[index - 1] == 1;
            let op = if is_sub { BinaryOp::Sub } else { BinaryOp::Add };
            expected_expr = PdeExpr::Binary(
                op,
                Box::new(expected_expr),
                Box::new(term_exprs[index].clone()),
            );
            source = format!(
                "{} {} {}",
                source,
                if is_sub { "-" } else { "+" },
                term_sources[index]
            );
        }
        let model_source = format!(
            "name = \"precedence\";\ndimension = 3;\nfields {{ F0: Scalar, F1: Scalar, F2: Scalar, }}\nparameters {{ P0: f64, }}\nequation {{ {source} = 0; }}\n"
        );
        let parsed = parse_pde_str(&model_source).expect("precedence model must parse");
        let expected = PdeExpr::Binary(
            BinaryOp::Sub,
            Box::new(expected_expr),
            Box::new(PdeExpr::Const(0.0)),
        );
        prop_assert_eq!(&parsed.equations[0].residual, &expected);
    }

    #[test]
    fn malformed_sources_return_structured_errors(mutation in 0usize..14) {
        let (source, needle) = malformed_case(mutation);
        let err = parse_pde_str(&source).expect_err("malformed model must be rejected");
        prop_assert!(
            err.message().to_ascii_lowercase().contains(needle),
            "mutation {mutation}: expected {needle:?} in error: {}",
            err.message()
        );
    }
}
