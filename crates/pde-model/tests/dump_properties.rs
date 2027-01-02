//! Property-based tests for the stable PDE model dump format.

use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp, VectorDecl, VectorId,
};
use proptest::prelude::*;

fn dump_expr() -> BoxedStrategy<PdeExpr> {
    let leaf = prop_oneof![
        (-16i64..=16).prop_map(|raw| PdeExpr::Const(raw as f64 / 4.0)),
        (0u32..=5).prop_map(|id| PdeExpr::FieldRef(FieldId::new(id))),
        prop::collection::vec(0u32..=5, 0..=3)
            .prop_map(|ids| { PdeExpr::FieldTuple(ids.into_iter().map(FieldId::new).collect()) }),
        (0u32..=4).prop_map(|id| PdeExpr::ParamRef(ParamId::new(id))),
        (0u32..=3).prop_map(|id| PdeExpr::VectorRef(VectorId::new(id))),
        (0usize..=4).prop_map(PdeExpr::Index),
    ]
    .boxed();

    leaf.prop_recursive(4, 48, 3, |inner| {
        let unary = inner
            .clone()
            .prop_map(|operand| PdeExpr::Unary(UnaryOp::Neg, Box::new(operand)));
        let binary = (0u8..4, inner.clone(), inner.clone()).prop_map(|(kind, lhs, rhs)| {
            let op = match kind {
                0 => BinaryOp::Add,
                1 => BinaryOp::Sub,
                2 => BinaryOp::Mul,
                _ => BinaryOp::Div,
            };
            PdeExpr::Binary(op, Box::new(lhs), Box::new(rhs))
        });
        let call = (0u8..3, prop::collection::vec(inner, 0..=2)).prop_map(|(kind, args)| {
            let op = match kind {
                0 => OperatorId::Laplacian,
                1 => OperatorId::Div,
                _ => OperatorId::Grad,
            };
            PdeExpr::Call(op, args)
        });
        prop_oneof![unary, binary, call].boxed()
    })
    .boxed()
}

fn dump_model() -> impl Strategy<Value = PdeModel> {
    (1usize..=3, 0usize..=3, 0usize..=2, 0usize..=2).prop_flat_map(
        |(dimension, n_fields, n_vectors, n_params)| {
            let components =
                prop::collection::vec(prop::collection::vec(0u32..=5, 0..=3), n_vectors);
            let equations = prop::collection::vec(dump_expr(), 0..=3);
            (components, equations).prop_map(move |(components, equations)| {
                let fields = (0..n_fields)
                    .map(|index| FieldDecl {
                        id: FieldId::new(index as u32),
                        name: format!("F{index}"),
                        kind: FieldKind::Scalar,
                    })
                    .collect();
                let vectors = components
                    .into_iter()
                    .enumerate()
                    .map(|(index, components)| VectorDecl {
                        id: VectorId::new(index as u32),
                        name: format!("V{index}"),
                        components: components.into_iter().map(FieldId::new).collect(),
                    })
                    .collect();
                let parameters = (0..n_params)
                    .map(|index| ParameterDecl {
                        id: ParamId::new(index as u32),
                        name: format!("P{index}"),
                        ty: ScalarType::F64,
                    })
                    .collect();
                let equations = equations.into_iter().map(Equation::new).collect();
                PdeModel::new(
                    "dump_model",
                    dimension,
                    fields,
                    vectors,
                    parameters,
                    equations,
                )
            })
        },
    )
}

fn render_lookup<'a>(entries: impl IntoIterator<Item = (u32, &'a str)>, id: u32) -> String {
    let name = entries
        .into_iter()
        .find(|(entry_id, _)| *entry_id == id)
        .map(|(_, name)| name)
        .unwrap_or("<undeclared>");
    format!("{name}#{id}")
}

fn field_lookup(model: &PdeModel, id: u32) -> String {
    render_lookup(
        model
            .fields
            .iter()
            .map(|field| (field.id.0, field.name.as_str())),
        id,
    )
}

fn param_lookup(model: &PdeModel, id: u32) -> String {
    render_lookup(
        model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.0, parameter.name.as_str())),
        id,
    )
}

fn vector_lookup(model: &PdeModel, id: u32) -> String {
    render_lookup(
        model
            .vectors
            .iter()
            .map(|vector| (vector.id.0, vector.name.as_str())),
        id,
    )
}

fn binary_symbol(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
    }
}

fn call_name(op: OperatorId) -> &'static str {
    match op {
        OperatorId::Laplacian => "laplacian",
        OperatorId::Div => "div",
        OperatorId::Grad => "grad",
    }
}

fn format_expr(model: &PdeModel, expr: &PdeExpr) -> String {
    match expr {
        PdeExpr::Const(value) => format!("{value:?}"),
        PdeExpr::FieldRef(id) => field_lookup(model, id.0),
        PdeExpr::FieldTuple(ids) => {
            let components: Vec<String> = ids.iter().map(|id| field_lookup(model, id.0)).collect();
            format!("({})", components.join(", "))
        }
        PdeExpr::ParamRef(id) => param_lookup(model, id.0),
        PdeExpr::VectorRef(id) => vector_lookup(model, id.0),
        PdeExpr::Index(index) => format!("{index}"),
        PdeExpr::Unary(UnaryOp::Neg, operand) => format!("-{}", format_expr(model, operand)),
        PdeExpr::Binary(op, lhs, rhs) => format!(
            "({} {} {})",
            format_expr(model, lhs),
            binary_symbol(*op),
            format_expr(model, rhs)
        ),
        PdeExpr::Call(op, args) => {
            let rendered: Vec<String> = args
                .iter()
                .map(|argument| format_expr(model, argument))
                .collect();
            format!("{}({})", call_name(*op), rendered.join(", "))
        }
    }
}

fn expected_dump(model: &PdeModel) -> String {
    let mut output = String::new();
    output.push_str(&format!("name: {}\n", model.name));
    output.push_str(&format!("dimension: {}\n", model.dimension));
    output.push_str(&format!("schema_version: {}\n", model.schema_version));
    output.push_str("fields:\n");
    if model.fields.is_empty() {
        output.push_str("  (none)\n");
    } else {
        for field in &model.fields {
            output.push_str(&format!("  #{} {}: Scalar\n", field.id.0, field.name));
        }
    }
    output.push_str("vectors:\n");
    if model.vectors.is_empty() {
        output.push_str("  (none)\n");
    } else {
        for vector in &model.vectors {
            let components: Vec<String> = vector
                .components
                .iter()
                .map(|component| field_lookup(model, component.0))
                .collect();
            output.push_str(&format!(
                "  #{} {} = ({})\n",
                vector.id.0,
                vector.name,
                components.join(", ")
            ));
        }
    }
    output.push_str("parameters:\n");
    if model.parameters.is_empty() {
        output.push_str("  (none)\n");
    } else {
        for parameter in &model.parameters {
            output.push_str(&format!("  #{} {}: f64\n", parameter.id.0, parameter.name));
        }
    }
    output.push_str("equations:\n");
    if model.equations.is_empty() {
        output.push_str("  (none)\n");
    } else {
        for (index, equation) in model.equations.iter().enumerate() {
            output.push_str(&format!(
                "  [{index}] residual = {}\n",
                format_expr(model, &equation.residual)
            ));
        }
    }
    output
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn dump_matches_reference_formatter_for_generated_models(model in dump_model()) {
        let dump = model.dump();
        prop_assert_eq!(&dump, &expected_dump(&model));
        prop_assert_eq!(&dump, &model.dump());
        prop_assert!(dump.ends_with('\n'));
        prop_assert_eq!(dump.matches('(').count(), dump.matches(')').count());
    }
}

#[test]
fn dump_matches_golden_snapshot_for_all_sections_and_operators() {
    let model = PdeModel::new(
        "golden",
        2,
        vec![
            FieldDecl {
                id: FieldId::new(0),
                name: "T".to_owned(),
                kind: FieldKind::Scalar,
            },
            FieldDecl {
                id: FieldId::new(1),
                name: "U".to_owned(),
                kind: FieldKind::Scalar,
            },
        ],
        vec![VectorDecl {
            id: VectorId::new(0),
            name: "Vec".to_owned(),
            components: vec![FieldId::new(0), FieldId::new(0)],
        }],
        vec![ParameterDecl {
            id: ParamId::new(0),
            name: "nu".to_owned(),
            ty: ScalarType::F64,
        }],
        vec![
            Equation::new(PdeExpr::Unary(
                UnaryOp::Neg,
                Box::new(PdeExpr::Binary(
                    BinaryOp::Mul,
                    Box::new(PdeExpr::FieldRef(FieldId::new(0))),
                    Box::new(PdeExpr::ParamRef(ParamId::new(0))),
                )),
            )),
            Equation::new(PdeExpr::Binary(
                BinaryOp::Sub,
                Box::new(PdeExpr::Call(
                    OperatorId::Div,
                    vec![
                        PdeExpr::FieldRef(FieldId::new(0)),
                        PdeExpr::VectorRef(VectorId::new(0)),
                    ],
                )),
                Box::new(PdeExpr::Call(
                    OperatorId::Laplacian,
                    vec![PdeExpr::FieldRef(FieldId::new(1))],
                )),
            )),
            Equation::new(PdeExpr::Binary(
                BinaryOp::Add,
                Box::new(PdeExpr::FieldRef(FieldId::new(9))),
                Box::new(PdeExpr::ParamRef(ParamId::new(9))),
            )),
            Equation::new(PdeExpr::Binary(
                BinaryOp::Add,
                Box::new(PdeExpr::FieldTuple(vec![FieldId::new(0), FieldId::new(1)])),
                Box::new(PdeExpr::Call(
                    OperatorId::Grad,
                    vec![PdeExpr::FieldRef(FieldId::new(1)), PdeExpr::Index(1)],
                )),
            )),
        ],
    );
    let expected = concat!(
        "name: golden\n",
        "dimension: 2\n",
        "schema_version: 3\n",
        "fields:\n",
        "  #0 T: Scalar\n",
        "  #1 U: Scalar\n",
        "vectors:\n",
        "  #0 Vec = (T#0, T#0)\n",
        "parameters:\n",
        "  #0 nu: f64\n",
        "equations:\n",
        "  [0] residual = -(T#0 * nu#0)\n",
        "  [1] residual = (div(T#0, Vec#0) - laplacian(U#1))\n",
        "  [2] residual = (<undeclared>#9 + <undeclared>#9)\n",
        "  [3] residual = ((T#0, U#1) + grad(U#1, 1))\n",
    );
    assert_eq!(model.dump(), expected);
}
