//! Stable human-readable dump for PDE models (Equation View style).

use crate::{
    BinaryOp, FieldId, FieldKind, OperatorId, ParamId, PdeExpr, PdeModel, ScalarType, UnaryOp,
    VectorId,
};

impl PdeModel {
    /// Render a deterministic human-readable dump of the model.
    pub fn dump(&self) -> String {
        let mut output = String::new();
        output.push_str(&format!("name: {}\n", self.name));
        output.push_str(&format!("dimension: {}\n", self.dimension));
        output.push_str(&format!("schema_version: {}\n", self.schema_version));

        output.push_str("fields:\n");
        if self.fields.is_empty() {
            output.push_str("  (none)\n");
        } else {
            for field in &self.fields {
                let kind = match field.kind {
                    FieldKind::Scalar => "Scalar",
                };
                output.push_str(&format!("  #{} {}: {}\n", field.id.0, field.name, kind));
            }
        }

        output.push_str("vectors:\n");
        if self.vectors.is_empty() {
            output.push_str("  (none)\n");
        } else {
            for vector in &self.vectors {
                let components: Vec<String> = vector
                    .components
                    .iter()
                    .map(|component| field_label(self, *component))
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
        if self.parameters.is_empty() {
            output.push_str("  (none)\n");
        } else {
            for parameter in &self.parameters {
                let ty = match parameter.ty {
                    ScalarType::F64 => "f64",
                };
                output.push_str(&format!(
                    "  #{} {}: {}\n",
                    parameter.id.0, parameter.name, ty
                ));
            }
        }

        output.push_str("equations:\n");
        if self.equations.is_empty() {
            output.push_str("  (none)\n");
        } else {
            for (index, equation) in self.equations.iter().enumerate() {
                output.push_str(&format!(
                    "  [{}] residual = {}\n",
                    index,
                    format_expr(self, &equation.residual)
                ));
            }
        }

        output
    }
}

fn format_expr(model: &PdeModel, expr: &PdeExpr) -> String {
    match expr {
        PdeExpr::Const(value) => format!("{value:?}"),
        PdeExpr::FieldRef(id) => field_label(model, *id),
        PdeExpr::ParamRef(id) => param_label(model, *id),
        PdeExpr::VectorRef(id) => vector_label(model, *id),
        PdeExpr::Unary(operator, operand) => {
            format!("{}{}", unary_symbol(*operator), format_expr(model, operand))
        }
        PdeExpr::Binary(operator, lhs, rhs) => format!(
            "({} {} {})",
            format_expr(model, lhs),
            binary_symbol(*operator),
            format_expr(model, rhs)
        ),
        PdeExpr::Call(operator, args) => {
            let rendered: Vec<String> = args
                .iter()
                .map(|argument| format_expr(model, argument))
                .collect();
            format!("{}({})", call_name(*operator), rendered.join(", "))
        }
    }
}

fn field_label(model: &PdeModel, id: FieldId) -> String {
    let name = model
        .fields
        .iter()
        .find(|field| field.id == id)
        .map(|field| field.name.as_str())
        .unwrap_or("<undeclared>");
    format!("{name}#{}", id.0)
}

fn param_label(model: &PdeModel, id: ParamId) -> String {
    let name = model
        .parameters
        .iter()
        .find(|parameter| parameter.id == id)
        .map(|parameter| parameter.name.as_str())
        .unwrap_or("<undeclared>");
    format!("{name}#{}", id.0)
}

fn vector_label(model: &PdeModel, id: VectorId) -> String {
    let name = model
        .vectors
        .iter()
        .find(|vector| vector.id == id)
        .map(|vector| vector.name.as_str())
        .unwrap_or("<undeclared>");
    format!("{name}#{}", id.0)
}

fn unary_symbol(operator: UnaryOp) -> &'static str {
    match operator {
        UnaryOp::Neg => "-",
    }
}

fn binary_symbol(operator: BinaryOp) -> &'static str {
    match operator {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
    }
}

fn call_name(operator: OperatorId) -> &'static str {
    match operator {
        OperatorId::Laplacian => "laplacian",
        OperatorId::Div => "div",
    }
}
