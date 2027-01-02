//! Stable human-readable dump for PDE models (Equation View style).

use crate::{BinaryOp, FieldKind, OperatorId, PdeExpr, PdeModel, ScalarType, UnaryOp};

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
                    .map(|component| {
                        lookup_name(&self.fields, component.0, |f| (f.id.0, f.name.as_str()))
                    })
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
        PdeExpr::FieldRef(id) => lookup_name(&model.fields, id.0, |f| (f.id.0, f.name.as_str())),
        PdeExpr::FieldTuple(ids) => {
            let components: Vec<String> = ids
                .iter()
                .map(|id| lookup_name(&model.fields, id.0, |f| (f.id.0, f.name.as_str())))
                .collect();
            format!("({})", components.join(", "))
        }
        PdeExpr::ParamRef(id) => {
            lookup_name(&model.parameters, id.0, |p| (p.id.0, p.name.as_str()))
        }
        PdeExpr::VectorRef(id) => lookup_name(&model.vectors, id.0, |v| (v.id.0, v.name.as_str())),
        PdeExpr::Index(index) => format!("{index}"),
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

fn lookup_name<'a, T>(items: &'a [T], id: u32, entry: impl Fn(&'a T) -> (u32, &'a str)) -> String {
    let name = items
        .iter()
        .map(entry)
        .find(|(entry_id, _)| *entry_id == id)
        .map(|(_, name)| name)
        .unwrap_or("<undeclared>");
    format!("{name}#{id}")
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
        OperatorId::Grad => "grad",
    }
}
