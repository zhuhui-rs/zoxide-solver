//! Parser, validator and quote-based builder for the pde! macro.

use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp,
};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::parse::{Parse, ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::{braced, parenthesized, Ident, Lit, LitInt, LitStr, Token};

/// Error produced while parsing or validating a pde! model definition.
#[derive(Debug)]
pub struct PdeError {
    message: String,
    span: Span,
}

impl PdeError {
    fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Human-readable diagnostic without location decoration.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Source span associated with this error.
    pub fn span(&self) -> Span {
        self.span
    }

    /// Render the error as a Rust compile_error! token stream.
    pub fn to_compile_error(&self) -> TokenStream {
        syn::Error::new(self.span, self.message.clone()).to_compile_error()
    }
}

impl std::fmt::Display for PdeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for PdeError {}

impl From<syn::Error> for PdeError {
    fn from(error: syn::Error) -> Self {
        Self {
            message: error.to_string(),
            span: error.span(),
        }
    }
}

struct RawModel {
    name: Option<LitStr>,
    dimension: Option<LitInt>,
    fields: Option<Vec<FieldDecl>>,
    parameters: Option<Vec<ParameterDecl>>,
    equation: Option<TokenStream>,
}

impl Parse for RawModel {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut raw = Self {
            name: None,
            dimension: None,
            fields: None,
            parameters: None,
            equation: None,
        };

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => {
                    if raw.name.is_some() {
                        return Err(syn::Error::new(key.span(), "duplicate section `name`"));
                    }
                    input.parse::<Token![=]>()?;
                    raw.name = Some(input.parse()?);
                    input.parse::<Token![;]>()?;
                }
                "dimension" => {
                    if raw.dimension.is_some() {
                        return Err(syn::Error::new(key.span(), "duplicate section `dimension`"));
                    }
                    input.parse::<Token![=]>()?;
                    raw.dimension = Some(input.parse()?);
                    input.parse::<Token![;]>()?;
                }
                "fields" => {
                    if raw.fields.is_some() {
                        return Err(syn::Error::new(key.span(), "duplicate section `fields`"));
                    }
                    raw.fields = Some(parse_fields(input)?);
                }
                "parameters" => {
                    if raw.parameters.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
                            "duplicate section `parameters`",
                        ));
                    }
                    raw.parameters = Some(parse_parameters(input)?);
                }
                "equation" => {
                    if raw.equation.is_some() {
                        return Err(syn::Error::new(key.span(), "duplicate section `equation`"));
                    }
                    let content;
                    braced!(content in input);
                    raw.equation = Some(content.parse()?);
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown top-level item `{other}`"),
                    ));
                }
            }
        }

        Ok(raw)
    }
}

fn parse_fields(input: ParseStream<'_>) -> syn::Result<Vec<FieldDecl>> {
    let content;
    braced!(content in input);
    let mut fields: Vec<FieldDecl> = Vec::new();

    while !content.is_empty() {
        let name: Ident = content.parse()?;
        content.parse::<Token![:]>()?;
        let ty: Ident = content.parse()?;
        if ty != "Scalar" {
            return Err(syn::Error::new(
                ty.span(),
                format!("unsupported field type `{ty}`: only Scalar fields are supported"),
            ));
        }
        let name_text = name.to_string();
        if fields.iter().any(|field| field.name == name_text) {
            return Err(syn::Error::new(
                name.span(),
                format!("duplicate field `{name_text}`"),
            ));
        }
        let id = FieldId::new(fields.len() as u32);
        fields.push(FieldDecl {
            id,
            name: name_text,
            kind: FieldKind::Scalar,
        });
        if !content.is_empty() {
            content.parse::<Token![,]>()?;
        }
    }

    Ok(fields)
}

fn parse_parameters(input: ParseStream<'_>) -> syn::Result<Vec<ParameterDecl>> {
    let content;
    braced!(content in input);
    let mut parameters: Vec<ParameterDecl> = Vec::new();

    while !content.is_empty() {
        let name: Ident = content.parse()?;
        content.parse::<Token![:]>()?;
        let ty: Ident = content.parse()?;
        if ty != "f64" {
            return Err(syn::Error::new(
                ty.span(),
                format!("unsupported parameter type `{ty}`: only f64 parameters are supported"),
            ));
        }
        let name_text = name.to_string();
        if parameters
            .iter()
            .any(|parameter| parameter.name == name_text)
        {
            return Err(syn::Error::new(
                name.span(),
                format!("duplicate parameter `{name_text}`"),
            ));
        }
        let id = ParamId::new(parameters.len() as u32);
        parameters.push(ParameterDecl {
            id,
            name: name_text,
            ty: ScalarType::F64,
        });
        if !content.is_empty() {
            content.parse::<Token![,]>()?;
        }
    }

    Ok(parameters)
}

fn parse_equation_block(
    tokens: TokenStream,
    fields: &[FieldDecl],
) -> Result<Vec<Equation>, PdeError> {
    let parser = |input: ParseStream<'_>| -> syn::Result<Vec<Equation>> {
        let mut equations = Vec::new();
        while !input.is_empty() {
            equations.push(Equation::new(parse_equation(input, fields)?));
        }
        Ok(equations)
    };

    parser.parse2(tokens).map_err(PdeError::from)
}

fn parse_equation(input: ParseStream<'_>, fields: &[FieldDecl]) -> syn::Result<PdeExpr> {
    let lhs = parse_term(input, fields)?;
    if !input.peek(Token![=]) {
        return Err(syn::Error::new(
            input.span(),
            "unsupported equation expression: expected `=` after a single term",
        ));
    }
    input.parse::<Token![=]>()?;
    let rhs = parse_term(input, fields)?;
    input.parse::<Token![;]>()?;
    Ok(PdeExpr::Binary(BinaryOp::Sub, Box::new(lhs), Box::new(rhs)))
}

fn parse_term(input: ParseStream<'_>, fields: &[FieldDecl]) -> syn::Result<PdeExpr> {
    if input.peek(Ident) && input.peek2(syn::token::Paren) {
        let operator: Ident = input.parse()?;
        if operator != "laplacian" {
            return Err(syn::Error::new(
                operator.span(),
                format!("unsupported operator `{operator}`"),
            ));
        }

        let args;
        parenthesized!(args in input);
        let args: Punctuated<Ident, Token![,]> = Punctuated::parse_terminated(&args)?;
        if args.len() != 1 {
            return Err(syn::Error::new(
                operator.span(),
                format!(
                    "laplacian expects exactly 1 field argument, got {}",
                    args.len()
                ),
            ));
        }
        let field_ident = args.first().expect("laplacian arity checked above");
        let field_name = field_ident.to_string();
        let field = fields
            .iter()
            .find(|field| field.name == field_name)
            .ok_or_else(|| {
                syn::Error::new(
                    field_ident.span(),
                    format!("undeclared field `{field_name}` in laplacian(...)"),
                )
            })?;
        return Ok(PdeExpr::Call(
            OperatorId::Laplacian,
            vec![PdeExpr::FieldRef(field.id)],
        ));
    }

    if input.peek(Lit) {
        let literal: Lit = input.parse()?;
        return match literal {
            Lit::Int(value) => Ok(PdeExpr::Const(value.base10_parse::<f64>()?)),
            Lit::Float(value) => Ok(PdeExpr::Const(value.base10_parse::<f64>()?)),
            other => Err(syn::Error::new(
                other.span(),
                "unsupported constant literal".to_owned(),
            )),
        };
    }

    Err(syn::Error::new(
        input.span(),
        "unsupported equation expression term",
    ))
}

/// Parse a pde! model definition from a string.
pub fn parse_pde_str(input: &str) -> Result<PdeModel, PdeError> {
    let tokens: TokenStream = input.parse().map_err(|error: proc_macro2::LexError| {
        PdeError::new(Span::call_site(), error.to_string())
    })?;
    parse_pde_tokens(tokens)
}

/// Parse a pde! model definition from a token stream.
pub fn parse_pde_tokens(tokens: TokenStream) -> Result<PdeModel, PdeError> {
    let raw: RawModel = syn::parse2(tokens)?;
    let name = raw
        .name
        .ok_or_else(|| PdeError::new(Span::call_site(), "missing required section `name`"))?;
    let dimension_lit = raw
        .dimension
        .ok_or_else(|| PdeError::new(Span::call_site(), "missing required section `dimension`"))?;
    let dimension = dimension_lit.base10_parse::<usize>()?;
    let fields = raw
        .fields
        .ok_or_else(|| PdeError::new(Span::call_site(), "missing required section `fields`"))?;
    let parameters = raw.parameters.unwrap_or_default();
    let equation_tokens = raw
        .equation
        .ok_or_else(|| PdeError::new(Span::call_site(), "missing required section `equation`"))?;
    let equations = parse_equation_block(equation_tokens, &fields)?;
    Ok(PdeModel::new(
        name.value(),
        dimension,
        fields,
        parameters,
        equations,
    ))
}

/// Parse a pde! token stream and expand it into PdeModel construction code.
pub fn expand_pde(tokens: TokenStream) -> TokenStream {
    match parse_pde_tokens(tokens) {
        Ok(model) => model_to_tokens(&model),
        Err(error) => error.to_compile_error(),
    }
}

fn model_to_tokens(model: &PdeModel) -> TokenStream {
    let name = &model.name;
    let dimension = model.dimension;
    let schema_version = model.schema_version;
    let fields = model.fields.iter().map(field_to_tokens);
    let parameters = model.parameters.iter().map(parameter_to_tokens);
    let equations = model.equations.iter().map(equation_to_tokens);
    quote! {
        ::pde_model::PdeModel {
            name: ::std::string::String::from(#name),
            dimension: #dimension,
            fields: ::std::vec![#(#fields),*],
            parameters: ::std::vec![#(#parameters),*],
            equations: ::std::vec![#(#equations),*],
            schema_version: #schema_version,
        }
    }
}

fn field_to_tokens(field: &FieldDecl) -> TokenStream {
    let id = field.id.0;
    let name = &field.name;
    let kind = match field.kind {
        FieldKind::Scalar => quote!(::pde_model::FieldKind::Scalar),
    };
    quote! {
        ::pde_model::FieldDecl {
            id: ::pde_model::FieldId::new(#id),
            name: ::std::string::String::from(#name),
            kind: #kind,
        }
    }
}

fn parameter_to_tokens(parameter: &ParameterDecl) -> TokenStream {
    let id = parameter.id.0;
    let name = &parameter.name;
    let ty = match parameter.ty {
        ScalarType::F64 => quote!(::pde_model::ScalarType::F64),
    };
    quote! {
        ::pde_model::ParameterDecl {
            id: ::pde_model::ParamId::new(#id),
            name: ::std::string::String::from(#name),
            ty: #ty,
        }
    }
}

fn equation_to_tokens(equation: &Equation) -> TokenStream {
    let residual = expr_to_tokens(&equation.residual);
    quote!(::pde_model::Equation::new(#residual))
}

fn expr_to_tokens(expr: &PdeExpr) -> TokenStream {
    match expr {
        PdeExpr::Const(value) => quote!(::pde_model::PdeExpr::Const(#value)),
        PdeExpr::FieldRef(id) => {
            let id = id.0;
            quote!(::pde_model::PdeExpr::FieldRef(::pde_model::FieldId::new(#id)))
        }
        PdeExpr::ParamRef(id) => {
            let id = id.0;
            quote!(::pde_model::PdeExpr::ParamRef(::pde_model::ParamId::new(#id)))
        }
        PdeExpr::Unary(operator, operand) => {
            let operator = unary_to_tokens(*operator);
            let operand = expr_to_tokens(operand);
            quote!(
                ::pde_model::PdeExpr::Unary(#operator, ::std::boxed::Box::new(#operand))
            )
        }
        PdeExpr::Binary(operator, lhs, rhs) => {
            let operator = binary_to_tokens(*operator);
            let lhs = expr_to_tokens(lhs);
            let rhs = expr_to_tokens(rhs);
            quote!(
                ::pde_model::PdeExpr::Binary(
                    #operator,
                    ::std::boxed::Box::new(#lhs),
                    ::std::boxed::Box::new(#rhs),
                )
            )
        }
        PdeExpr::Call(operator, args) => {
            let operator = operator_to_tokens(*operator);
            let args = args.iter().map(expr_to_tokens);
            quote!(::pde_model::PdeExpr::Call(#operator, ::std::vec![#(#args),*]))
        }
    }
}

fn unary_to_tokens(operator: UnaryOp) -> TokenStream {
    match operator {
        UnaryOp::Neg => quote!(::pde_model::UnaryOp::Neg),
    }
}

fn binary_to_tokens(operator: BinaryOp) -> TokenStream {
    match operator {
        BinaryOp::Add => quote!(::pde_model::BinaryOp::Add),
        BinaryOp::Sub => quote!(::pde_model::BinaryOp::Sub),
        BinaryOp::Mul => quote!(::pde_model::BinaryOp::Mul),
        BinaryOp::Div => quote!(::pde_model::BinaryOp::Div),
    }
}

fn operator_to_tokens(operator: OperatorId) -> TokenStream {
    match operator {
        OperatorId::Laplacian => quote!(::pde_model::OperatorId::Laplacian),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pde_model::{Equation, FieldDecl, FieldId, FieldKind, ParamId, ParameterDecl, PdeModel};

    #[test]
    fn renders_every_expression_operator_and_parameter_decl() {
        let expr = PdeExpr::Unary(
            UnaryOp::Neg,
            Box::new(PdeExpr::Binary(
                BinaryOp::Add,
                Box::new(PdeExpr::ParamRef(ParamId::new(0))),
                Box::new(PdeExpr::Binary(
                    BinaryOp::Mul,
                    Box::new(PdeExpr::Const(2.0)),
                    Box::new(PdeExpr::Binary(
                        BinaryOp::Div,
                        Box::new(PdeExpr::FieldRef(FieldId::new(0))),
                        Box::new(PdeExpr::Const(3.0)),
                    )),
                )),
            )),
        );
        let model = PdeModel::new(
            "render_all",
            3,
            vec![FieldDecl {
                id: FieldId::new(0),
                name: "U".to_owned(),
                kind: FieldKind::Scalar,
            }],
            vec![ParameterDecl {
                id: ParamId::new(0),
                name: "c".to_owned(),
                ty: ScalarType::F64,
            }],
            vec![Equation::new(expr)],
        );

        let rendered = model_to_tokens(&model).to_string();
        assert!(rendered.contains("ParameterDecl"));
        assert!(rendered.contains("ScalarType :: F64"));
        assert!(rendered.contains("UnaryOp :: Neg"));
        assert!(rendered.contains("BinaryOp :: Add"));
        assert!(rendered.contains("BinaryOp :: Mul"));
        assert!(rendered.contains("BinaryOp :: Div"));
        assert!(rendered.contains("ParamRef"));
    }
}
