//! Parser, validator and quote-based builder for the pde! macro.

use pde_model::{
    BinaryOp, Equation, FieldDecl, FieldId, FieldKind, OperatorId, ParamId, ParameterDecl, PdeExpr,
    PdeModel, ScalarType, UnaryOp, VectorDecl, VectorId,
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

/// Unvalidated vector group declaration as written in the model source.
struct RawVector {
    name: Ident,
    components: Vec<Ident>,
}

struct RawModel {
    name: Option<LitStr>,
    dimension: Option<LitInt>,
    fields: Option<Vec<FieldDecl>>,
    vectors: Option<Vec<RawVector>>,
    parameters: Option<Vec<ParameterDecl>>,
    equation: Option<TokenStream>,
}

impl Parse for RawModel {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut raw = Self {
            name: None,
            dimension: None,
            fields: None,
            vectors: None,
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
                "vectors" => {
                    if raw.vectors.is_some() {
                        return Err(syn::Error::new(key.span(), "duplicate section `vectors`"));
                    }
                    raw.vectors = Some(parse_vectors_block(input)?);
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

/// Parse the `vectors { U = (Ux, Uy, Uz), ... }` section (resolution deferred).
fn parse_vectors_block(input: ParseStream<'_>) -> syn::Result<Vec<RawVector>> {
    let content;
    braced!(content in input);
    let mut vectors: Vec<RawVector> = Vec::new();
    while !content.is_empty() {
        let name: Ident = content.parse()?;
        content.parse::<Token![=]>()?;
        let inner;
        parenthesized!(inner in content);
        let components: Vec<Ident> = Punctuated::<Ident, Token![,]>::parse_terminated(&inner)?
            .into_iter()
            .collect();
        if vectors.iter().any(|vector| vector.name == name) {
            return Err(syn::Error::new(name.span(), "duplicate vector group"));
        }
        vectors.push(RawVector { name, components });
        if !content.is_empty() {
            content.parse::<Token![,]>()?;
        }
    }
    Ok(vectors)
}

/// Resolve raw vector declarations against declared fields and the dimension.
fn resolve_vectors(
    raw: Vec<RawVector>,
    fields: &[FieldDecl],
    dimension: usize,
) -> Result<Vec<VectorDecl>, PdeError> {
    let mut vectors = Vec::with_capacity(raw.len());
    for raw_vector in raw {
        if raw_vector.components.len() != dimension {
            return Err(PdeError::new(
                raw_vector.name.span(),
                format!(
                    "vector group `{}` must have {dimension} components, got {}",
                    raw_vector.name,
                    raw_vector.components.len()
                ),
            ));
        }
        let mut components = Vec::with_capacity(dimension);
        for component in &raw_vector.components {
            let field = fields
                .iter()
                .find(|field| *component == field.name)
                .ok_or_else(|| {
                    PdeError::new(
                        component.span(),
                        format!("undeclared field `{component}` in vector group"),
                    )
                })?;
            components.push(field.id);
        }
        let id = VectorId::new(vectors.len() as u32);
        vectors.push(VectorDecl {
            id,
            name: raw_vector.name.to_string(),
            components,
        });
    }
    Ok(vectors)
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

/// Name-resolution context for equation parsing.
struct ParseContext<'a> {
    fields: &'a [FieldDecl],
    vectors: &'a [VectorDecl],
    parameters: &'a [ParameterDecl],
}

fn parse_equation_block(
    tokens: TokenStream,
    context: &ParseContext<'_>,
) -> Result<Vec<Equation>, PdeError> {
    let parser = |input: ParseStream<'_>| -> syn::Result<Vec<Equation>> {
        let mut equations = Vec::new();
        while !input.is_empty() {
            equations.push(Equation::new(parse_equation(input, context)?));
        }
        Ok(equations)
    };

    parser.parse2(tokens).map_err(PdeError::from)
}

fn parse_equation(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let lhs = parse_expr(input, context)?;
    if !input.peek(Token![=]) {
        return Err(syn::Error::new(
            input.span(),
            "unsupported equation expression: expected `=`",
        ));
    }
    input.parse::<Token![=]>()?;
    let rhs = parse_expr(input, context)?;
    input.parse::<Token![;]>()?;
    Ok(PdeExpr::Binary(BinaryOp::Sub, Box::new(lhs), Box::new(rhs)))
}

/// Additive precedence level: `term (('+' | '-') term)*`.
fn parse_expr(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let mut lhs = parse_term_expr(input, context)?;
    loop {
        if input.peek(Token![+]) {
            input.parse::<Token![+]>()?;
            let rhs = parse_term_expr(input, context)?;
            lhs = PdeExpr::Binary(BinaryOp::Add, Box::new(lhs), Box::new(rhs));
        } else if input.peek(Token![-]) {
            input.parse::<Token![-]>()?;
            let rhs = parse_term_expr(input, context)?;
            lhs = PdeExpr::Binary(BinaryOp::Sub, Box::new(lhs), Box::new(rhs));
        } else {
            break;
        }
    }
    Ok(lhs)
}

/// Multiplicative precedence level: `factor (('*' | '/') factor)*`.
fn parse_term_expr(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let mut lhs = parse_factor(input, context)?;
    loop {
        if input.peek(Token![*]) {
            input.parse::<Token![*]>()?;
            let rhs = parse_factor(input, context)?;
            lhs = PdeExpr::Binary(BinaryOp::Mul, Box::new(lhs), Box::new(rhs));
        } else if input.peek(Token![/]) {
            input.parse::<Token![/]>()?;
            let rhs = parse_factor(input, context)?;
            lhs = PdeExpr::Binary(BinaryOp::Div, Box::new(lhs), Box::new(rhs));
        } else {
            break;
        }
    }
    Ok(lhs)
}

fn parse_factor(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    if input.peek(syn::token::Paren) {
        let content;
        parenthesized!(content in input);
        let expr = parse_expr(&content, context)?;
        if !content.is_empty() {
            return Err(syn::Error::new(
                content.span(),
                "unsupported equation expression: unexpected trailing tokens after parenthesized expression",
            ));
        }
        return Ok(expr);
    }
    if input.peek(Ident) && input.peek2(syn::token::Paren) {
        return parse_operator_call(input, context);
    }
    if input.peek(Ident) {
        let ident: Ident = input.parse()?;
        let name = ident.to_string();
        if let Some(field) = context.fields.iter().find(|field| field.name == name) {
            return Ok(PdeExpr::FieldRef(field.id));
        }
        if let Some(parameter) = context
            .parameters
            .iter()
            .find(|parameter| parameter.name == name)
        {
            return Ok(PdeExpr::ParamRef(parameter.id));
        }
        return Err(syn::Error::new(
            ident.span(),
            format!("undeclared identifier `{name}`"),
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

fn parse_operator_call(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let operator: Ident = input.parse()?;
    let args;
    parenthesized!(args in input);
    let args: Punctuated<Ident, Token![,]> = Punctuated::parse_terminated(&args)?;
    match operator.to_string().as_str() {
        "laplacian" => {
            if args.len() != 1 {
                return Err(syn::Error::new(
                    operator.span(),
                    format!(
                        "laplacian expects exactly 1 field argument, got {}",
                        args.len()
                    ),
                ));
            }
            let argument = args.first().expect("laplacian arity checked above");
            let field = resolve_field(context, argument, "laplacian")?;
            Ok(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(field.id)],
            ))
        }
        "div" => {
            if args.len() != 2 {
                return Err(syn::Error::new(
                    operator.span(),
                    format!("div expects exactly 2 arguments, got {}", args.len()),
                ));
            }
            let field_argument = args.first().expect("div arity checked above");
            let vector_argument = args.iter().nth(1).expect("div arity checked above");
            let field = resolve_field(context, field_argument, "div")?;
            let vector_name = vector_argument.to_string();
            if let Some(vector) = context
                .vectors
                .iter()
                .find(|vector| vector.name == vector_name)
            {
                return Ok(PdeExpr::Call(
                    OperatorId::Div,
                    vec![PdeExpr::FieldRef(field.id), PdeExpr::VectorRef(vector.id)],
                ));
            }
            if context.fields.iter().any(|field| field.name == vector_name) {
                return Err(syn::Error::new(
                    vector_argument.span(),
                    format!(
                        "div expects a vector group as second argument, `{vector_name}` is a field"
                    ),
                ));
            }
            Err(syn::Error::new(
                vector_argument.span(),
                format!("undeclared vector group `{vector_name}`"),
            ))
        }
        other => Err(syn::Error::new(
            operator.span(),
            format!("unsupported operator `{other}`"),
        )),
    }
}

fn resolve_field<'a>(
    context: &ParseContext<'a>,
    argument: &Ident,
    operator: &str,
) -> syn::Result<&'a FieldDecl> {
    let name = argument.to_string();
    context
        .fields
        .iter()
        .find(|field| field.name == name)
        .ok_or_else(|| {
            syn::Error::new(
                argument.span(),
                format!("undeclared field `{name}` in {operator}(...)"),
            )
        })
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
    let vectors = resolve_vectors(raw.vectors.unwrap_or_default(), &fields, dimension)?;
    let parameters = raw.parameters.unwrap_or_default();
    let equation_tokens = raw
        .equation
        .ok_or_else(|| PdeError::new(Span::call_site(), "missing required section `equation`"))?;
    let context = ParseContext {
        fields: &fields,
        vectors: &vectors,
        parameters: &parameters,
    };
    let equations = parse_equation_block(equation_tokens, &context)?;
    Ok(PdeModel::new(
        name.value(),
        dimension,
        fields,
        vectors,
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
    let vectors = model.vectors.iter().map(vector_to_tokens);
    let parameters = model.parameters.iter().map(parameter_to_tokens);
    let equations = model.equations.iter().map(equation_to_tokens);
    quote! {
        ::pde_model::PdeModel {
            name: ::std::string::String::from(#name),
            dimension: #dimension,
            fields: ::std::vec![#(#fields),*],
            vectors: ::std::vec![#(#vectors),*],
            parameters: ::std::vec![#(#parameters),*],
            equations: ::std::vec![#(#equations),*],
            schema_version: #schema_version,
        }
    }
}

fn vector_to_tokens(vector: &VectorDecl) -> TokenStream {
    let id = vector.id.0;
    let name = &vector.name;
    let components = vector.components.iter().map(|component| {
        let id = component.0;
        quote!(::pde_model::FieldId::new(#id))
    });
    quote! {
        ::pde_model::VectorDecl {
            id: ::pde_model::VectorId::new(#id),
            name: ::std::string::String::from(#name),
            components: ::std::vec![#(#components),*],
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
        PdeExpr::VectorRef(id) => {
            let id = id.0;
            quote!(::pde_model::PdeExpr::VectorRef(::pde_model::VectorId::new(#id)))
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
        OperatorId::Div => quote!(::pde_model::OperatorId::Div),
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
            vec![],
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
