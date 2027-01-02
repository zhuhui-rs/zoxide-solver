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

error_macros::define_span_error! {
    /// Error produced while parsing or validating a pde! model definition.
    #[derive(Debug)]
    pub struct PdeError;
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

fn parse_optional_section<T: Parse>(
    input: ParseStream<'_>,
    key: &Ident,
    slot: &mut Option<T>,
    section: &str,
) -> syn::Result<()> {
    if slot.is_some() {
        return Err(syn::Error::new(
            key.span(),
            format!("duplicate section `{section}`"),
        ));
    }
    input.parse::<Token![=]>()?;
    *slot = Some(input.parse()?);
    input.parse::<Token![;]>()?;
    Ok(())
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
                "name" => parse_optional_section(input, &key, &mut raw.name, "name")?,
                "dimension" => {
                    parse_optional_section(input, &key, &mut raw.dimension, "dimension")?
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
    let mut vectors = Vec::<RawVector>::new();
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

fn parse_typed_ident_list(
    input: ParseStream<'_>,
    expected_type: &str,
    unsupported_type_message: impl Fn(&Ident) -> String,
    duplicate_message: impl Fn(&str) -> String,
) -> syn::Result<Vec<String>> {
    let content;
    braced!(content in input);
    let mut names: Vec<String> = Vec::new();

    while !content.is_empty() {
        let name: Ident = content.parse()?;
        content.parse::<Token![:]>()?;
        let ty: Ident = content.parse()?;
        if ty != expected_type {
            return Err(syn::Error::new(ty.span(), unsupported_type_message(&ty)));
        }
        let name_text = name.to_string();
        if names.iter().any(|existing| existing == &name_text) {
            return Err(syn::Error::new(name.span(), duplicate_message(&name_text)));
        }
        names.push(name_text);
        if !content.is_empty() {
            content.parse::<Token![,]>()?;
        }
    }

    Ok(names)
}

macro_rules! typed_decls {
    ($names:expr, $decl:ident, $id:ident, $field:ident, $value:expr) => {
        $names
            .into_iter()
            .enumerate()
            .map(|(index, name)| $decl {
                id: $id::new(index as u32),
                name,
                $field: $value,
            })
            .collect()
    };
}

fn parse_fields(input: ParseStream<'_>) -> syn::Result<Vec<FieldDecl>> {
    let names = parse_typed_ident_list(
        input,
        "Scalar",
        |ty| format!("unsupported field type `{ty}`: only Scalar fields are supported"),
        |name| format!("duplicate field `{name}`"),
    )?;
    Ok(typed_decls!(
        names,
        FieldDecl,
        FieldId,
        kind,
        FieldKind::Scalar
    ))
}

fn parse_parameters(input: ParseStream<'_>) -> syn::Result<Vec<ParameterDecl>> {
    let names = parse_typed_ident_list(
        input,
        "f64",
        |ty| format!("unsupported parameter type `{ty}`: only f64 parameters are supported"),
        |name| format!("duplicate parameter `{name}`"),
    )?;
    Ok(typed_decls!(
        names,
        ParameterDecl,
        ParamId,
        ty,
        ScalarType::F64
    ))
}
/// Name-resolution context for equation parsing.
struct ParseContext<'a> {
    dimension: usize,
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

type ExprParser = fn(ParseStream<'_>, &ParseContext<'_>) -> syn::Result<PdeExpr>;
type OperatorParser = fn(ParseStream<'_>) -> syn::Result<Option<BinaryOp>>;

fn parse_binary_level(
    input: ParseStream<'_>,
    context: &ParseContext<'_>,
    operand: ExprParser,
    next_operator: OperatorParser,
) -> syn::Result<PdeExpr> {
    let mut lhs = operand(input, context)?;
    while let Some(operator) = next_operator(input)? {
        let rhs = operand(input, context)?;
        lhs = PdeExpr::Binary(operator, Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_additive_op(input: ParseStream<'_>) -> syn::Result<Option<BinaryOp>> {
    if input.peek(Token![+]) {
        input.parse::<Token![+]>()?;
        Ok(Some(BinaryOp::Add))
    } else if input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        Ok(Some(BinaryOp::Sub))
    } else {
        Ok(None)
    }
}

fn parse_multiplicative_op(input: ParseStream<'_>) -> syn::Result<Option<BinaryOp>> {
    let operator = if input.peek(Token![*]) {
        input.parse::<Token![*]>()?;
        BinaryOp::Mul
    } else if input.peek(Token![/]) {
        input.parse::<Token![/]>()?;
        BinaryOp::Div
    } else {
        return Ok(None);
    };
    Ok(Some(operator))
}

fn parse_expr(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    parse_binary_level(input, context, parse_term_expr, parse_additive_op)
}

fn parse_term_expr(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let next = parse_multiplicative_op as OperatorParser;
    parse_binary_level(input, context, parse_factor, next)
}

fn parse_factor(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    if input.peek(syn::token::Paren) {
        let content;
        parenthesized!(content in input);
        if content.peek(Ident) && content.peek2(Token![,]) {
            let components: Punctuated<Ident, Token![,]> = Punctuated::parse_terminated(&content)?;
            let components: Vec<Ident> = components.into_iter().collect();
            return resolve_field_tuple(context, &components, "equation");
        }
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

enum OperatorArg {
    Ident(Ident),
    Tuple(Vec<Ident>),
    Int(LitInt),
}

impl OperatorArg {
    fn span(&self) -> Span {
        match self {
            Self::Ident(ident) => ident.span(),
            Self::Tuple(components) => components
                .first()
                .map(Ident::span)
                .unwrap_or_else(Span::call_site),
            Self::Int(literal) => literal.span(),
        }
    }
}

impl Parse for OperatorArg {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(syn::token::Paren) {
            let content;
            parenthesized!(content in input);
            let components: Punctuated<Ident, Token![,]> = Punctuated::parse_terminated(&content)?;
            return Ok(Self::Tuple(components.into_iter().collect()));
        }
        if input.peek(LitInt) {
            return Ok(Self::Int(input.parse()?));
        }
        if input.peek(Lit) {
            let literal: Lit = input.parse()?;
            return Err(syn::Error::new(
                literal.span(),
                "operator argument: expected identifier, field tuple, or non-negative integer index",
            ));
        }
        Ok(Self::Ident(input.parse()?))
    }
}

fn resolve_field_tuple(
    context: &ParseContext<'_>,
    components: &[Ident],
    operator: &str,
) -> syn::Result<PdeExpr> {
    let span = components
        .first()
        .map(Ident::span)
        .unwrap_or_else(Span::call_site);
    if components.len() != context.dimension {
        return Err(syn::Error::new(
            span,
            format!(
                "field tuple in {operator} must have {} components, got {}",
                context.dimension,
                components.len()
            ),
        ));
    }
    let mut ids = Vec::with_capacity(components.len());
    for component in components {
        let name = component.to_string();
        let field = context
            .fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| {
                syn::Error::new(
                    component.span(),
                    format!("undeclared field `{name}` in field tuple for {operator}"),
                )
            })?;
        ids.push(field.id);
    }
    Ok(PdeExpr::FieldTuple(ids))
}

fn resolve_vector_argument(
    context: &ParseContext<'_>,
    argument: &OperatorArg,
    operator: &str,
) -> syn::Result<PdeExpr> {
    match argument {
        OperatorArg::Ident(ident) => {
            let name = ident.to_string();
            if let Some(vector) = context.vectors.iter().find(|vector| vector.name == name) {
                return Ok(PdeExpr::VectorRef(vector.id));
            }
            if context.fields.iter().any(|field| field.name == name) {
                return Err(syn::Error::new(
                    ident.span(),
                    format!(
                        "{operator} expects a vector group or field tuple as vector argument, `{name}` is a field"
                    ),
                ));
            }
            Err(syn::Error::new(
                ident.span(),
                format!("undeclared vector group `{name}` in {operator}(...)"),
            ))
        }
        OperatorArg::Tuple(components) => resolve_field_tuple(context, components, operator),
        OperatorArg::Int(literal) => Err(syn::Error::new(
            literal.span(),
            format!("{operator} expects a vector group or field tuple as vector argument"),
        )),
    }
}

fn resolve_field_argument<'a>(
    context: &ParseContext<'a>,
    argument: &OperatorArg,
    operator: &str,
    role: &str,
) -> syn::Result<&'a FieldDecl> {
    match argument {
        OperatorArg::Ident(ident) => resolve_field(context, ident, operator),
        other => Err(syn::Error::new(
            other.span(),
            format!("{operator} expects a field identifier as {role} argument"),
        )),
    }
}

fn parse_operator_call(input: ParseStream<'_>, context: &ParseContext<'_>) -> syn::Result<PdeExpr> {
    let operator: Ident = input.parse()?;
    let args;
    parenthesized!(args in input);
    let args: Punctuated<OperatorArg, Token![,]> = Punctuated::parse_terminated(&args)?;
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
            let field = resolve_field_argument(context, argument, "laplacian", "field")?;
            Ok(PdeExpr::Call(
                OperatorId::Laplacian,
                vec![PdeExpr::FieldRef(field.id)],
            ))
        }
        "div" => match args.len() {
            1 => {
                let argument = args.first().expect("div arity checked above");
                let vector = resolve_vector_argument(context, argument, "div")?;
                Ok(PdeExpr::Call(OperatorId::Div, vec![vector]))
            }
            2 => {
                let mut arguments = args.iter();
                let field_argument = arguments.next().expect("div arity checked above");
                let vector_argument = arguments.next().expect("div arity checked above");
                let field = resolve_field_argument(context, field_argument, "div", "first")?;
                let vector = resolve_vector_argument(context, vector_argument, "div")?;
                Ok(PdeExpr::Call(
                    OperatorId::Div,
                    vec![PdeExpr::FieldRef(field.id), vector],
                ))
            }
            count => Err(syn::Error::new(
                operator.span(),
                format!("div expects 1 or 2 arguments, got {count}"),
            )),
        },
        "grad" => {
            if args.len() != 2 {
                return Err(syn::Error::new(
                    operator.span(),
                    format!("grad expects exactly 2 arguments, got {}", args.len()),
                ));
            }
            let first = args.first().expect("grad arity checked above");
            let second = args.iter().nth(1).expect("grad arity checked above");
            let field = resolve_field_argument(context, first, "grad", "field")?;
            let component = match second {
                OperatorArg::Int(literal) => literal
                    .base10_digits()
                    .parse::<usize>()
                    .map_err(|_| {
                        syn::Error::new(
                            literal.span(),
                            "grad expects a non-negative integer component index as second argument",
                        )
                    })?,
                other => {
                    return Err(syn::Error::new(
                        other.span(),
                        "grad expects a non-negative integer component index as second argument",
                    ));
                }
            };
            if component >= context.dimension {
                return Err(syn::Error::new(
                    operator.span(),
                    format!(
                        "grad component index {component} out of range for dimension {}",
                        context.dimension
                    ),
                ));
            }
            Ok(PdeExpr::Call(
                OperatorId::Grad,
                vec![PdeExpr::FieldRef(field.id), PdeExpr::Index(component)],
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
    parse_pde_tokens(parse_source(input)?)
}

fn parse_source(input: &str) -> Result<TokenStream, PdeError> {
    error_macros::parse_token_stream(input)
        .map_err(|message| PdeError::new(Span::call_site(), message))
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
        dimension,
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
            name: ::std::string::String::from(#name), dimension: #dimension,
            fields: ::std::vec![#(#fields),*], vectors: ::std::vec![#(#vectors),*],
            parameters: ::std::vec![#(#parameters),*], equations: ::std::vec![#(#equations),*],
            schema_version: #schema_version,
        }
    }
}

fn decl_to_tokens(
    type_name: &str,
    id_type: &str,
    id: u32,
    name: &str,
    body: TokenStream,
) -> TokenStream {
    let type_ident = Ident::new(type_name, Span::call_site());
    let id_ident = Ident::new(id_type, Span::call_site());
    quote! {
        ::pde_model::#type_ident {
            id: ::pde_model::#id_ident::new(#id),
            name: ::std::string::String::from(#name),
            #body
        }
    }
}

fn id_ref_to_tokens(variant: &str, id_type: &str, id: u32) -> TokenStream {
    let variant = Ident::new(variant, Span::call_site());
    let id_type = Ident::new(id_type, Span::call_site());
    quote!(::pde_model::PdeExpr::#variant(::pde_model::#id_type::new(#id)))
}

fn vector_to_tokens(vector: &VectorDecl) -> TokenStream {
    let components = vector.components.iter().map(|component| {
        let id = component.0;
        quote!(::pde_model::FieldId::new(#id))
    });
    decl_to_tokens(
        "VectorDecl",
        "VectorId",
        vector.id.0,
        &vector.name,
        quote!(components: ::std::vec![#(#components),*],),
    )
}

fn field_to_tokens(field: &FieldDecl) -> TokenStream {
    let kind = match field.kind {
        FieldKind::Scalar => quote!(::pde_model::FieldKind::Scalar),
    };
    decl_to_tokens(
        "FieldDecl",
        "FieldId",
        field.id.0,
        &field.name,
        quote!(kind: #kind,),
    )
}

fn parameter_to_tokens(parameter: &ParameterDecl) -> TokenStream {
    let ty = match parameter.ty {
        ScalarType::F64 => quote!(::pde_model::ScalarType::F64),
    };
    decl_to_tokens(
        "ParameterDecl",
        "ParamId",
        parameter.id.0,
        &parameter.name,
        quote!(ty: #ty,),
    )
}

fn equation_to_tokens(equation: &Equation) -> TokenStream {
    let residual = expr_to_tokens(&equation.residual);
    quote!(::pde_model::Equation::new(#residual))
}

fn expr_to_tokens(expr: &PdeExpr) -> TokenStream {
    match expr {
        PdeExpr::Const(value) => quote!(::pde_model::PdeExpr::Const(#value)),
        PdeExpr::FieldRef(id) => id_ref_to_tokens("FieldRef", "FieldId", id.0),
        PdeExpr::FieldTuple(ids) => {
            let ids = ids.iter().map(|id| {
                let id = id.0;
                quote!(::pde_model::FieldId::new(#id))
            });
            quote!(::pde_model::PdeExpr::FieldTuple(::std::vec![#(#ids),*]))
        }
        PdeExpr::ParamRef(id) => id_ref_to_tokens("ParamRef", "ParamId", id.0),
        PdeExpr::VectorRef(id) => id_ref_to_tokens("VectorRef", "VectorId", id.0),
        PdeExpr::Index(index) => quote!(::pde_model::PdeExpr::Index(#index)),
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

macro_rules! enum_to_tokens {
    ($fn_name:ident, $enum_ty:ident, $($variant:ident),+ $(,)?) => {
        fn $fn_name(operator: $enum_ty) -> TokenStream {
            match operator {
                $( $enum_ty::$variant => quote!(::pde_model::$enum_ty::$variant), )+
            }
        }
    };
}

enum_to_tokens!(unary_to_tokens, UnaryOp, Neg);
enum_to_tokens!(binary_to_tokens, BinaryOp, Add, Sub, Mul, Div);
enum_to_tokens!(operator_to_tokens, OperatorId, Laplacian, Div, Grad);

#[cfg(test)]
mod tests {
    use super::*;
    use pde_model::{FieldId, ParamId};

    #[test]
    fn renders_every_expression_operator_and_parameter_decl() {
        let expr = test_support::neg_expr(test_support::binary_expr(
            BinaryOp::Add,
            PdeExpr::ParamRef(ParamId::new(0)),
            test_support::binary_expr(
                BinaryOp::Mul,
                PdeExpr::Const(2.0),
                test_support::binary_expr(
                    BinaryOp::Div,
                    PdeExpr::FieldRef(FieldId::new(0)),
                    PdeExpr::Const(3.0),
                ),
            ),
        ));
        let model = test_support::model_with_parts("render_all", expr);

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
