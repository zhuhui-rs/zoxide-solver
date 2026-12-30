//! Parser, validator and quote-based CPU code generator for the kernel DSL.

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::spanned::Spanned;
use syn::{
    BinOp, Block, Expr, ExprAssign, ExprForLoop, FnArg, GenericArgument, Ident, ItemFn, Lit, Pat,
    PatType, PathArguments, ReturnType, Safety, Signature, Stmt, Type,
};

/// Error produced while parsing, validating or expanding a kernel definition.
#[derive(Debug)]
pub struct KernelError {
    message: String,
    span: Span,
}

impl KernelError {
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

impl std::fmt::Display for KernelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for KernelError {}

impl From<syn::Error> for KernelError {
    fn from(error: syn::Error) -> Self {
        Self {
            message: error.to_string(),
            span: error.span(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    ReadField,
    MutField,
    Scalar,
}

#[derive(Debug, Clone)]
struct Param {
    ident: Ident,
    kind: ParamKind,
}

impl Param {
    fn is_field(&self) -> bool {
        matches!(self.kind, ParamKind::ReadField | ParamKind::MutField)
    }
}

/// Parse, validate and expand a kernel definition token stream to CPU Rust code.
pub fn expand_kernel_tokens(item: TokenStream) -> Result<TokenStream, KernelError> {
    let item: ItemFn = syn::parse2(item)?;
    validate_signature(&item.sig)?;
    let params = parse_params(&item.sig)?;
    let for_loop = single_for_loop(&item.block)?;
    validate_iterator(for_loop)?;
    let loop_var = loop_variable(for_loop)?;
    validate_loop_body(&for_loop.body, &params, loop_var)?;
    Ok(generate_cpu_function(
        &item.sig.ident,
        &params,
        loop_var,
        &for_loop.body,
    ))
}

/// Parse, validate and expand a kernel definition given as text.
pub fn expand_kernel_str(input: &str) -> Result<TokenStream, KernelError> {
    let tokens: TokenStream = input.parse().map_err(|error: proc_macro2::LexError| {
        KernelError::new(Span::call_site(), error.to_string())
    })?;
    expand_kernel_tokens(tokens)
}

/// Proc-macro entry point: reject attributes and turn errors into compile_error!.
pub fn expand_kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return KernelError::new(
            Span::call_site(),
            "unsupported kernel attribute arguments: #[kernel] takes no arguments",
        )
        .to_compile_error();
    }
    match expand_kernel_tokens(item) {
        Ok(tokens) => tokens,
        Err(error) => error.to_compile_error(),
    }
}

fn validate_signature(signature: &Signature) -> Result<(), KernelError> {
    if !signature.generics.params.is_empty()
        || signature.generics.where_clause.is_some()
        || signature.asyncness.is_some()
        || signature.constness.is_some()
        || !matches!(signature.safety, Safety::Default)
        || signature.abi.is_some()
        || signature.variadic.is_some()
    {
        return Err(KernelError::new(
            signature.ident.span(),
            "unsupported kernel signature: generics, async, const, unsafe, extern and variadic are not allowed",
        ));
    }
    if !matches!(signature.output, ReturnType::Default) {
        return Err(KernelError::new(
            signature.output.span(),
            "unsupported return type: kernel functions must return ()",
        ));
    }
    Ok(())
}

fn parse_params(signature: &Signature) -> Result<Vec<Param>, KernelError> {
    let mut params = Vec::new();
    for argument in &signature.inputs {
        let typed = match argument {
            FnArg::Typed(typed) => typed,
            FnArg::Receiver(receiver) => {
                return Err(KernelError::new(
                    receiver.span(),
                    "unsupported parameter: self receivers are not allowed",
                ));
            }
        };
        let ident = param_ident(typed)?;
        let kind = classify_param_type(&typed.ty)?;
        params.push(Param { ident, kind });
    }
    Ok(params)
}

fn param_ident(typed: &PatType) -> Result<Ident, KernelError> {
    match &*typed.pat {
        Pat::Ident(pattern) if pattern.by_ref.is_none() && pattern.subpat.is_none() => {
            Ok(pattern.ident.clone())
        }
        other => Err(KernelError::new(
            other.span(),
            "unsupported parameter pattern: expected a simple identifier",
        )),
    }
}

fn classify_param_type(ty: &Type) -> Result<ParamKind, KernelError> {
    if is_f64_type(ty) {
        return Ok(ParamKind::Scalar);
    }
    if let Type::Reference(reference) = ty {
        if reference.lifetime.is_none() && is_cell_field_f64(&reference.elem) {
            return Ok(if reference.mutability.is_some() {
                ParamKind::MutField
            } else {
                ParamKind::ReadField
            });
        }
    }
    Err(KernelError::new(
        ty.span(),
        "unsupported parameter type: expected &CellField<f64>, &mut CellField<f64>, or f64",
    ))
}

fn is_f64_type(ty: &Type) -> bool {
    match ty {
        Type::Path(path) => path.qself.is_none() && path.path.is_ident("f64"),
        _ => false,
    }
}

fn is_cell_field_f64(ty: &Type) -> bool {
    let Type::Path(path) = ty else {
        return false;
    };
    if path.qself.is_some() || path.path.segments.len() != 1 {
        return false;
    }
    let segment = path
        .path
        .segments
        .first()
        .expect("parsed type path has at least one segment");
    if segment.ident != "CellField" {
        return false;
    }
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return false;
    };
    arguments.args.len() == 1
        && matches!(
            arguments.args.first(),
            Some(GenericArgument::Type(inner)) if is_f64_type(inner)
        )
}

fn single_for_loop(block: &Block) -> Result<&ExprForLoop, KernelError> {
    match block.stmts.as_slice() {
        [Stmt::Expr(Expr::ForLoop(for_loop), _)] => Ok(for_loop),
        _ => Err(KernelError::new(
            block.span(),
            "kernel body must contain exactly one top-level for c in cells() loop",
        )),
    }
}

fn validate_iterator(for_loop: &ExprForLoop) -> Result<(), KernelError> {
    match &*for_loop.expr {
        Expr::Call(call) if call.args.is_empty() && is_path_ident(&call.func, "cells") => Ok(()),
        other => Err(KernelError::new(
            other.span(),
            "kernel loop must iterate over cells()",
        )),
    }
}

fn is_path_ident(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(path) if path.qself.is_none() && path.path.is_ident(name))
}

fn loop_variable(for_loop: &ExprForLoop) -> Result<&Ident, KernelError> {
    match &*for_loop.pat {
        Pat::Ident(pattern) if pattern.by_ref.is_none() && pattern.subpat.is_none() => {
            Ok(&pattern.ident)
        }
        other => Err(KernelError::new(
            other.span(),
            "unsupported loop variable pattern: expected a simple identifier",
        )),
    }
}

fn validate_loop_body(body: &Block, params: &[Param], loop_var: &Ident) -> Result<(), KernelError> {
    for statement in &body.stmts {
        let assignment = match statement {
            Stmt::Expr(Expr::Assign(assignment), _) => assignment,
            other => {
                return Err(KernelError::new(
                    other.span(),
                    "unsupported statement in kernel loop body: only field assignments are allowed",
                ));
            }
        };
        validate_assignment(assignment, params, loop_var)?;
    }
    Ok(())
}

fn validate_assignment(
    assignment: &ExprAssign,
    params: &[Param],
    loop_var: &Ident,
) -> Result<(), KernelError> {
    let Expr::Index(target) = &*assignment.left else {
        return Err(KernelError::new(
            assignment.left.span(),
            "unsupported assignment target: only field elements can be assigned",
        ));
    };
    let base = simple_ident(&target.expr, "assignment target")?;
    let param = find_param(params, base, target.expr.span())?;
    match param.kind {
        ParamKind::MutField => {}
        ParamKind::ReadField => {
            return Err(KernelError::new(
                base.span(),
                format!("cannot assign to read-only parameter `{base}`"),
            ));
        }
        ParamKind::Scalar => {
            return Err(KernelError::new(
                base.span(),
                format!("unsupported assignment target `{base}`: scalar parameters are read-only"),
            ));
        }
    }
    validate_index(&target.index, loop_var)?;
    validate_expr(&assignment.right, params, loop_var)
}

fn validate_index(index: &Expr, loop_var: &Ident) -> Result<(), KernelError> {
    let ident = simple_ident(index, "kernel index")?;
    if ident == loop_var {
        Ok(())
    } else {
        Err(KernelError::new(
            index.span(),
            "unsupported kernel index: expected the loop variable",
        ))
    }
}

fn validate_expr(expr: &Expr, params: &[Param], loop_var: &Ident) -> Result<(), KernelError> {
    match expr {
        Expr::Lit(literal) => match &literal.lit {
            Lit::Float(_) => Ok(()),
            _ => Err(KernelError::new(
                expr.span(),
                "unsupported kernel expression: only f64 literals are allowed",
            )),
        },
        Expr::Paren(paren) => validate_expr(&paren.expr, params, loop_var),
        Expr::Path(_) => {
            let ident = simple_ident(expr, "kernel expression")?;
            let param = find_param(params, ident, expr.span())?;
            if param.kind == ParamKind::Scalar {
                Ok(())
            } else {
                Err(KernelError::new(
                    expr.span(),
                    "unsupported kernel expression: field parameters must be indexed",
                ))
            }
        }
        Expr::Index(index) => {
            let base = simple_ident(&index.expr, "kernel expression")?;
            let param = find_param(params, base, index.expr.span())?;
            if !param.is_field() {
                return Err(KernelError::new(
                    index.expr.span(),
                    "unsupported kernel expression: scalar parameters cannot be indexed",
                ));
            }
            validate_index(&index.index, loop_var)
        }
        Expr::Binary(binary) => {
            if !matches!(
                binary.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) {
                return Err(KernelError::new(
                    expr.span(),
                    "unsupported kernel expression: only + - * / operators are allowed",
                ));
            }
            validate_expr(&binary.left, params, loop_var)?;
            validate_expr(&binary.right, params, loop_var)
        }
        other => Err(KernelError::new(
            other.span(),
            "unsupported kernel expression",
        )),
    }
}

fn simple_ident<'a>(expr: &'a Expr, context: &str) -> Result<&'a Ident, KernelError> {
    let ident = match expr {
        Expr::Path(path) if path.qself.is_none() && path.path.segments.len() == 1 => path
            .path
            .segments
            .first()
            .filter(|segment| segment.arguments.is_empty())
            .map(|segment| &segment.ident),
        _ => None,
    };
    ident.ok_or_else(|| {
        KernelError::new(
            expr.span(),
            format!("unsupported {context}: expected a simple identifier"),
        )
    })
}

fn find_param<'a>(
    params: &'a [Param],
    ident: &Ident,
    span: Span,
) -> Result<&'a Param, KernelError> {
    params
        .iter()
        .find(|param| param.ident == *ident)
        .ok_or_else(|| KernelError::new(span, format!("undeclared identifier `{ident}`")))
}

fn generate_cpu_function(
    name: &Ident,
    params: &[Param],
    loop_var: &Ident,
    body: &Block,
) -> TokenStream {
    let parameter_list = params.iter().map(|param| {
        let ident = &param.ident;
        let ty = match param.kind {
            ParamKind::ReadField => quote!(&[f64]),
            ParamKind::MutField => quote!(&mut [f64]),
            ParamKind::Scalar => quote!(f64),
        };
        quote!(#ident: #ty)
    });
    let statements = &body.stmts;
    quote! {
        pub fn #name(
            cells: std::ops::Range<usize>,
            #(#parameter_list),*
        ) {
            for #loop_var in cells {
                #(#statements)*
            }
        }
    }
}
