//! Parser, validator and quote-based CPU code generator for the kernel DSL.

use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;
use syn::spanned::Spanned;
use syn::visit_mut::VisitMut;
use syn::{
    BinOp, Block, Expr, ExprAssign, ExprBinary, ExprForLoop, FnArg, GenericArgument, GenericParam,
    ItemFn, Lit, Local, Pat, PatType, PathArguments, PathSegment, RangeLimits, ReturnType, Safety,
    Signature, Stmt, Type, TypeParamBound,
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

/// Registered compile-time strategy family (a DSL-level concept, not a Rust
/// trait; strategy semantics live in the AST expansion so they stay
/// backend-lowerable).
struct StrategyFamily {
    name: &'static str,
    methods: &'static [StrategyMethod],
    strategies: &'static [StrategyVariant],
}

/// One callable method of a strategy family.
struct StrategyMethod {
    name: &'static str,
    arity: usize,
}

/// One registered strategy variant of a family.
struct StrategyVariant {
    suffix: &'static str,
    kind: StrategyKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrategyKind {
    FirstOrderUpwind,
    Central,
}

/// Built-in strategy family for face interpolation schemes.
const INTERP_FAMILY: StrategyFamily = StrategyFamily {
    name: "Interp",
    methods: &[StrategyMethod {
        name: "face_value",
        arity: 3,
    }],
    strategies: &[
        StrategyVariant {
            suffix: "first_order_upwind",
            kind: StrategyKind::FirstOrderUpwind,
        },
        StrategyVariant {
            suffix: "central",
            kind: StrategyKind::Central,
        },
    ],
};

const STRATEGY_FAMILIES: &[StrategyFamily] = &[INTERP_FAMILY];

fn find_strategy_family(name: &str) -> Option<&'static StrategyFamily> {
    STRATEGY_FAMILIES.iter().find(|family| family.name == name)
}

/// Validated strategy type parameter (e.g. `S: Interp`).
struct StrategyParam {
    type_ident: Ident,
    family: &'static StrategyFamily,
}

/// Inline AST expansion of a strategy method call.
fn expand_strategy_call(kind: StrategyKind, args: &[TokenStream]) -> TokenStream {
    match kind {
        StrategyKind::FirstOrderUpwind => {
            let (flux, a, b) = (&args[0], &args[1], &args[2]);
            quote!((if #flux > 0.0 { #a } else { #b }))
        }
        StrategyKind::Central => {
            let (_flux, a, b) = (&args[0], &args[1], &args[2]);
            quote!((0.5 * (#a + #b)))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElemType {
    F64,
    Usize,
}

impl ElemType {
    fn rust_tokens(self) -> TokenStream {
        match self {
            Self::F64 => quote!(f64),
            Self::Usize => quote!(usize),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    ReadCellField(ElemType),
    MutCellField(ElemType),
    ReadFaceField(ElemType),
    MutFaceField(ElemType),
    ReadMatrix,
    MutMatrix,
    IndexArray,
    Scalar,
    ReduceF64Sum,
}

impl ParamKind {
    fn is_indexable_view(self) -> bool {
        matches!(
            self,
            Self::ReadCellField(_)
                | Self::MutCellField(_)
                | Self::ReadFaceField(_)
                | Self::MutFaceField(_)
                | Self::ReadMatrix
                | Self::MutMatrix
                | Self::IndexArray
        )
    }
}

#[derive(Debug, Clone)]
struct Param {
    ident: Ident,
    kind: ParamKind,
}

#[derive(Debug, Clone)]
struct LocalInfo {
    name: String,
    mutable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DomainKind {
    Cells,
    InternalFaces,
    BoundaryFaces,
}

impl DomainKind {
    fn param_name(self) -> &'static str {
        match self {
            Self::Cells => "cells",
            Self::InternalFaces => "internal_faces",
            Self::BoundaryFaces => "boundary_faces",
        }
    }
}

/// Parse, validate and expand a kernel definition token stream to CPU Rust code.
pub fn expand_kernel_tokens(item: TokenStream) -> Result<TokenStream, KernelError> {
    let item: ItemFn = syn::parse2(item)?;
    let strategy = validate_signature(&item.sig)?;
    let params = parse_params(&item.sig)?;
    let for_loop = single_for_loop(&item.block)?;
    let domain = domain_kind(for_loop)?;
    let loop_var = loop_variable(for_loop)?;
    let mut locals = vec![LocalInfo {
        name: loop_var.to_string(),
        mutable: false,
    }];
    validate_block(&for_loop.body, &params, &mut locals, strategy.as_ref())?;
    let output = match &strategy {
        None => {
            let mut emit_locals = Vec::new();
            let body = emit_block(&for_loop.body, &params, &mut emit_locals);
            generate_cpu_function(&item.sig.ident, &params, domain, loop_var, body)
        }
        Some(strategy) => {
            let functions: Vec<TokenStream> = strategy
                .family
                .strategies
                .iter()
                .map(|variant| {
                    let mut body = for_loop.body.clone();
                    StrategyRewriter {
                        strategy,
                        kind: variant.kind,
                    }
                    .visit_block_mut(&mut body);
                    let mut emit_locals = Vec::new();
                    let emitted = emit_block(&body, &params, &mut emit_locals);
                    let name = Ident::new(
                        &format!("{}__{}", item.sig.ident, variant.suffix),
                        Span::call_site(),
                    );
                    generate_cpu_function(&name, &params, domain, loop_var, emitted)
                })
                .collect();
            quote!(#(#functions)*)
        }
    };
    Ok(output)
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

fn validate_signature(signature: &Signature) -> Result<Option<StrategyParam>, KernelError> {
    if signature.asyncness.is_some()
        || signature.constness.is_some()
        || !matches!(signature.safety, Safety::Default)
        || signature.abi.is_some()
        || signature.variadic.is_some()
    {
        return Err(KernelError::new(
            signature.ident.span(),
            "unsupported kernel signature: async, const, unsafe, extern and variadic are not allowed",
        ));
    }
    if !matches!(signature.output, ReturnType::Default) {
        return Err(KernelError::new(
            signature.output.span(),
            "unsupported return type: kernel functions must return ()",
        ));
    }
    parse_strategy_param(&signature.generics)
}

/// Parse the restricted strategy type parameter (`S: Interp`) from the
/// signature generics, if present.
fn parse_strategy_param(generics: &syn::Generics) -> Result<Option<StrategyParam>, KernelError> {
    if let Some(where_clause) = &generics.where_clause {
        return Err(KernelError::new(
            where_clause.span(),
            "unsupported kernel signature: where clauses are not allowed",
        ));
    }
    if generics.params.is_empty() {
        return Ok(None);
    }
    let mut params = generics.params.iter();
    let Some(GenericParam::Type(type_param)) = params.next() else {
        return Err(KernelError::new(
            generics.span(),
            "unsupported kernel signature: only a single strategy type parameter is allowed",
        ));
    };
    if params.next().is_some() {
        return Err(KernelError::new(
            generics.span(),
            "unsupported kernel signature: at most one strategy type parameter is allowed",
        ));
    }
    let mut bounds = type_param.bounds.iter();
    let Some(bound) = bounds.next() else {
        return Err(KernelError::new(
            type_param.ident.span(),
            "unsupported strategy parameter: a strategy family bound like `S: Interp` is required",
        ));
    };
    if bounds.next().is_some() {
        return Err(KernelError::new(
            type_param.bounds.span(),
            "unsupported strategy parameter: exactly one strategy family bound is allowed",
        ));
    }
    let TypeParamBound::Trait(trait_bound) = bound else {
        return Err(KernelError::new(
            bound.span(),
            "unsupported strategy parameter: lifetime bounds are not allowed",
        ));
    };
    if trait_bound.path.segments.len() != 1 || trait_bound.path.leading_colon.is_some() {
        return Err(KernelError::new(
            trait_bound.path.span(),
            "unsupported strategy bound: expected a simple family name like `Interp`",
        ));
    }
    let family_ident = &trait_bound.path.segments[0].ident;
    let Some(family) = find_strategy_family(&family_ident.to_string()) else {
        return Err(KernelError::new(
            family_ident.span(),
            format!(
                "unsupported strategy family `{family_ident}`: registered families are `Interp`"
            ),
        ));
    };
    Ok(Some(StrategyParam {
        type_ident: type_param.ident.clone(),
        family,
    }))
}

fn parse_params(signature: &Signature) -> Result<Vec<Param>, KernelError> {
    let mut params: Vec<Param> = Vec::new();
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
        if is_reserved_domain_name(&ident) {
            return Err(KernelError::new(
                ident.span(),
                format!(
                    "reserved kernel parameter name '{ident}': the domain range argument is named cells, internal_faces, or boundary_faces"
                ),
            ));
        }
        if params.iter().any(|param| param.ident == ident) {
            return Err(KernelError::new(
                ident.span(),
                format!("duplicate kernel parameter name '{ident}'"),
            ));
        }
        let kind = classify_param_type(&typed.ty)?;
        params.push(Param { ident, kind });
    }
    Ok(params)
}

fn is_reserved_domain_name(ident: &Ident) -> bool {
    matches!(
        ident.to_string().as_str(),
        "cells" | "internal_faces" | "boundary_faces"
    )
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

fn unsupported_param_type(ty: &Type) -> KernelError {
    KernelError::new(
        ty.span(),
        "unsupported parameter type: expected &CellField<f64|usize>, &mut CellField<f64|usize>, &FaceField<f64|usize>, &mut FaceField<f64|usize>, &Matrix<f64>, &mut Matrix<f64>, &IndexArray, &mut Reduce<f64, Sum>, or f64",
    )
}

fn classify_param_type(ty: &Type) -> Result<ParamKind, KernelError> {
    if is_f64_type(ty) {
        return Ok(ParamKind::Scalar);
    }
    let Type::Reference(reference) = ty else {
        return Err(unsupported_param_type(ty));
    };
    if reference.lifetime.is_some() {
        return Err(unsupported_param_type(ty));
    }
    let mutable = reference.mutability.is_some();
    let Type::Path(path) = &*reference.elem else {
        return Err(unsupported_param_type(ty));
    };
    if path.qself.is_some() || path.path.segments.len() != 1 {
        return Err(unsupported_param_type(ty));
    }
    let segment = path
        .path
        .segments
        .first()
        .expect("parsed type path has at least one segment");
    match segment.ident.to_string().as_str() {
        "IndexArray" if !mutable && matches!(&segment.arguments, PathArguments::None) => {
            Ok(ParamKind::IndexArray)
        }
        "Matrix" => match single_type_argument(segment).and_then(elem_type_from_type) {
            Some(ElemType::F64) => Ok(if mutable {
                ParamKind::MutMatrix
            } else {
                ParamKind::ReadMatrix
            }),
            _ => Err(unsupported_param_type(ty)),
        },
        "Reduce" => {
            if mutable && is_reduce_sum_arguments(segment) {
                Ok(ParamKind::ReduceF64Sum)
            } else {
                Err(unsupported_param_type(ty))
            }
        }
        "CellField" => match single_type_argument(segment).and_then(elem_type_from_type) {
            Some(elem) => Ok(if mutable {
                ParamKind::MutCellField(elem)
            } else {
                ParamKind::ReadCellField(elem)
            }),
            None => Err(unsupported_param_type(ty)),
        },
        "FaceField" => match single_type_argument(segment).and_then(elem_type_from_type) {
            Some(elem) => Ok(if mutable {
                ParamKind::MutFaceField(elem)
            } else {
                ParamKind::ReadFaceField(elem)
            }),
            None => Err(unsupported_param_type(ty)),
        },
        _ => Err(unsupported_param_type(ty)),
    }
}

fn single_type_argument(segment: &PathSegment) -> Option<&Type> {
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    if arguments.args.len() != 1 {
        return None;
    }
    match arguments.args.first() {
        Some(GenericArgument::Type(ty)) => Some(ty),
        _ => None,
    }
}

fn is_reduce_sum_arguments(segment: &PathSegment) -> bool {
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return false;
    };
    if arguments.args.len() != 2 {
        return false;
    }
    let mut args = arguments.args.iter();
    let (Some(GenericArgument::Type(first)), Some(GenericArgument::Type(second))) =
        (args.next(), args.next())
    else {
        return false;
    };
    is_f64_type(first)
        && matches!(second, Type::Path(path) if path.qself.is_none() && path.path.is_ident("Sum"))
}

fn elem_type_from_type(ty: &Type) -> Option<ElemType> {
    if is_f64_type(ty) {
        Some(ElemType::F64)
    } else if is_usize_type(ty) {
        Some(ElemType::Usize)
    } else {
        None
    }
}

fn is_f64_type(ty: &Type) -> bool {
    match ty {
        Type::Path(path) => path.qself.is_none() && path.path.is_ident("f64"),
        _ => false,
    }
}

fn is_usize_type(ty: &Type) -> bool {
    match ty {
        Type::Path(path) => path.qself.is_none() && path.path.is_ident("usize"),
        _ => false,
    }
}

fn classify_local_type(ty: &Type) -> Result<ElemType, KernelError> {
    if is_f64_type(ty) {
        Ok(ElemType::F64)
    } else if is_usize_type(ty) {
        Ok(ElemType::Usize)
    } else {
        Err(KernelError::new(
            ty.span(),
            "unsupported local variable type: expected f64 or usize",
        ))
    }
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

fn domain_kind(for_loop: &ExprForLoop) -> Result<DomainKind, KernelError> {
    let Expr::Call(call) = &*for_loop.expr else {
        return Err(invalid_iterator(for_loop));
    };
    if !call.args.is_empty() {
        return Err(invalid_iterator(for_loop));
    }
    match path_name(&call.func).as_deref() {
        Some("cells") => Ok(DomainKind::Cells),
        Some("internal_faces") => Ok(DomainKind::InternalFaces),
        Some("boundary_faces") => Ok(DomainKind::BoundaryFaces),
        _ => Err(invalid_iterator(for_loop)),
    }
}

fn invalid_iterator(for_loop: &ExprForLoop) -> KernelError {
    KernelError::new(
        for_loop.expr.span(),
        "kernel loop must iterate over cells(), internal_faces(), or boundary_faces()",
    )
}

fn path_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path(path) if path.qself.is_none() => {
            path.path.get_ident().map(|ident| ident.to_string())
        }
        _ => None,
    }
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

fn validate_block(
    block: &Block,
    params: &[Param],
    locals: &mut Vec<LocalInfo>,
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    let scope_len = locals.len();
    for statement in &block.stmts {
        validate_statement(statement, params, locals, strategy)?;
    }
    locals.truncate(scope_len);
    Ok(())
}

fn validate_statement(
    statement: &Stmt,
    params: &[Param],
    locals: &mut Vec<LocalInfo>,
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    match statement {
        Stmt::Local(local) => validate_local(local, params, locals, strategy),
        Stmt::Expr(expr, _) => validate_expr_statement(expr, params, locals, strategy),
        other => Err(unsupported_statement(other)),
    }
}

fn unsupported_statement(statement: &Stmt) -> KernelError {
    KernelError::new(
        statement.span(),
        "unsupported statement in kernel loop body: only assignments, compound assignments, local lets and range loops are allowed",
    )
}

fn validate_local(
    local: &Local,
    params: &[Param],
    locals: &mut Vec<LocalInfo>,
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    let Pat::Type(typed) = &local.pat else {
        return Err(KernelError::new(
            local.pat.span(),
            "local variables must have an explicit scalar type",
        ));
    };
    let (ident, mutable) = match &*typed.pat {
        Pat::Ident(pattern) if pattern.by_ref.is_none() && pattern.subpat.is_none() => {
            (pattern.ident.clone(), pattern.mutability.is_some())
        }
        other => {
            return Err(KernelError::new(
                other.span(),
                "unsupported local pattern: expected a simple identifier",
            ));
        }
    };
    classify_local_type(&typed.ty)?;
    let Some(init) = &local.init else {
        return Err(KernelError::new(
            local.span(),
            "local variables must have an initializer",
        ));
    };
    if init.diverge.is_some() {
        return Err(KernelError::new(
            local.span(),
            "unsupported local initializer: else branches are not allowed",
        ));
    }
    validate_expr(&init.expr, params, locals, strategy)?;
    locals.push(LocalInfo {
        name: ident.to_string(),
        mutable,
    });
    Ok(())
}

fn validate_expr_statement(
    expr: &Expr,
    params: &[Param],
    locals: &mut Vec<LocalInfo>,
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    match expr {
        Expr::Assign(assign) => validate_plain_assignment(assign, params, locals, strategy),
        Expr::Binary(binary) if matches!(binary.op, BinOp::AddAssign(_) | BinOp::SubAssign(_)) => {
            validate_compound_assignment(binary, params, locals, strategy)
        }
        Expr::ForLoop(for_loop) => validate_range_loop(for_loop, params, locals, strategy),
        other => Err(unsupported_statement_expr(other)),
    }
}

fn unsupported_statement_expr(expr: &Expr) -> KernelError {
    KernelError::new(
        expr.span(),
        "unsupported statement in kernel loop body: only assignments, compound assignments, local lets and range loops are allowed",
    )
}

fn validate_plain_assignment(
    assignment: &ExprAssign,
    params: &[Param],
    locals: &[LocalInfo],
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    match &*assignment.left {
        Expr::Index(index) => {
            validate_index_target_base(&index.expr, params, locals)?;
            validate_index_expr(&index.index, params, locals, false)?;
        }
        Expr::Path(_) => {
            let ident = simple_ident(&assignment.left, "assignment target")?;
            if let Some(mutable) = local_mutability(locals, ident) {
                if !mutable {
                    return Err(KernelError::new(
                        ident.span(),
                        format!("cannot assign to immutable local '{ident}'"),
                    ));
                }
            } else if let Some(param) = find_param(params, ident) {
                return Err(param_assignment_error(param, ident));
            } else {
                return Err(KernelError::new(
                    ident.span(),
                    format!("undeclared identifier '{ident}'"),
                ));
            }
        }
        other => {
            return Err(KernelError::new(
                other.span(),
                "unsupported assignment target: only field or matrix elements and local variables can be assigned",
            ));
        }
    }
    validate_expr(&assignment.right, params, locals, strategy)
}

fn validate_compound_assignment(
    assignment: &ExprBinary,
    params: &[Param],
    locals: &[LocalInfo],
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    match &*assignment.left {
        Expr::Path(_) => {
            let ident = simple_ident(&assignment.left, "assignment target")?;
            if let Some(mutable) = local_mutability(locals, ident) {
                if !mutable {
                    return Err(KernelError::new(
                        ident.span(),
                        format!("cannot assign to immutable local '{ident}'"),
                    ));
                }
            } else if let Some(param) = find_param(params, ident) {
                if param.kind != ParamKind::ReduceF64Sum {
                    return Err(param_assignment_error(param, ident));
                }
                if !matches!(assignment.op, BinOp::AddAssign(_)) {
                    return Err(KernelError::new(
                        ident.span(),
                        format!("reduction parameter '{ident}' only supports +="),
                    ));
                }
            } else {
                return Err(KernelError::new(
                    ident.span(),
                    format!("undeclared identifier '{ident}'"),
                ));
            }
        }
        Expr::Index(index) => {
            validate_index_target_base(&index.expr, params, locals)?;
            validate_index_expr(&index.index, params, locals, false)?;
        }
        other => {
            return Err(KernelError::new(
                other.span(),
                "unsupported assignment target: only field or matrix elements and local variables can be assigned",
            ));
        }
    }
    validate_expr(&assignment.right, params, locals, strategy)
}

fn param_assignment_error(param: &Param, ident: &Ident) -> KernelError {
    match param.kind {
        ParamKind::ReduceF64Sum => KernelError::new(
            ident.span(),
            format!("reduction parameter '{ident}' only supports +="),
        ),
        ParamKind::Scalar
        | ParamKind::ReadCellField(_)
        | ParamKind::ReadFaceField(_)
        | ParamKind::ReadMatrix
        | ParamKind::IndexArray => KernelError::new(
            ident.span(),
            format!("cannot assign to read-only parameter '{ident}'"),
        ),
        ParamKind::MutCellField(_) | ParamKind::MutFaceField(_) | ParamKind::MutMatrix => {
            KernelError::new(
                ident.span(),
                format!("unsupported assignment target '{ident}': mutable views must be indexed"),
            )
        }
    }
}

fn validate_index_target_base(
    expr: &Expr,
    params: &[Param],
    locals: &[LocalInfo],
) -> Result<(), KernelError> {
    let ident = simple_ident(expr, "assignment target")?;
    if local_mutability(locals, ident).is_some() {
        return Err(KernelError::new(
            expr.span(),
            format!("unsupported assignment target: local variable '{ident}' cannot be indexed"),
        ));
    }
    let Some(param) = find_param(params, ident) else {
        return Err(KernelError::new(
            expr.span(),
            format!("undeclared identifier '{ident}'"),
        ));
    };
    match param.kind {
        ParamKind::MutCellField(_) | ParamKind::MutFaceField(_) | ParamKind::MutMatrix => Ok(()),
        ParamKind::ReadCellField(_)
        | ParamKind::ReadFaceField(_)
        | ParamKind::ReadMatrix
        | ParamKind::IndexArray => Err(KernelError::new(
            ident.span(),
            format!("cannot assign to read-only parameter '{ident}'"),
        )),
        ParamKind::Scalar => Err(KernelError::new(
            ident.span(),
            format!("scalar parameters cannot be indexed: '{ident}'"),
        )),
        ParamKind::ReduceF64Sum => Err(KernelError::new(
            ident.span(),
            format!("reduction parameter '{ident}' only supports +="),
        )),
    }
}

fn validate_range_loop(
    for_loop: &ExprForLoop,
    params: &[Param],
    locals: &mut Vec<LocalInfo>,
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    let Expr::Range(range) = &*for_loop.expr else {
        return Err(KernelError::new(
            for_loop.expr.span(),
            "nested loops must iterate over an integer range",
        ));
    };
    if !matches!(range.limits, RangeLimits::HalfOpen(_)) {
        return Err(KernelError::new(
            range.span(),
            "nested loops must use a half-open integer range start..end",
        ));
    }
    let (Some(start), Some(end)) = (range.start.as_deref(), range.end.as_deref()) else {
        return Err(KernelError::new(
            range.span(),
            "nested loops must use a half-open integer range start..end",
        ));
    };
    validate_index_expr(start, params, locals, true)?;
    validate_index_expr(end, params, locals, true)?;
    let loop_var = loop_variable(for_loop)?;
    locals.push(LocalInfo {
        name: loop_var.to_string(),
        mutable: false,
    });
    let result = validate_block(&for_loop.body, params, locals, strategy);
    locals.pop();
    result
}

fn validate_expr(
    expr: &Expr,
    params: &[Param],
    locals: &[LocalInfo],
    strategy: Option<&StrategyParam>,
) -> Result<(), KernelError> {
    match expr {
        Expr::Lit(literal) => match &literal.lit {
            Lit::Float(_) => Ok(()),
            _ => Err(KernelError::new(
                expr.span(),
                "unsupported kernel expression: only f64 literals are allowed",
            )),
        },
        Expr::Paren(paren) => validate_expr(&paren.expr, params, locals, strategy),
        Expr::Call(call) => validate_strategy_call(call, strategy, params, locals),
        Expr::Path(_) => {
            let ident = simple_ident(expr, "kernel expression")?;
            if local_mutability(locals, ident).is_some() {
                return Ok(());
            }
            match find_param(params, ident) {
                Some(param) if param.kind == ParamKind::Scalar => Ok(()),
                Some(param) if param.kind == ParamKind::ReduceF64Sum => Err(KernelError::new(
                    expr.span(),
                    format!("reduction parameter '{ident}' cannot be read"),
                )),
                Some(_) => Err(view_must_be_indexed(expr)),
                None => Err(KernelError::new(
                    expr.span(),
                    format!("undeclared identifier '{ident}'"),
                )),
            }
        }
        Expr::Index(index) => {
            let base = simple_ident(&index.expr, "kernel expression")?;
            if local_mutability(locals, base).is_some() {
                return Err(KernelError::new(
                    index.expr.span(),
                    format!(
                        "unsupported kernel expression: local variable '{base}' cannot be indexed"
                    ),
                ));
            }
            let Some(param) = find_param(params, base) else {
                return Err(KernelError::new(
                    index.expr.span(),
                    format!("undeclared identifier '{base}'"),
                ));
            };
            if !param.kind.is_indexable_view() {
                return Err(KernelError::new(
                    index.expr.span(),
                    format!("scalar parameters cannot be indexed: '{base}'"),
                ));
            }
            validate_index_expr(&index.index, params, locals, false)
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
            validate_expr(&binary.left, params, locals, strategy)?;
            validate_expr(&binary.right, params, locals, strategy)
        }
        other => Err(KernelError::new(
            other.span(),
            "unsupported kernel expression",
        )),
    }
}

fn view_must_be_indexed(expr: &Expr) -> KernelError {
    KernelError::new(
        expr.span(),
        "unsupported kernel expression: view parameters must be indexed",
    )
}

/// Validate a strategy method call like `S::face_value(flux, a, b)`.
fn validate_strategy_call(
    call: &syn::ExprCall,
    strategy: Option<&StrategyParam>,
    params: &[Param],
    locals: &[LocalInfo],
) -> Result<(), KernelError> {
    let Some(strategy) = strategy else {
        return Err(KernelError::new(
            call.func.span(),
            "unsupported kernel expression: function calls are not allowed",
        ));
    };
    let Expr::Path(func_path) = &*call.func else {
        return Err(KernelError::new(
            call.func.span(),
            "unsupported kernel expression: expected a strategy call like S::face_value(...)",
        ));
    };
    if func_path.qself.is_some() || func_path.path.segments.len() != 2 {
        return Err(KernelError::new(
            func_path.span(),
            "unsupported kernel expression: expected a strategy call like S::face_value(...)",
        ));
    }
    let type_segment = &func_path.path.segments[0];
    let method_segment = &func_path.path.segments[1];
    if type_segment.ident != strategy.type_ident {
        return Err(KernelError::new(
            type_segment.ident.span(),
            format!(
                "unsupported call: `{}` is not the kernel strategy type parameter `{}`",
                type_segment.ident, strategy.type_ident
            ),
        ));
    }
    if !matches!(method_segment.arguments, PathArguments::None) {
        return Err(KernelError::new(
            method_segment.arguments.span(),
            "unsupported strategy call: method type arguments are not allowed",
        ));
    }
    let method_name = method_segment.ident.to_string();
    let Some(method) = strategy
        .family
        .methods
        .iter()
        .find(|method| method.name == method_name)
    else {
        return Err(KernelError::new(
            method_segment.ident.span(),
            format!(
                "unknown strategy method `{}` on family `{}`",
                method_segment.ident, strategy.family.name
            ),
        ));
    };
    if call.args.len() != method.arity {
        return Err(KernelError::new(
            method_segment.ident.span(),
            format!(
                "strategy method `{}` expects {} arguments, got {}",
                method.name,
                method.arity,
                call.args.len()
            ),
        ));
    }
    for argument in &call.args {
        validate_expr(argument, params, locals, Some(strategy))?;
    }
    Ok(())
}

/// Extract the argument token streams of a strategy call if `expr` is one.
fn strategy_call_args(expr: &Expr, strategy: &StrategyParam) -> Option<Vec<TokenStream>> {
    let Expr::Call(call) = expr else { return None };
    let Expr::Path(func_path) = &*call.func else {
        return None;
    };
    if func_path.path.segments.len() != 2 || func_path.path.segments[0].ident != strategy.type_ident
    {
        return None;
    }
    Some(call.args.iter().map(|argument| quote!(#argument)).collect())
}

/// Rewrites validated strategy calls into their registered AST expansion.
struct StrategyRewriter<'a> {
    strategy: &'a StrategyParam,
    kind: StrategyKind,
}

impl VisitMut for StrategyRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some(args) = strategy_call_args(expr, self.strategy) {
            let expanded = expand_strategy_call(self.kind, &args);
            *expr = syn::parse2(expanded).expect("strategy expansion must parse as an expression");
            return;
        }
        syn::visit_mut::visit_expr_mut(self, expr);
    }
}

fn validate_index_expr(
    expr: &Expr,
    params: &[Param],
    locals: &[LocalInfo],
    allow_integer_literal: bool,
) -> Result<(), KernelError> {
    match expr {
        Expr::Path(_) => {
            let ident = simple_ident(expr, "kernel index")?;
            if local_mutability(locals, ident).is_some() {
                Ok(())
            } else if find_param(params, ident).is_some() {
                Err(invalid_index_ident(expr, ident))
            } else {
                Err(KernelError::new(
                    expr.span(),
                    format!(
                        "unsupported kernel index '{ident}': undeclared identifier, expected loop variable or local"
                    ),
                ))
            }
        }
        Expr::Paren(paren) => {
            validate_index_expr(&paren.expr, params, locals, allow_integer_literal)
        }
        Expr::Lit(literal) => {
            if allow_integer_literal && matches!(literal.lit, Lit::Int(_)) {
                Ok(())
            } else {
                Err(invalid_index_expr(expr))
            }
        }
        Expr::Index(index) => {
            validate_index_view_base(&index.expr, params, locals)?;
            validate_index_expr(&index.index, params, locals, true)
        }
        Expr::Binary(binary) => {
            if !matches!(
                binary.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) {
                return Err(invalid_index_expr(expr));
            }
            validate_index_expr(&binary.left, params, locals, true)?;
            validate_index_expr(&binary.right, params, locals, true)
        }
        other => Err(KernelError::new(
            other.span(),
            "unsupported kernel index: expected a simple identifier or index expression",
        )),
    }
}

fn invalid_index_expr(expr: &Expr) -> KernelError {
    KernelError::new(
        expr.span(),
        "unsupported kernel index: expected a simple identifier or integer expression",
    )
}

fn invalid_index_ident(expr: &Expr, ident: &Ident) -> KernelError {
    KernelError::new(
        expr.span(),
        format!(
            "unsupported kernel index '{ident}': parameters cannot be used as indices, expected loop variable or local"
        ),
    )
}

fn validate_index_view_base(
    expr: &Expr,
    params: &[Param],
    locals: &[LocalInfo],
) -> Result<(), KernelError> {
    let ident = simple_ident(expr, "kernel index")?;
    if local_mutability(locals, ident).is_some() {
        return Err(KernelError::new(
            expr.span(),
            format!("unsupported kernel index: local variable '{ident}' cannot be indexed"),
        ));
    }
    let Some(param) = find_param(params, ident) else {
        return Err(KernelError::new(
            expr.span(),
            format!("undeclared identifier '{ident}'"),
        ));
    };
    if param.kind.is_indexable_view() {
        Ok(())
    } else if param.kind == ParamKind::Scalar {
        Err(KernelError::new(
            expr.span(),
            format!("scalar parameters cannot be indexed: '{ident}'"),
        ))
    } else {
        Err(KernelError::new(
            expr.span(),
            format!("parameter '{ident}' cannot be indexed"),
        ))
    }
}

fn local_mutability(locals: &[LocalInfo], ident: &Ident) -> Option<bool> {
    let name = ident.to_string();
    locals
        .iter()
        .rev()
        .find(|local| local.name == name)
        .map(|local| local.mutable)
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
            format!("unsupported {context}: expected a simple identifier or index expression"),
        )
    })
}

fn find_param<'a>(params: &'a [Param], ident: &Ident) -> Option<&'a Param> {
    params.iter().find(|param| param.ident == *ident)
}

fn is_reduction_target(expr: &Expr, params: &[Param], locals: &[String]) -> bool {
    match expr {
        Expr::Path(path) if path.qself.is_none() => path.path.get_ident().is_some_and(|ident| {
            !locals.iter().any(|name| name == &ident.to_string())
                && find_param(params, ident)
                    .is_some_and(|param| param.kind == ParamKind::ReduceF64Sum)
        }),
        _ => false,
    }
}

fn binding_name(pat: &Pat) -> String {
    match pat {
        Pat::Ident(pattern) if pattern.by_ref.is_none() && pattern.subpat.is_none() => {
            pattern.ident.to_string()
        }
        _ => unreachable!("validated binding pattern is a simple identifier"),
    }
}

fn local_binding_name(local: &Local) -> String {
    match &local.pat {
        Pat::Type(typed) => binding_name(&typed.pat),
        _ => unreachable!("validated local has an explicit type"),
    }
}

fn emit_block(block: &Block, params: &[Param], locals: &mut Vec<String>) -> TokenStream {
    let scope_len = locals.len();
    let statements: Vec<TokenStream> = block
        .stmts
        .iter()
        .map(|statement| emit_stmt(statement, params, locals))
        .collect();
    locals.truncate(scope_len);
    quote!(#(#statements)*)
}

fn emit_stmt(statement: &Stmt, params: &[Param], locals: &mut Vec<String>) -> TokenStream {
    match statement {
        Stmt::Expr(Expr::Binary(binary), _)
            if is_reduction_target(&binary.left, params, locals) =>
        {
            let ident = simple_ident(&binary.left, "reduction target")
                .expect("validated reduction target is an identifier");
            let operator = &binary.op;
            let rhs = &binary.right;
            quote!(*#ident #operator #rhs;)
        }
        Stmt::Expr(Expr::ForLoop(for_loop), _) => {
            let range = match &*for_loop.expr {
                Expr::Range(range) => range,
                _ => unreachable!("validated nested loop is a range"),
            };
            let start = range.start.as_deref().expect("validated range start");
            let end = range.end.as_deref().expect("validated range end");
            let pattern = &for_loop.pat;
            locals.push(binding_name(pattern));
            let body = emit_block(&for_loop.body, params, locals);
            locals.pop();
            quote!(for #pattern in #start..#end { #body })
        }
        statement @ Stmt::Local(local) => {
            locals.push(local_binding_name(local));
            quote!(#statement)
        }
        other => quote!(#other),
    }
}

fn generate_cpu_function(
    name: &Ident,
    params: &[Param],
    domain: DomainKind,
    loop_var: &Ident,
    body: TokenStream,
) -> TokenStream {
    let parameter_list = params.iter().map(|param| {
        let ident = &param.ident;
        let ty = match param.kind {
            ParamKind::ReadCellField(elem) | ParamKind::ReadFaceField(elem) => {
                let elem = elem.rust_tokens();
                quote!(&[#elem])
            }
            ParamKind::MutCellField(elem) | ParamKind::MutFaceField(elem) => {
                let elem = elem.rust_tokens();
                quote!(&mut [#elem])
            }
            ParamKind::ReadMatrix => quote!(&[f64]),
            ParamKind::MutMatrix => quote!(&mut [f64]),
            ParamKind::IndexArray => quote!(&[usize]),
            ParamKind::Scalar => quote!(f64),
            ParamKind::ReduceF64Sum => quote!(&mut f64),
        };
        quote!(#ident: #ty)
    });
    let domain_ident = Ident::new(domain.param_name(), Span::call_site());
    quote! {
        #[allow(clippy::too_many_arguments)]
        pub fn #name(
            #domain_ident: std::ops::Range<usize>,
            #(#parameter_list),*
        ) {
            for #loop_var in #domain_ident {
                #body
            }
        }
    }
}
