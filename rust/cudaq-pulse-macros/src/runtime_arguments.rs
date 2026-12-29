// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Attribute, Error, Expr, FnArg, Ident, ItemFn, Meta, Pat, PatIdent, PathArguments, Type,
    ext::IdentExt,
};

enum Kind {
    Float,
    FloatArray(Expr),
    Integer,
    Qudit,
    Register(Expr),
}

struct Argument {
    name: String,
    binding: PatIdent,
    attributes: Vec<Attribute>,
    kind: Kind,
}

#[derive(Default)]
pub(super) struct RuntimeArguments {
    arguments: Vec<Argument>,
}

impl RuntimeArguments {
    pub(super) fn extract(function: &mut ItemFn) -> syn::Result<Self> {
        let mut retained = syn::punctuated::Punctuated::new();
        let mut arguments: Vec<Argument> = Vec::new();
        for arg in std::mem::take(&mut function.sig.inputs) {
            let FnArg::Typed(argument) = &arg else {
                retained.push(arg);
                continue;
            };
            let mut markers = argument
                .attrs
                .iter()
                .filter(|attr| attr.path().is_ident("runtime"));
            let Some(marker) = markers.next() else {
                retained.push(arg);
                continue;
            };
            if !matches!(marker.meta, Meta::Path(_)) || markers.next().is_some() {
                return Err(Error::new_spanned(
                    marker,
                    "expected one bare #[runtime] attribute",
                ));
            }
            if argument
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
            {
                return Err(Error::new_spanned(
                    arg,
                    "apply conditional compilation to the whole kernel when it has runtime arguments",
                ));
            }
            let Pat::Ident(binding) = &*argument.pat else {
                return Err(Error::new_spanned(
                    &argument.pat,
                    "a runtime argument needs a name",
                ));
            };
            if binding.by_ref.is_some() || binding.subpat.is_some() {
                return Err(Error::new_spanned(
                    binding,
                    "a runtime argument needs a plain name",
                ));
            }
            let name = binding.ident.unraw().to_string();
            if arguments.iter().any(|argument| argument.name == name) {
                return Err(Error::new_spanned(
                    binding,
                    "duplicate runtime argument name",
                ));
            }
            arguments.push(Argument {
                name,
                binding: binding.clone(),
                attributes: argument
                    .attrs
                    .iter()
                    .filter(|attr| !attr.path().is_ident("runtime"))
                    .cloned()
                    .collect(),
                kind: kind(&argument.ty)?,
            });
        }
        function.sig.inputs = retained;
        Ok(Self { arguments })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.arguments.is_empty()
    }

    pub(super) fn signature(&self, function: &ItemFn, name: &Ident) -> TokenStream {
        let visibility = &function.vis;
        let conditions = function
            .attrs
            .iter()
            .filter(|attr| attr.path().is_ident("cfg"));
        let names = self.arguments.iter().map(|argument| &argument.name);
        quote! {
            #(#conditions)*
            /// Named runtime arguments in declaration order.
            #visibility const #name: &[&str] = &[#(#names),*];
        }
    }

    pub(super) fn recording(
        &self,
        builder: &Ident,
    ) -> (Vec<TokenStream>, Vec<TokenStream>, TokenStream) {
        let mut declarations = Vec::new();
        let mut numeric = Vec::new();
        let mut numeric_count = quote!(0usize);
        let mut carrier_count = quote!(0usize);
        for Argument {
            name,
            binding,
            attributes,
            kind,
        } in &self.arguments
        {
            let init = match kind {
                Kind::Float | Kind::Integer => {
                    numeric
                        .push(quote!(::cudaq_pulse::__rt::RuntimeNumericArgument::Scalar(#name)));
                    let index = numeric_count;
                    numeric_count = slot_sum(&index, quote!(1usize));
                    let dtype = match kind {
                        Kind::Float => quote!(::cudaq_pulse::NumericType::F64),
                        _ => quote!(::cudaq_pulse::NumericType::I64),
                    };
                    quote!(::cudaq_pulse::__rt::runtime_numeric(#builder, #index, #name, #dtype)?)
                }
                Kind::FloatArray(length) => {
                    numeric.push(quote!(::cudaq_pulse::__rt::RuntimeNumericArgument::FloatArray(#name, #length)));
                    let first = numeric_count;
                    numeric_count = slot_sum(&first, quote!(#length));
                    quote!(::cudaq_pulse::__rt::runtime_float_array::<{#length}>(#builder, #first, #name)?)
                }
                Kind::Qudit => {
                    let init =
                        quote!(::cudaq_pulse::__rt::runtime_carrier(#builder, #carrier_count)?);
                    carrier_count = slot_sum(&carrier_count, quote!(1usize));
                    init
                }
                Kind::Register(length) => {
                    let init = quote!(::cudaq_pulse::__rt::runtime_register::<{#length}>(#builder, #carrier_count)?);
                    carrier_count = slot_sum(&carrier_count, quote!(#length));
                    init
                }
            };
            declarations.push(quote!(#(#attributes)* let #binding = #init;));
        }
        (declarations, numeric, carrier_count)
    }
}

fn slot_sum(left: &TokenStream, right: TokenStream) -> TokenStream {
    quote!((#left).checked_add(#right).ok_or(::cudaq_pulse::BuildError::ValueOverflow)?)
}

fn terminal_name(ty: &Type) -> Option<&Ident> {
    let Type::Path(ty) = ty else { return None };
    let segment = ty.path.segments.last()?;
    (ty.qself.is_none() && matches!(segment.arguments, PathArguments::None))
        .then_some(&segment.ident)
}

fn kind(ty: &Type) -> syn::Result<Kind> {
    if let Some(name) = terminal_name(ty) {
        if name == "f64" {
            return Ok(Kind::Float);
        }
        if name == "i64" {
            return Ok(Kind::Integer);
        }
        if name == "Qudit" {
            return Ok(Kind::Qudit);
        }
    }
    if let Type::Array(array) = ty
        && let Some(name) = terminal_name(&array.elem)
    {
        if name == "Qudit" {
            return Ok(Kind::Register(array.len.clone()));
        }
        if name == "f64" {
            return Ok(Kind::FloatArray(array.len.clone()));
        }
    }
    Err(Error::new_spanned(
        ty,
        "a runtime argument takes f64, i64, [f64; N], Qudit or [Qudit; N]",
    ))
}
