// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{BuildError, BuildResult, ClassicalFunction, ClassicalType, Error, wire::Value};

/// A fixed number of classical bits, in wire order.
pub type Bits<const N: usize> = [bool; N];

/// A classical declaration with a typed implementation for calls on the host.
pub struct HostFunction<F> {
    declaration: ClassicalFunction,
    implementation: F,
}

impl<F> HostFunction<F> {
    /// Attach a Rust implementation to a classical declaration.
    #[doc = include_str!("../python_links/classical/HostFunction/new.md")]
    pub fn new(declaration: ClassicalFunction, implementation: F) -> Self {
        Self {
            declaration,
            implementation,
        }
    }

    /// Declare one bit-array argument and one bit-array result from the Rust types.
    ///
    /// A declaration with an existing signature must agree with these widths.
    /// The declaration supplies the name, timing, link, and dispatch settings.
    ///
    /// ```compile_fail,E0271
    /// use cudaq_pulse::{ClassicalFunction, classical::{Bits, HostFunction}};
    ///
    /// fn wrong_width(bits: Bits<2>) -> Bits<2> {
    ///     bits
    /// }
    ///
    /// let declaration = ClassicalFunction::new("decode", 20.0);
    /// let _ = HostFunction::fixed_bits::<2, 3>(declaration, wrong_width);
    /// ```
    #[doc = include_str!("../python_links/classical/HostFunction/fixed_bits.md")]
    pub fn fixed_bits<const INPUT: usize, const OUTPUT: usize>(
        mut declaration: ClassicalFunction,
        implementation: F,
    ) -> BuildResult<FixedBitHostFunction<F, INPUT, OUTPUT>>
    where
        F: Fn(Bits<INPUT>) -> Bits<OUTPUT>,
    {
        if [INPUT, OUTPUT]
            .into_iter()
            .any(|width| width == 0 || u32::try_from(width).is_err())
        {
            return Err(BuildError::InvalidInput(
                "fixed bit widths must be positive and fit in u32",
            ));
        }
        let args = [ClassicalType::Bits(INPUT)];
        let results = [ClassicalType::Bits(OUTPUT)];
        if declaration.random_count.is_some()
            || (!declaration.args.is_empty() && declaration.args != args)
            || (!declaration.results.is_empty() && declaration.results != results)
        {
            return Err(BuildError::InvalidInput(
                "classical declaration does not match the fixed bit signature",
            ));
        }
        declaration.args = args.to_vec();
        declaration.results = results.to_vec();
        Ok(FixedBitHostFunction(HostFunction::new(
            declaration,
            implementation,
        )))
    }

    /// The signature and link used when referring to the function in a kernel.
    pub fn declaration(&self) -> &ClassicalFunction {
        &self.declaration
    }

    /// Run the host implementation immediately and return its ready answer.
    pub fn submit<Args, R>(&self, arguments: Args) -> HostAnswer<R>
    where
        F: Fn(Args) -> R,
    {
        HostAnswer((self.implementation)(arguments))
    }
}

/// A host function whose declaration and implementation share fixed bit widths.
pub struct FixedBitHostFunction<F, const INPUT: usize, const OUTPUT: usize>(HostFunction<F>);

impl<F, const INPUT: usize, const OUTPUT: usize> FixedBitHostFunction<F, INPUT, OUTPUT>
where
    F: Fn(Bits<INPUT>) -> Bits<OUTPUT>,
{
    /// The fixed wire signature and link to use when recording a kernel call.
    pub fn declaration(&self) -> &ClassicalFunction {
        self.0.declaration()
    }

    /// Run the fixed-width host implementation immediately.
    pub fn submit(&self, arguments: Bits<INPUT>) -> HostAnswer<Bits<OUTPUT>> {
        self.0.submit(arguments)
    }

    /// Adapt this function to decoded wire fields for simulation or emulation.
    ///
    /// For simulation, use the returned closure as `ClassicalHandler::handle`
    /// and the declaration's name as `ClassicalHandler::function`.
    pub fn wire_handler(&self) -> impl Fn(&[Value]) -> Result<Vec<Value>, Error> + '_ {
        |fields| {
            let [Value::U8(bits)] = fields else {
                return Err(Error::InvalidWireInput("expected one packed bit field"));
            };
            let bits: &[u8; INPUT] = bits.as_slice().try_into().map_err(|_| {
                Error::InvalidWireInput("bit field width does not match the declaration")
            })?;
            if bits.iter().any(|&bit| bit > 1) {
                return Err(Error::InvalidWireInput(
                    "bit field contains a value above one",
                ));
            }
            let answer = self.submit(bits.map(|bit| bit != 0)).into_result();
            Ok(vec![Value::U8(answer.into_iter().map(u8::from).collect())])
        }
    }
}

/// The completed answer of a classical function submitted on the host.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostAnswer<R>(R);

impl<R> HostAnswer<R> {
    /// A host submission has completed by the time it returns.
    pub const fn done(&self) -> bool {
        true
    }

    /// Borrow the result of the completed call.
    pub const fn result(&self) -> &R {
        &self.0
    }

    /// Return the in-time flag and value in the shape of a timed kernel call.
    pub const fn timed_result(&self) -> (bool, &R) {
        (true, &self.0)
    }

    /// Take ownership of the completed call's result.
    pub fn into_result(self) -> R {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn host_submit_completes_once_before_the_answer_is_read() {
        let calls = Cell::new(0);
        let declaration = ClassicalFunction::new("host_counter", 50.0);
        let function = HostFunction::new(declaration, |increment: usize| {
            calls.set(calls.get() + 1);
            vec![increment]
        });
        let answer = function.submit(7);
        assert_eq!(calls.get(), 1);
        assert!(answer.done());
        assert_eq!(answer.result(), &[7]);
        assert_eq!(answer.timed_result(), (true, &vec![7]));
        assert_eq!(answer.into_result(), vec![7]);
        assert_eq!(calls.get(), 1);
        assert_eq!(function.declaration().name, "host_counter");
    }
}
