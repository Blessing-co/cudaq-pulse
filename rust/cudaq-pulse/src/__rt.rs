// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use crate::{
    BlockPolicy, BuildError, BuildResult, Chosen, ClassicalBit, Cond, Expr, Kernel, KernelReturn,
    LoopMode, Measurement, NumericType, Qudit, ReturningKernel, Target,
    builder::float_array_element_name,
};

pub use crate::builder::KernelBuilder as Recorder;

/// Report an assertion raised at the kernel's source location.
#[track_caller]
pub fn check(
    recorder: &Recorder<'_>,
    condition: bool,
    message: impl Into<String>,
) -> BuildResult<()> {
    recorder.check(condition, message)
}

/// Decoder messages recorded by the kernel macro.
pub mod qec {
    pub use crate::classical::qec::recording::{
        enqueue_syndromes, enqueue_syndromes_mapped, get_corrections, get_corrections_with_latency,
        get_logical_measurements, reset_decoder,
    };
}

/// Record the body produced by the kernel attribute.
#[inline]
pub fn record<'a>(
    name: &'static str,
    arguments: &'static str,
    target: &'a Target,
    body: impl FnOnce(&mut Recorder<'a>) -> BuildResult<()>,
) -> BuildResult<Kernel<'a>> {
    let mut kernel = Kernel::new(name, target, body)?;
    kernel.signature.arguments = arguments;
    Ok(kernel)
}

/// Record a kernel with a return value projected from later shots.
pub fn record_returning<'a, R: KernelReturn>(
    name: &'static str,
    arguments: &'static str,
    target: &'a Target,
    body: impl FnOnce(&mut Recorder<'a>) -> BuildResult<R>,
) -> BuildResult<ReturningKernel<'a, R>> {
    ReturningKernel::record(name, arguments, target, body)
}

/// Declare a runtime numeric argument and return its symbolic expression.
#[track_caller]
pub fn runtime_numeric(
    recorder: &mut Recorder<'_>,
    index: usize,
    name: &'static str,
    dtype: NumericType,
) -> BuildResult<Expr> {
    recorder.declare_numeric_parameter(index, name, dtype)
}

/// Declare an array of runtime float expressions.
#[track_caller]
pub fn runtime_float_array<const N: usize>(
    recorder: &mut Recorder<'_>,
    first: usize,
    name: &'static str,
) -> BuildResult<[Expr; N]> {
    recorder.declare_float_array(first, name)
}

/// Bind a declared runtime carrier slot.
#[track_caller]
pub fn runtime_carrier(recorder: &mut Recorder<'_>, index: usize) -> BuildResult<Qudit> {
    recorder.runtime_qudit(i64::try_from(index).map_err(|_| BuildError::ValueOverflow)?)
}

/// Bind the consecutive runtime slots of a declared register.
#[track_caller]
pub fn runtime_register<const N: usize>(
    recorder: &mut Recorder<'_>,
    first: usize,
) -> BuildResult<[Qudit; N]> {
    let end = first.checked_add(N).ok_or(BuildError::ValueOverflow)?;
    let mut qudits = [None; N];
    for (qudit, index) in qudits.iter_mut().zip(first..end) {
        *qudit = Some(runtime_carrier(recorder, index)?);
    }
    Ok(qudits.map(|qudit| qudit.expect("each declared runtime slot was bound")))
}

/// One declaration in the numeric portion of a kernel signature.
pub enum RuntimeNumericArgument {
    /// A scalar's slot name.
    Scalar(&'static str),
    /// An array's group name and number of numeric slots.
    FloatArray(&'static str, usize),
}

/// Check that manual runtime bindings agree with the macro's declaration.
pub fn validate_runtime_arguments(
    kernel: &Kernel<'_>,
    numeric: &[RuntimeNumericArgument],
    carriers: usize,
) -> BuildResult<()> {
    let mut names = kernel.runtime_parameter_names();
    let matches = numeric.iter().all(|argument| match *argument {
        RuntimeNumericArgument::Scalar(name) => names.next() == Some(name),
        RuntimeNumericArgument::FloatArray(name, len) => (0..len).all(|index| {
            names
                .next()
                .is_some_and(|slot| slot == float_array_element_name(name, index))
        }),
    });
    if !matches
        || names.next().is_some()
        || usize::try_from(kernel.runtime_qudit_count()) != Ok(carriers)
    {
        return Err(BuildError::InvalidInput(
            "recorded runtime arguments differ from the kernel declaration",
        ));
    }
    Ok(())
}

/// Return a host value and record why this kernel specializes on it.
#[track_caller]
pub fn static_value(
    value: f64,
    parameter: &'static str,
    operation: &'static str,
    recorder: &mut Recorder<'_>,
) -> f64 {
    recorder.warn_specialization(parameter, operation);
    value
}

/// Apply the recording controls shared with inline kernel helpers.
pub fn set_recording_options(
    recorder: &mut Recorder<'_>,
    unroll_threshold: Option<usize>,
    max_traced_operations: Option<usize>,
) {
    if let Some(threshold) = unroll_threshold {
        recorder.unroll_threshold = threshold;
    }
    if let Some(budget) = max_traced_operations {
        recorder.max_traced_operations = budget;
    }
}

/// Use the kernel's tracing threshold to record or unroll a fixed-shape range.
#[track_caller]
pub fn repeat<'a>(
    builder: &mut Recorder<'a>,
    range: Range<impl TryInto<i64>>,
    calls: usize,
    mut body: impl FnMut(&mut Recorder<'a>) -> BuildResult<()>,
) -> BuildResult<()> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if end <= start {
        return Ok(());
    }
    let trips = end.checked_sub(start).ok_or(BuildError::LimitExceeded(
        "a pulse loop may have at most i64::MAX trips",
    ))?;
    if trips as u64 > (builder.unroll_threshold / calls.max(1)) as u64 {
        return builder.repeat(start, end, 1, body);
    }
    for _ in start..end {
        body(builder)?;
    }
    Ok(())
}

/// Apply an explicit loop mode to a fixed-shape pulse body.
#[track_caller]
pub fn repeat_with_mode<'a>(
    range: Range<impl TryInto<i64>>,
    mode: LoopMode,
    mut body: impl FnMut(&mut Recorder<'a>) -> BuildResult<()>,
    builder: &mut Recorder<'a>,
) -> BuildResult<()> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if start < end && end.checked_sub(start).is_none() {
        return Err(BuildError::LimitExceeded(
            "a pulse loop may have at most i64::MAX trips",
        ));
    }
    match mode {
        LoopMode::Recorded => builder.repeat(start, end, 1, body),
        LoopMode::Expanded => (start..end).try_for_each(|_| body(builder)),
    }
}

/// Record a fixed-shape range whose body can exit on a measurement.
#[track_caller]
pub fn repeat_measurement<'a>(
    builder: &mut Recorder<'a>,
    range: Range<impl TryInto<i64>>,
    name: &str,
    body: impl FnMut(&mut Recorder<'a>) -> BuildResult<Measurement>,
) -> BuildResult<()> {
    repeat_measurement_with_result(range, name, body, builder).map(|_| ())
}

/// Record a named measurement as the result of a counted loop.
#[track_caller]
pub fn repeat_measurement_with_result<'a>(
    range: Range<impl TryInto<i64>>,
    name: &str,
    body: impl FnOnce(&mut Recorder<'a>) -> BuildResult<Measurement>,
    builder: &mut Recorder<'a>,
) -> BuildResult<Option<Measurement>> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if end > start {
        builder.repeat_named_measurement(start, end, 1, name, body)
    } else {
        Ok(None)
    }
}

/// Record a condition loop while preserving the value captured before it.
#[track_caller]
pub fn repeat_condition<'a, T: Into<crate::Condition>>(
    range: Range<impl TryInto<i64>>,
    name: &str,
    entering: impl Into<crate::Condition>,
    body: impl FnOnce(&mut Recorder<'a>) -> BuildResult<T>,
    builder: &mut Recorder<'a>,
) -> BuildResult<crate::Condition> {
    let out_of_range = |_| BuildError::LimitExceeded("a pulse loop bound must fit in i64");
    let start = range.start.try_into().map_err(out_of_range)?;
    let end = range.end.try_into().map_err(out_of_range)?;
    if start < end && end.checked_sub(start).is_none() {
        return Err(BuildError::LimitExceeded(
            "a pulse loop may have at most i64::MAX trips",
        ));
    }

    let entering = entering.into();
    let stand_in = if start < end {
        Some(builder.stand_in_condition(entering)?)
    } else {
        None
    };
    let carried = stand_in
        .as_ref()
        .map_or(entering, crate::builder::StandInCondition::condition);
    let result = builder.repeat_condition(start, end, 1, carried, Some(name), |builder, _| {
        body(builder).map(Into::into)
    })?;
    if let Some(stand_in) = stand_in {
        builder.serve_condition_stand_in(stand_in, None)?;
    }
    Ok(result)
}

/// Record a scoped body with its own scheduling policy.
#[track_caller]
pub fn timing_block<'a>(
    policy: BlockPolicy,
    name: &str,
    max_duration_cycles: Option<i64>,
    body: impl FnOnce(&mut Recorder<'a>) -> BuildResult<()>,
    builder: &mut Recorder<'a>,
) -> BuildResult<()> {
    builder.block(policy, name, max_duration_cycles, body)
}

/// A host decision or a recorded condition accepted by the kernel attribute.
#[diagnostic::on_unimplemented(
    message = "a pulse branch needs a bool, measurement, classical answer bit, or Cond"
)]
pub trait Condition {
    /// Run a host arm or record every reachable runtime arm.
    fn branch<'a>(
        self,
        builder: &mut Recorder<'a>,
        arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()>;
}

/// Lower a statement branch using the condition's kernel semantics.
#[track_caller]
pub fn if_<'a>(
    builder: &mut Recorder<'a>,
    condition: impl Condition,
    arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
) -> BuildResult<()> {
    condition.branch(builder, arm)
}

/// A host or chosen match subject accepted by a literal-pattern match statement.
pub trait MatchSubject<T> {
    /// Run the first matching arm, or record the match over reachable outcomes.
    fn match_<'a>(
        &self,
        builder: &mut Recorder<'a>,
        patterns: &[&[T]],
        arm: impl FnMut(&mut Recorder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()>;
}

impl<T: PartialEq> MatchSubject<T> for T {
    fn match_<'a>(
        &self,
        builder: &mut Recorder<'a>,
        patterns: &[&[T]],
        mut arm: impl FnMut(&mut Recorder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        let index = patterns
            .iter()
            .position(|pattern| pattern.contains(self))
            .unwrap_or(patterns.len());
        arm(builder, index)
    }
}

impl<T: PartialEq> MatchSubject<T> for Chosen<T> {
    #[track_caller]
    fn match_<'a>(
        &self,
        builder: &mut Recorder<'a>,
        patterns: &[&[T]],
        arm: impl FnMut(&mut Recorder<'a>, usize) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.match_(self, patterns, arm)
    }
}

/// A condition that can select a value from two branch outputs.
#[diagnostic::on_unimplemented(
    message = "a pulse value branch needs a bool, measurement, or classical answer bit"
)]
pub trait ValueCondition<T> {
    /// The host value or a recorded choice between values.
    type Output;

    /// Run the selected host arm or record the possible runtime values.
    fn choose<'a>(
        self,
        builder: &mut Recorder<'a>,
        arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<T>,
    ) -> BuildResult<Self::Output>;
}

/// Lower a value branch using the condition's kernel semantics.
#[track_caller]
pub fn choose<'a, C, T>(
    builder: &mut Recorder<'a>,
    condition: C,
    arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<T>,
) -> BuildResult<C::Output>
where
    C: ValueCondition<T>,
{
    condition.choose(builder, arm)
}

impl<T> ValueCondition<T> for bool {
    type Output = T;

    #[track_caller]
    fn choose<'a>(
        self,
        builder: &mut Recorder<'a>,
        mut arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<T>,
    ) -> BuildResult<T> {
        arm(builder, self)
    }
}

impl Condition for bool {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut Recorder<'a>,
        mut arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        arm(builder, self)
    }
}

macro_rules! direct_condition {
    ($($ty:ty),+) => {$(
        impl Condition for $ty {
            #[track_caller]
            fn branch<'a>(
                self,
                builder: &mut Recorder<'a>,
                arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
            ) -> BuildResult<()> {
                builder.if_(self, arm)
            }
        }

        impl<T> ValueCondition<T> for $ty {
            type Output = Chosen<T>;

            #[track_caller]
            fn choose<'a>(
                self,
                builder: &mut Recorder<'a>,
                mut arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<T>,
            ) -> BuildResult<Self::Output> {
                let (mut yes, mut no) = (None, None);
                let condition = crate::Condition::from(self);
                builder.if_(condition, |builder, taken| {
                    let value = Chosen::value(arm(builder, taken)?);
                    if taken {
                        yes = Some(value);
                    } else {
                        no = Some(value);
                    }
                    Ok(())
                })?;
                match (yes, no) {
                    (Some(yes), Some(no)) => Chosen::select(condition, yes, no),
                    (Some(value), None) | (None, Some(value)) => Ok(value),
                    (None, None) => unreachable!("at least one pulse branch is reachable"),
                }
            }
        }
    )+};
}

direct_condition!(crate::Condition, Measurement, ClassicalBit);

impl Condition for &Cond {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut Recorder<'a>,
        arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.if_cond(self, arm)
    }
}

impl Condition for Cond {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut Recorder<'a>,
        arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        (&self).branch(builder, arm)
    }
}

impl Condition for Chosen<bool> {
    #[track_caller]
    fn branch<'a>(
        self,
        builder: &mut Recorder<'a>,
        arm: impl FnMut(&mut Recorder<'a>, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        builder.if_short_circuit(&Cond::from(&self), arm)
    }
}
