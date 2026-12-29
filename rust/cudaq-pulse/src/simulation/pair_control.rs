// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    ffi::c_void,
    fmt, mem,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, slice,
    sync::{Arc, Mutex},
};

use super::{Complex64, sys};
use crate::{
    Error, check_abi,
    module::check_status,
    system::{CouplingControlSamples, PairControlCallback},
};

type CacheKey = ([i64; 2], bool, Vec<[u64; 2]>);
type Rates = Arc<(Vec<Complex64>, Complex64)>;

pub(crate) struct PreparedPairControls {
    controls: Vec<PairControlCallback>,
    values: Mutex<BTreeMap<CacheKey, Rates>>,
}

impl fmt::Debug for PreparedPairControls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedPairControls")
            .field("controls", &self.controls)
            .finish_non_exhaustive()
    }
}

impl PreparedPairControls {
    pub(crate) fn new(controls: Vec<PairControlCallback>) -> Self {
        Self {
            controls,
            values: Mutex::default(),
        }
    }

    fn rates(
        &self,
        control: &PairControlCallback,
        pumped: bool,
        samples: &[sys::cqp_complex_f64],
    ) -> Result<Rates, Error> {
        let key = (
            control.carriers,
            pumped,
            samples
                .iter()
                .map(|z| [z.real.to_bits(), z.imaginary.to_bits()])
                .collect(),
        );
        let poison =
            |_| Error::InvalidSimulationInput("coupling control cache is unavailable".into());
        if let Some(rates) = self.values.lock().map_err(poison)?.get(&key).cloned() {
            return Ok(rates);
        }
        let rates = if pumped {
            let samples: Vec<_> = samples.iter().copied().map(Into::into).collect();
            control.rates(CouplingControlSamples::Pump(&samples))?
        } else {
            let samples: Vec<_> = samples.iter().map(|sample| sample.real).collect();
            control.rates(CouplingControlSamples::Baseband(&samples))?
        };
        let idle = control.idle()?;
        let rates = Arc::new((rates, idle));
        self.values
            .lock()
            .map_err(poison)?
            .insert(key, rates.clone());
        Ok(rates)
    }

    pub(super) fn with_descriptors(
        &self,
        run: impl FnOnce(&[sys::cqp_pair_control_callback]) -> sys::cqp_status,
    ) -> Result<(), Error> {
        // Older preview libraries can accept an options tail but ignore its
        // callbacks. Require the evaluator's ABI before marshalling it.
        check_abi()?;
        let mut contexts: Vec<_> = self
            .controls
            .iter()
            .map(|control| Context {
                prepared: self,
                control,
                error: None,
            })
            .collect();
        let descriptors: Vec<_> = contexts
            .iter_mut()
            .map(|context| sys::cqp_pair_control_callback {
                size: mem::size_of::<sys::cqp_pair_control_callback>(),
                carriers: context.control.carriers,
                evaluate: Some(evaluate),
                context: ptr::from_mut(context).cast(),
            })
            .collect();
        let status = run(&descriptors);
        if let Some(error) = contexts.into_iter().find_map(|context| context.error) {
            return Err(error);
        }
        check_status(status)
    }
}

struct Context<'a> {
    prepared: &'a PreparedPairControls,
    control: &'a PairControlCallback,
    error: Option<Error>,
}

unsafe extern "C" fn evaluate(
    context: *mut c_void,
    pumped: u8,
    samples: sys::cqp_span_complex_f64,
    rates: *mut sys::cqp_complex_f64,
    idle: *mut sys::cqp_complex_f64,
) -> sys::cqp_status {
    if samples.size != mem::size_of_val(&samples) {
        return sys::CQP_ERR_ABI;
    }
    if context.is_null()
        || rates.is_null()
        || idle.is_null()
        || samples.data.is_null()
        || samples.count == 0
        || samples.count > isize::MAX as usize / mem::size_of::<sys::cqp_complex_f64>()
    {
        return sys::CQP_ERR_INVALID_VALUE;
    }
    // SAFETY: The caller provides live, separate buffers for this callback.
    // The descriptor's mutable context is used synchronously by one native call.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The native caller owns samples.count initialized entries.
        let incoming = unsafe { slice::from_raw_parts(samples.data, samples.count) };
        let result = context
            .prepared
            .rates(context.control, pumped != 0, incoming)?;
        for (index, rate) in result.0.iter().enumerate() {
            // SAFETY: The output has samples.count writable entries, and
            // rates() validated the returned length.
            unsafe { rates.add(index).write((*rate).into()) };
        }
        // SAFETY: The caller provided one writable reference rate.
        unsafe { idle.write(result.1.into()) };
        Ok(())
    }));
    match result {
        Ok(Ok(())) => sys::CQP_OK,
        Ok(Err(error)) => {
            context.error = Some(error);
            sys::CQP_ERR_EXECUTION
        }
        Err(_) => {
            context.error = Some(Error::InvalidSimulationInput(
                "coupling control evaluator panicked".into(),
            ));
            sys::CQP_ERR_EXECUTION
        }
    }
}
