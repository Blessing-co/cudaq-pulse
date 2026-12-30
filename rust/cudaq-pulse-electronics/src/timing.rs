// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

/// The continued-fraction denominator bound used for controller clocks.
pub fn controller_ratio(own: f64, program: f64) -> Option<[u64; 2]> {
    let value = BigRational::from_float(own / program)?;
    if !value.is_positive() {
        return None;
    }
    let chosen = limit_denominator(value, 10_000);
    if (chosen.to_f64()? * program - own).abs() > 1e-9 * own {
        return None;
    }
    let numerator = chosen.numer().to_u64()?;
    (numerator != 0).then_some([numerator, chosen.denom().to_u64()?])
}

/// Closest rational with at most `bound` in its denominator, for positive clocks and periods.
pub fn limit_denominator(value: BigRational, bound: u64) -> BigRational {
    let max = BigInt::from(bound);
    let (mut a, mut b, mut c, mut d) = (0.into(), 1.into(), 1.into(), 0.into());
    let (mut n, mut den) = (value.numer().clone(), value.denom().clone());
    loop {
        let term = &n / &den;
        let next_den = &b + &term * &d;
        if next_den > max {
            let k = (&max - &b) / &d;
            let first = BigRational::new(&a + &k * &c, &b + &k * &d);
            let second = BigRational::new(c, d);
            break if (&second - &value).abs() <= (&first - &value).abs() {
                second
            } else {
                first
            };
        }
        (a, c) = (c.clone(), &a + &term * &c);
        (b, d) = (d, next_den);
        let remainder = n - &term * &den;
        if remainder.is_zero() {
            break BigRational::new(c, d);
        }
        (n, den) = (den, remainder);
    }
}
