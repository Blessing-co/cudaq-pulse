// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    fmt::{self, Write},
};

use serde_json::Number;

/// An f64 printed with Python's decimal digits and exponent notation.
pub(crate) struct PythonFloat(pub f64);

impl fmt::Display for PythonFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut text = String::new();
        write_python_float(self.0, &mut text);
        f.write_str(&text)
    }
}

pub(crate) fn write_python_float(value: f64, out: &mut String) {
    if value.is_nan() {
        out.push_str("nan");
        return;
    }
    if value.is_sign_negative() {
        out.push('-');
    }
    if value.is_infinite() {
        out.push_str("inf");
        return;
    }
    // Use the JSON formatter's shortest, round-to-even digits. The standard
    // Rust float formatter resolves some decimal ties away from zero.
    let number = Number::from_f64(value.abs()).expect("finite float");
    let text = number.as_str();
    let (mantissa, exponent) = text.split_once('e').map_or((text, 0), |(mantissa, exp)| {
        (mantissa, exp.parse::<i32>().expect("JSON exponent"))
    });
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let digits = mantissa.replace('.', "");
    let Some(start) = digits.find(|digit| digit != '0') else {
        out.push_str("0.0");
        return;
    };
    let digits = digits[start..].trim_end_matches('0');
    let exponent = exponent + point as i32 - start as i32 - 1;
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        write!(out, "e{exponent:+03}").expect("writing to a String");
        return;
    }

    if exponent < 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-1 - exponent) as usize));
        out.push_str(digits);
    } else {
        let point = exponent as usize + 1;
        if point >= digits.len() {
            out.push_str(digits);
            out.extend(std::iter::repeat_n('0', point - digits.len()));
            out.push_str(".0");
        } else {
            let (integer, fraction) = digits.split_at(point);
            out.push_str(integer);
            out.push('.');
            out.push_str(fraction);
        }
    }
}

/// A float printed with Python's `g` format, defaulting to six significant digits.
pub(crate) struct PythonGeneral(pub f64);

impl fmt::Display for PythonGeneral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.is_finite() {
            return PythonFloat(self.0).fmt(f);
        }
        fn trim_fraction(text: &str) -> &str {
            if text.contains('.') {
                text.trim_end_matches('0').trim_end_matches('.')
            } else {
                text
            }
        }
        let precision = f.precision().unwrap_or(6).max(1);
        let decimals = precision - 1;
        let scientific = format!("{:.decimals$e}", self.0);
        let (mantissa, exponent) = scientific.split_once('e').expect("scientific notation");
        let exponent: i32 = exponent.parse().expect("a decimal exponent");
        if exponent >= -4 && (exponent < 0 || (exponent as usize) < precision) {
            let decimals = if exponent < 0 {
                decimals + exponent.unsigned_abs() as usize
            } else {
                decimals - exponent as usize
            };
            f.write_str(trim_fraction(&format!("{:.decimals$}", self.0)))
        } else {
            write!(f, "{}e{exponent:+03}", trim_fraction(mantissa))
        }
    }
}

/// Sequence formatting with the Python tuple delimiters and singleton comma.
pub(crate) struct PythonTuple<'a, T>(pub &'a [T]);

impl<T: fmt::Display> fmt::Display for PythonTuple<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_python_tuple(f, self.0.iter())
    }
}

pub(crate) fn write_python_tuple(
    f: &mut fmt::Formatter<'_>,
    entries: impl ExactSizeIterator<Item = impl fmt::Display>,
) -> fmt::Result {
    let singleton = entries.len() == 1;
    f.write_str("(")?;
    for (index, entry) in entries.enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        entry.fmt(f)?;
    }
    if singleton {
        f.write_str(",")?;
    }
    f.write_str(")")
}

/// Write keyword arguments while omitting fields at their defaults.
#[derive(Default)]
pub(crate) struct PythonArguments {
    has_arguments: bool,
}

impl PythonArguments {
    pub(crate) fn write(
        &mut self,
        f: &mut fmt::Formatter<'_>,
        name: &str,
        value: impl fmt::Display,
    ) -> fmt::Result {
        self.write_with(f, name, |f| value.fmt(f))
    }

    pub(crate) fn write_with(
        &mut self,
        f: &mut fmt::Formatter<'_>,
        name: &str,
        value: impl FnOnce(&mut fmt::Formatter<'_>) -> fmt::Result,
    ) -> fmt::Result {
        if self.has_arguments {
            f.write_str(", ")?;
        }
        self.has_arguments = true;
        write!(f, "{name}=")?;
        value(f)
    }
}

/// An optional value using Python's spelling for the missing case.
pub(crate) struct PythonOption<T>(pub Option<T>);

impl<T: fmt::Display> fmt::Display for PythonOption<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("None"),
        }
    }
}

/// A string written with Python repr quoting and character escapes.
pub(crate) struct PythonString<'a>(pub &'a str);

impl fmt::Display for PythonString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let quote = if self.0.contains('\'') && !self.0.contains('"') {
            '"'
        } else {
            '\''
        };
        f.write_char(quote)?;
        for character in self.0.chars() {
            match character {
                c if c == quote || c == '\\' => write!(f, "\\{c}")?,
                '\t' => f.write_str("\\t")?,
                '\n' => f.write_str("\\n")?,
                '\r' => f.write_str("\\r")?,
                '"' | '\'' => f.write_char(character)?,
                c if printable(c) => f.write_char(c)?,
                c => {
                    let code = u32::from(c);
                    match code {
                        0..=0xff => write!(f, "\\x{code:02x}")?,
                        0x100..=0xffff => write!(f, "\\u{code:04x}")?,
                        _ => write!(f, "\\U{code:08x}")?,
                    }
                }
            }
        }
        f.write_char(quote)
    }
}

fn printable(character: char) -> bool {
    if character.is_ascii() {
        return !character.is_ascii_control();
    }
    // A join control can appear in an identifier but Python escapes it.
    if matches!(character, '\u{200c}' | '\u{200d}') {
        return false;
    }
    // Rust also escapes combining marks in debug strings. Keep the printable
    // marks identified by their character properties, including the enclosing
    // marks that do not occur in identifiers.
    character.escape_debug().next() == Some(character)
        || character.is_alphabetic()
        || unicode_ident::is_xid_continue(character)
        || matches!(
            character,
            '\u{0488}'..='\u{0489}'
                | '\u{1abe}'
                | '\u{20dd}'..='\u{20e0}'
                | '\u{20e2}'..='\u{20e4}'
                | '\u{a670}'..='\u{a672}'
        )
}

/// Choose the highest-scoring spelling above Python's default cutoff.
pub(crate) fn closest<'a>(name: &str, known: &[&'a str]) -> Option<&'a str> {
    let needle: Vec<_> = name.chars().collect();
    let mut positions: HashMap<_, Vec<_>> = HashMap::new();
    for (index, &ch) in needle.iter().enumerate() {
        positions.entry(ch).or_default().push(index);
    }
    // For long names Python excludes popular characters from the index.
    // They may still grow an adjacent matching block.
    if needle.len() >= 200 {
        positions.retain(|_, occurrences| occurrences.len() <= needle.len() / 100 + 1);
    }
    let mut best = None;
    for &key in known {
        let key_len = key.chars().count();
        let total = needle.len() + key_len;
        if 10 * needle.len().min(key_len) < 3 * total {
            continue;
        }
        let candidate: Vec<_> = key.chars().collect();
        let matched = matching_chars(&candidate, &needle, &positions);
        let score = if total == 0 {
            1.0
        } else {
            2.0 * matched as f64 / total as f64
        };
        if score >= 0.6 && best.is_none_or(|old| (score, key) > old) {
            best = Some((score, key));
        }
    }
    best.map(|(_, key)| key)
}

fn matching_chars(a: &[char], b: &[char], positions: &HashMap<char, Vec<usize>>) -> usize {
    let mut pending = vec![(0..a.len(), 0..b.len())];
    let mut count = 0;
    let mut previous: HashMap<usize, usize> = HashMap::new();
    let mut current = HashMap::new();
    while let Some((a_range, b_range)) = pending.pop() {
        let (mut first_a, mut first_b, mut length) = (a_range.start, b_range.start, 0);
        previous.clear();
        for i in a_range.clone() {
            current.clear();
            if let Some(occurrences) = positions.get(&a[i]) {
                let lower = occurrences.partition_point(|&j| j < b_range.start);
                for &j in occurrences[lower..]
                    .iter()
                    .take_while(|&&j| j < b_range.end)
                {
                    let size = j
                        .checked_sub(1)
                        .and_then(|j| previous.get(&j))
                        .copied()
                        .unwrap_or(0)
                        + 1;
                    current.insert(j, size);
                    if size > length {
                        (first_a, first_b, length) = (i + 1 - size, j + 1 - size, size);
                    }
                }
            }
            std::mem::swap(&mut previous, &mut current);
        }
        while first_a > a_range.start && first_b > b_range.start && a[first_a - 1] == b[first_b - 1]
        {
            first_a -= 1;
            first_b -= 1;
            length += 1;
        }
        while first_a + length < a_range.end
            && first_b + length < b_range.end
            && a[first_a + length] == b[first_b + length]
        {
            length += 1;
        }
        if length == 0 {
            continue;
        }
        count += length;
        if first_a > a_range.start && first_b > b_range.start {
            pending.push((a_range.start..first_a, b_range.start..first_b));
        }
        let (end_a, end_b) = (first_a + length, first_b + length);
        if end_a < a_range.end && end_b < b_range.end {
            pending.push((end_a..a_range.end, end_b..b_range.end));
        }
    }
    count
}
