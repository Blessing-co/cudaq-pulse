// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, Error,
    classical::{Bits, HostFunction, Length},
    simulation::{CallHandler, ClassicalHandler},
    wire::{Field, FunctionCodec, Value},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    argument: [u8; 3],
    answer: [u8; 9],
    request: Vec<u8>,
    response: Vec<u8>,
}

fn expand_bits([a, b, c]: Bits<3>) -> Bits<9> {
    [b, a, c, a, c, b, b, c, a]
}

#[test]
fn fixed_bit_host_matches_python_packets() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/fixed_bit_host.json"))?;
    let host =
        HostFunction::fixed_bits::<3, 9>(ClassicalFunction::new("expand_bits", 20.0), expand_bits)?;
    let declaration = host.declaration();
    assert_eq!(declaration.args, [ClassicalType::Bits(3)]);
    assert_eq!(declaration.results, [ClassicalType::Bits(9)]);
    let answer = host.submit(fixture.argument.map(|bit| bit != 0));
    assert_eq!(
        answer.timed_result(),
        (true, &fixture.answer.map(|bit| bit != 0))
    );

    let codec = FunctionCodec::new(declaration)?;
    let packet = codec.encode_request(&[Field::U8(&fixture.argument)], 17, 23, None)?;
    assert_eq!(packet, fixture.request);
    let (request, arguments) = codec.decode_request(&packet, None)?;
    let handle = host.wire_handler();
    let registration = ClassicalHandler {
        function: &declaration.name,
        handle: &handle,
    };
    let response = (registration.handle)(&arguments)?;
    assert_eq!(response, [Value::U8(fixture.answer.to_vec())]);
    let [Value::U8(answer)] = response.as_slice() else {
        panic!("the fixed bit function returns one field")
    };
    assert_eq!(
        codec.encode_answer(
            &[Field::U8(answer)],
            request.request_id,
            request.timestamp,
            0
        )?,
        fixture.response,
    );
    assert!(
        codec
            .encode_answer(&[Field::U8(&answer[..8])], 17, 23, 0)
            .is_err()
    );
    for malformed in [Value::U8(vec![1, 0]), Value::U8(vec![1, 2, 0])] {
        assert!(matches!(
            (registration.handle)(&[malformed]),
            Err(Error::InvalidWireInput(_)),
        ));
    }
    Ok(())
}

#[test]
fn fixed_bit_host_rejects_unusable_declarations() {
    let mut conflicting = ClassicalFunction::new("expand_bits", 20.0);
    conflicting.results = vec![ClassicalType::Bits(8)];
    assert!(HostFunction::fixed_bits::<3, 9>(conflicting, expand_bits).is_err());

    let empty = ClassicalFunction::new("empty", 20.0);
    assert!(HostFunction::fixed_bits::<0, 1>(empty, |[]| [false]).is_err());
}

#[test]
fn fixed_width_recovers_a_value_dependent_result() -> Result<(), Box<dyn std::error::Error>> {
    let function = HostFunction::fixed_bits(
        ClassicalFunction::new("fixed_result", 20.0),
        |bits: Bits<4>| {
            if bits[0] {
                bits
            } else {
                [bits[1], bits[2], bits[3], false]
            }
        },
    )?;
    assert_eq!(function.declaration().results, [ClassicalType::Bits(4)]);
    for (bits, expected) in [
        ([true, false, true, true], [true, false, true, true]),
        ([false, true, false, true], [true, false, true, false]),
    ] {
        assert_eq!(function.submit(bits).into_result(), expected);
    }
    Ok(())
}

#[test]
fn fixed_width_recovers_when_python_inference_cannot_follow_the_loop()
-> Result<(), Box<dyn std::error::Error>> {
    #[derive(Deserialize)]
    struct ShiftRegisterFixture {
        name: String,
        cases: Vec<ShiftRegisterCase>,
    }

    #[derive(Deserialize)]
    struct ShiftRegisterCase {
        input: [u8; 12],
        answer: [u8; 2],
        request: Vec<u8>,
        response: Vec<u8>,
    }

    let fixture: ShiftRegisterFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/classical_fixed_shift_register.json"
    ))?;
    let host =
        HostFunction::fixed_bits::<12, 2>(ClassicalFunction::new(fixture.name, 20.0), |bits| {
            let mut stages = [false; 10];
            for bit in bits {
                stages.rotate_right(1);
                stages[0] = bit;
            }
            [stages[0], stages[9]]
        })?;
    let declaration = host.declaration();
    assert_eq!(declaration.args, [ClassicalType::Bits(12)]);
    assert_eq!(declaration.results, [ClassicalType::Bits(2)]);
    let codec = FunctionCodec::new(declaration)?;
    let handle = host.wire_handler();
    for case in fixture.cases {
        let packet = codec.encode_request(&[Field::U8(&case.input)], 7, 11, None)?;
        assert_eq!(packet, case.request);
        let (request, fields) = codec.decode_request(&packet, None)?;
        let answer = handle(&fields)?;
        let [Value::U8(answer)] = answer.as_slice() else {
            panic!("the fixed shift register returns one bit field");
        };
        assert_eq!(answer.as_slice(), case.answer.as_slice());
        assert_eq!(
            codec.encode_answer(
                &[Field::U8(answer)],
                request.request_id,
                request.timestamp,
                0
            )?,
            case.response,
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct FixedLengthCase {
    count: i64,
    bits: FixedLengthPacket<[u8; 4]>,
    integers: FixedLengthPacket<[i32; 4]>,
}

#[derive(Deserialize)]
struct FixedLengthPacket<T> {
    answer: T,
    request: Vec<u8>,
    response: Vec<u8>,
}

#[test]
fn a_runtime_integer_has_a_fixed_typed_reply() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<FixedLengthCase> =
        serde_json::from_str(include_str!("../../../tests/parity/fixed_length_host.json"))?;
    let bits = HostFunction::fixed(
        ClassicalFunction::new("fixed_runtime_prefix", 20.0),
        |count: i64| -> Length<bool, 4> { std::array::from_fn(|index| (index as i64) < count) },
    )?;
    let integers = HostFunction::fixed(
        ClassicalFunction::new("fixed_runtime_values", 20.0),
        |count: i64| -> Length<i32, 4> {
            std::array::from_fn(|index| i32::try_from(count + index as i64).unwrap())
        },
    )?;
    assert_eq!(bits.declaration().args, [ClassicalType::I64]);
    assert_eq!(bits.declaration().results, [ClassicalType::Bits(4)]);
    assert_eq!(integers.declaration().args, [ClassicalType::I64]);
    assert_eq!(integers.declaration().results, [ClassicalType::I32Array(4)]);
    for case in cases {
        assert_eq!(
            bits.submit(case.count).into_result(),
            case.bits.answer.map(|bit| bit != 0)
        );
        assert_eq!(
            integers.submit(case.count).into_result(),
            case.integers.answer
        );
        check_packet(
            bits.declaration(),
            &bits.wire_handler(),
            case.count,
            &case.bits,
            Value::U8(case.bits.answer.into()),
        )?;
        check_packet(
            integers.declaration(),
            &integers.wire_handler(),
            case.count,
            &case.integers,
            Value::I32(case.integers.answer.into()),
        )?;
    }
    Ok(())
}

fn check_packet<T>(
    declaration: &ClassicalFunction,
    handler: &CallHandler<'_>,
    count: i64,
    fixture: &FixedLengthPacket<T>,
    expected: Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let codec = FunctionCodec::new(declaration)?;
    let packet = codec.encode_request(&[Field::I64(&[count])], 17, 23, None)?;
    assert_eq!(packet, fixture.request);
    let (request, fields) = codec.decode_request(&packet, None)?;
    let registration = ClassicalHandler {
        function: &declaration.name,
        handle: handler,
    };
    let answer = (registration.handle)(&fields)?;
    assert_eq!(answer, [expected]);
    let field = match answer.as_slice() {
        [Value::U8(values)] => Field::U8(values),
        [Value::I32(values)] => Field::I32(values),
        _ => panic!("the fixed callback returns one array field"),
    };
    assert_eq!(
        codec.encode_answer(&[field], request.request_id, request.timestamp, 0)?,
        fixture.response
    );
    Ok(())
}

#[test]
fn a_fixed_tuple_validates_inputs_before_dispatch() -> Result<(), Box<dyn std::error::Error>> {
    let calls = std::cell::Cell::new(0);
    let host = HostFunction::fixed(
        ClassicalFunction::new("mixed", 20.0),
        |(bits, count): (Bits<2>, i64)| {
            calls.set(calls.get() + 1);
            (count, bits)
        },
    )?;
    let declaration = host.declaration();
    assert_eq!(
        declaration.args,
        [ClassicalType::Bits(2), ClassicalType::I64]
    );
    assert_eq!(
        declaration.results,
        [ClassicalType::I64, ClassicalType::Bits(2)]
    );
    let handle = host.wire_handler();
    for malformed in [
        vec![Value::I64(vec![2]), Value::U8(vec![1, 0])],
        vec![Value::U8(vec![2, 0]), Value::I64(vec![2])],
        vec![Value::U8(vec![1, 0]), Value::I64(vec![2, 3])],
        vec![Value::U8(vec![1, 0])],
        vec![
            Value::U8(vec![1, 0]),
            Value::I64(vec![2]),
            Value::I64(vec![3]),
        ],
    ] {
        assert!(matches!(
            handle(&malformed),
            Err(Error::InvalidWireInput(_))
        ));
    }
    assert_eq!(calls.get(), 0);
    assert_eq!(
        handle(&[Value::U8(vec![1, 0]), Value::I64(vec![2])])?,
        [Value::I64(vec![2]), Value::U8(vec![1, 0])]
    );
    assert_eq!(calls.get(), 1);

    let mut conflicting = ClassicalFunction::new("wrong", 20.0);
    conflicting.args = vec![ClassicalType::I32];
    assert!(HostFunction::fixed(conflicting, |count: i64| [count > 0]).is_err());
    let empty = ClassicalFunction::new("empty", 20.0);
    assert!(HostFunction::fixed(empty, |(): ()| -> Bits<0> { [] }).is_err());
    Ok(())
}
