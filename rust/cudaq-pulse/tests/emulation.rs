// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::RefCell,
    f64::consts::PI,
    slice::Iter,
    thread,
    time::{Duration, Instant},
};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, ErrorKind, IrLevel, LatencyMode, NS, Scheduled, Target,
    classical::emulation::{
        CallTrace, Channel, ChannelReply, ClassicalHandlerWithHistory, EmulationOptions,
        EmulationRandom, EmulationResult, InProcess, LinkSelector, NumpyEmulationRandom,
        RealtimeChannel, ServiceTime, Transport, device_call_text, emulate, emulate_with,
    },
    classical::qec::DecoderEndpoint,
    compile,
    export::ManifestFunction,
    kernel,
    simulation::{ClassicalHandler, Measurement},
    system::QuantumSystem,
    wire::{Field, Part, Request, Response, Schema, Value},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    blocking: Vec<BlockingOracle>,
    decoder: Oracle,
    history: HistoryOracle,
    service: ServiceOracle,
    wait: Oracle,
}

#[derive(Deserialize)]
struct BlockingOracle {
    fixed_ns: f64,
    outcomes: Vec<i64>,
    calls: Vec<Trace>,
    end_ns: f64,
    late_fraction: f64,
}

#[derive(Deserialize)]
struct HistoryOracle {
    levels: Vec<i64>,
    seen: Vec<Vec<String>>,
    answers: Vec<Vec<u8>>,
}

#[derive(Deserialize)]
struct ServiceOracle {
    answer: f64,
    service_ns: f64,
    shots_count: usize,
    seed: u128,
    transport: ServiceTransport,
    measured: ServiceRun,
    none: ServiceRun,
}

#[derive(Deserialize)]
struct ServiceTransport {
    fixed_ns: f64,
    bytes_per_ns: f64,
}

#[derive(Deserialize)]
struct ServiceRun {
    calls: Vec<Vec<Trace>>,
    ends_ns: Vec<f64>,
    exchanges: Vec<Exchange>,
    late_fraction: f64,
    outcomes: Vec<Vec<i64>>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Exchange {
    request_id: u32,
    request_bytes: usize,
    reply_bytes: usize,
}

#[derive(Deserialize)]
struct Oracle {
    target: serde_json::Value,
    shots_count: usize,
    levels: Vec<i64>,
    jitters: Vec<f64>,
    outcomes: Vec<Vec<i64>>,
    calls: Vec<Vec<Trace>>,
    ends_ns: Vec<f64>,
    late_fraction: f64,
}

#[derive(Deserialize)]
struct Trace {
    function: String,
    submit_ns: f64,
    latency_ns: f64,
    budget_ns: f64,
    in_time: bool,
    inputs: Vec<Vec<u8>>,
    answer: f64,
}

struct Replay<'a> {
    levels: Iter<'a, i64>,
    jitters: Iter<'a, f64>,
}

impl EmulationRandom for Replay<'_> {
    fn outcome(&mut self, _measurement: &Measurement) -> Result<i64, Error> {
        Ok(*self.levels.next().expect("unexpected measurement"))
    }

    fn exponential(&mut self, mean_ns: f64) -> Result<f64, Error> {
        assert_eq!(mean_ns, 300.0);
        Ok(*self.jitters.next().expect("unexpected jitter draw"))
    }
}

fn oracle() -> Reference {
    serde_json::from_str(include_str!("../../../tests/parity/emulation_runs.json")).unwrap()
}

fn decoded_feed_forward(reference: &Oracle) -> Scheduled {
    let target = Target::from_json(reference.target.to_string()).unwrap();
    let links = reference.target["control_system"]["links"]
        .as_array()
        .unwrap();
    let mut decode = ClassicalFunction::new("decode__1", 4500.0);
    decode.minimum_ns = 3000.0;
    decode.nominal_ns = 3500.0;
    decode.link = links.iter().find(|link| link["name"] == "gpu").unwrap()["id"]
        .as_u64()
        .unwrap() as u32;
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    #[kernel]
    fn decoded_feed_forward(decode: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        let mut input = readout_line(&qudit)?;
        let probe = square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = readout(&mut input, probe)?;
        let mut submitted =
            submit_classical(decode, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = wait_classical(&mut submitted, Some(4000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(correction)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "expected a correction and a timeout flag",
            ));
        };
        sync(&mut output, &mut input)?;
        let flip = square(NS.checked_scale(20.0)?, PI / 20.0)?;
        if in_time {
            if *correction {
                drive(&mut output, flip)?;
            }
        } else if measurement {
            drive(&mut output, flip)?;
        }
        Ok(())
    }
    let program = decoded_feed_forward(&target, &decode).unwrap();
    compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn bounded_wait(reference: &Oracle) -> Scheduled {
    let target = Target::from_json(reference.target.to_string()).unwrap();
    let mut gap = ClassicalFunction::new("gap__1", 20.0);
    gap.args = vec![ClassicalType::Bits(1)];
    gap.results = vec![ClassicalType::F64];
    #[kernel]
    fn bounded_wait(gap: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        let mut input = readout_line(&qudit)?;
        let readout_pulse = square(40, 0.05)?;
        let measurement = readout(&mut input, readout_pulse)?;
        let mut submitted =
            submit_classical(gap, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = wait_classical(&mut submitted, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a wait length"));
        };
        let wave = square(20, 0.2)?;
        drive(&mut output, wave)?;
        variable_wait(&mut output, cycles.clone(), 0, Some(200))?;
        sync(&mut output, &mut input)?;
        readout(&mut input, readout_pulse)?;
        Ok(())
    }
    let program = bounded_wait(&target, &gap).unwrap();
    compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

#[test]
fn unsupported_realtime_and_device_call_interoperation_matches_python() {
    let scheduled = decoded_feed_forward(&oracle().decoder);
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let expected = &expected["emulation_interoperation"];
    for (name, error) in [
        (
            "realtime_channel",
            RealtimeChannel::new("libcudaq-realtime.so").unwrap_err(),
        ),
        (
            "device_call_text",
            device_call_text(&scheduled).unwrap_err(),
        ),
    ] {
        assert_eq!(expected[name]["kind"], "UnsupportedError");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(error.error_code(), None);
        assert_eq!(error.to_string(), expected[name]["exact_message"]);
    }
}

fn check(
    reference: &Oracle,
    program: &Scheduled,
    options: &EmulationOptions<'_>,
    python_seed: u128,
    answer: impl Fn(f64) -> Value,
) {
    let mut replay = Replay {
        levels: reference.levels.iter(),
        jitters: reference.jitters.iter(),
    };
    let mut channel = InProcess::new(options.handlers).unwrap();
    let result = emulate_with(program, options, &mut channel, &mut replay).unwrap();
    assert_eq!(replay.levels.len(), 0);
    assert_eq!(replay.jitters.len(), 0);
    check_result(&result, reference, &answer);

    let mut channel = InProcess::new(options.handlers).unwrap();
    let mut seeded = NumpyEmulationRandom::from_seed(python_seed);
    let result = emulate_with(program, options, &mut channel, &mut seeded).unwrap();
    check_result(&result, reference, &answer);
}

fn check_result(result: &EmulationResult, reference: &Oracle, answer: impl Fn(f64) -> Value) {
    assert_eq!(result.outcomes, reference.outcomes);
    assert_eq!(result.ends_ns, reference.ends_ns);
    assert_eq!(result.late_fraction(), reference.late_fraction);
    assert!(result.calls_per_second().is_finite());
    check_calls(&result.calls, &reference.calls, answer);
}

fn check_calls(actual: &[Vec<CallTrace>], expected: &[Vec<Trace>], answer: impl Fn(f64) -> Value) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.function, expected.function);
            assert_eq!(actual.submit_ns, expected.submit_ns);
            assert_eq!(actual.latency_ns, expected.latency_ns);
            assert_eq!(actual.budget_ns, expected.budget_ns);
            assert_eq!(actual.in_time, expected.in_time);
            assert_eq!(
                actual.inputs,
                expected
                    .inputs
                    .iter()
                    .cloned()
                    .map(Value::U8)
                    .collect::<Vec<_>>()
            );
            assert_eq!(actual.answer, [answer(expected.answer)]);
            assert!(actual.waited);
        }
    }
}

#[test]
fn classical_manifest_matches_python() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/emulator_artifacts.json"
    ))
    .unwrap();
    let artifact: serde_json::Value = serde_json::from_str(
        reference["cases"]["bounded_wait"]["artifact"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let program = bounded_wait(&oracle().wait);
    assert_eq!(program.classical_manifest().unwrap(), artifact["manifest"]);
}

#[test]
fn declared_classical_options_match_python_manifest_and_mlir() {
    #[kernel]
    fn scheduled(function: &ClassicalFunction) -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        submit_classical(function, &[ClassicalArgument::Numbers(&[0.25.into()])])?;
        drive(&mut line, square(20, 0.25)?)
    }

    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/classical_declaration_options.json"
    ))
    .unwrap();
    let system = QuantumSystem::from_dict(&reference["system"]).unwrap();
    let target = system.target().unwrap();
    let controls = system.control_configuration().unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let mode = case["mode"].as_str().unwrap();
        let mut function = ClassicalFunction::new(format!("{mode}_choice"), 10.0);
        function.minimum_ns = 3.0;
        function.nominal_ns = 5.0;
        function.link = controls.link_index("control").unwrap();
        function.args = vec![ClassicalType::F64];
        function.results = vec![ClassicalType::F64];
        function.deadline_ns = Some(25.0);
        function.reaction_deadline_ns = Some(30.0);
        function.mode = match mode {
            "bounded" => LatencyMode::Bounded,
            "timeout" => LatencyMode::Timeout(17.0),
            "blocking" => LatencyMode::Blocking,
            _ => panic!("unknown latency mode {mode}"),
        };
        function.lazy_submit = mode == "bounded";
        let kernel = scheduled(&target, &function).unwrap();
        let lowered = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        assert_eq!(
            lowered.classical_manifest().unwrap(),
            case["manifest"],
            "{mode}"
        );
        let mlir = lowered.mlir(IrLevel::Pulse).unwrap();
        let declaration = mlir
            .lines()
            .find(|line| line.contains("classical.callable"))
            .unwrap()
            .trim();
        assert_eq!(declaration, case["callable"].as_str().unwrap(), "{mode}");
    }
}

#[test]
fn custom_channel_applies_service_time_and_measures_wall_time_like_python() {
    struct TimedChannel {
        answer: f64,
        service_ns: f64,
        elapsed: Duration,
        exchanges: Vec<Exchange>,
    }

    impl Channel for TimedChannel {
        fn call(
            &mut self,
            function: &ManifestFunction,
            schema: &Schema,
            request: &[u8],
            _history: &[CallTrace],
        ) -> Result<ChannelReply, Error> {
            let packet = Request::decode(request, Some(function.dispatch_key))?;
            let started = Instant::now();
            thread::sleep(Duration::from_millis(2));
            let payload = schema.pack(Part::Results, &[Field::F64(&[self.answer])])?;
            let bytes = Response {
                status: 0,
                request_id: packet.request_id,
                timestamp: packet.timestamp,
                payload: &payload,
            }
            .encode()?;
            self.elapsed += started.elapsed();
            self.exchanges.push(Exchange {
                request_id: packet.request_id,
                request_bytes: request.len(),
                reply_bytes: bytes.len(),
            });
            Ok(ChannelReply {
                bytes,
                service_ns: self.service_ns,
            })
        }
    }

    let reference = oracle();
    let program = bounded_wait(&reference.wait);
    let service = reference.service;
    let options = EmulationOptions {
        shots_count: service.shots_count,
        transport: Transport {
            fixed_ns: service.transport.fixed_ns,
            bytes_per_ns: service.transport.bytes_per_ns,
            ..Transport::default()
        },
        ..EmulationOptions::default()
    };
    let ignored_service_time = EmulationOptions {
        service_time: ServiceTime::None,
        ..options
    };
    for (options, expected) in [
        (&options, &service.measured),
        (&ignored_service_time, &service.none),
    ] {
        let mut channel = TimedChannel {
            answer: service.answer,
            service_ns: service.service_ns,
            elapsed: Duration::ZERO,
            exchanges: Vec::new(),
        };
        let mut random = NumpyEmulationRandom::from_seed(service.seed);
        let started = Instant::now();
        let result = emulate_with(&program, options, &mut channel, &mut random).unwrap();
        let elapsed = started.elapsed().as_secs_f64();
        assert_eq!(channel.exchanges, expected.exchanges);
        assert_eq!(result.outcomes, expected.outcomes);
        assert_eq!(result.ends_ns, expected.ends_ns);
        assert_eq!(result.late_fraction(), expected.late_fraction);
        check_calls(&result.calls, &expected.calls, |answer| {
            Value::F64(vec![answer])
        });
        assert!(channel.elapsed > Duration::ZERO);
        assert!(channel.elapsed.as_secs_f64() <= result.wall_s && result.wall_s <= elapsed);
        assert_eq!(
            result.calls_per_second(),
            expected.exchanges.len() as f64 / result.wall_s
        );
    }
}

#[test]
fn decoder_emulation_matches_two_hundred_python_shots() {
    let reference = &oracle().decoder;
    let program = decoded_feed_forward(reference);
    let decode = |inputs: &[Value]| Ok(inputs.to_vec());
    let options = EmulationOptions {
        shots_count: reference.shots_count,
        handlers: &[ClassicalHandler {
            function: "decode__1",
            handle: &decode,
        }],
        transport: Transport {
            fixed_ns: 1500.0,
            jitter_ns: 300.0,
            ..Transport::default()
        },
        service_time: ServiceTime::None,
        ..EmulationOptions::default()
    };
    check(reference, &program, &options, 1, |answer| {
        Value::U8(vec![answer as u8])
    });
    let options = EmulationOptions {
        seed: Some(1),
        shots_count: 4,
        ..options
    };
    let first = emulate(&program, &options).unwrap();
    let second = emulate(&program, &options).unwrap();
    assert_eq!(first.outcomes, second.outcomes);
    assert_eq!(first.calls, second.calls);
}

#[test]
fn bounded_reply_moves_the_rest_of_the_shot_as_in_python() {
    let reference = &oracle().wait;
    let program = bounded_wait(reference);
    let gap = |inputs: &[Value]| {
        let [Value::U8(bits)] = inputs else {
            return Err(Error::InvalidWireInput("expected the measured bit"));
        };
        Ok(vec![Value::F64(vec![f64::from(bits[0]) * 100.0])])
    };
    let ignored = Transport {
        fixed_ns: 100.0,
        ..Transport::default()
    };
    let transport = Transport {
        fixed_ns: 2.0,
        bytes_per_ns: 10.0,
        ..Transport::default()
    };
    let options = EmulationOptions {
        shots_count: reference.shots_count,
        handlers: &[ClassicalHandler {
            function: "gap__1",
            handle: &gap,
        }],
        transport: ignored,
        link_transports: &[
            (LinkSelector::Name("decoder"), ignored),
            (LinkSelector::Id(0), transport),
        ],
        service_time: ServiceTime::None,
        ..EmulationOptions::default()
    };
    check(reference, &program, &options, 17, |answer| {
        Value::F64(vec![answer])
    });
}

fn blocking_program(reference: &Oracle) -> Scheduled {
    let target = Target::from_json(reference.target.to_string()).unwrap();
    let mut decide = ClassicalFunction::new("decide__1", 200.0);
    decide.mode = LatencyMode::Blocking;
    decide.args = vec![ClassicalType::Bits(1)];
    decide.results = vec![ClassicalType::Bits(1)];
    let mut log = ClassicalFunction::new("log__1", 200.0);
    log.link = 1;
    log.args.clone_from(&decide.args);
    log.results.clone_from(&decide.results);
    #[kernel]
    fn blocking_reply(decide: &ClassicalFunction, log: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        let mut input = readout_line(&qudit)?;
        let probe = square(300, 0.05)?;
        let measured = readout(&mut input, probe)?;
        let measurements = [measured];
        let args = [ClassicalArgument::Measurements(&measurements)];
        submit_classical(log, &args)?;
        let mut pending = submit_classical(decide, &args)?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Bit(flip)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected one answer bit"));
        };
        sync(&mut output, &mut input)?;
        let pulse = square(40, 0.1)?;
        if *flip {
            drive(&mut output, pulse)?;
        }
        sync(&mut output, &mut input)?;
        let measured = readout(&mut input, probe)?;
        let mut pending = submit_classical(log, &[ClassicalArgument::Measurements(&[measured])])?;
        wait_classical(&mut pending, None)?;
        Ok(())
    }
    let kernel = blocking_reply(&target, &decide, &log).unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

#[test]
fn blocking_replies_and_discarded_answers_match_python() {
    let reference = oracle();
    let program = blocking_program(&reference.decoder);
    let echo = |inputs: &[Value]| Ok(inputs.to_vec());
    let always_false = |_: &[Value]| Ok(vec![Value::U8(vec![0])]);
    let mut channel = InProcess::new(&[
        ClassicalHandler {
            function: "decide",
            handle: &always_false,
        },
        ClassicalHandler {
            function: "decide__1",
            handle: &echo,
        },
        ClassicalHandler {
            function: "log",
            handle: &echo,
        },
    ])
    .unwrap();
    for expected in &reference.blocking {
        let transport = Transport {
            fixed_ns: expected.fixed_ns,
            ..Transport::default()
        };
        let logger = Transport {
            fixed_ns: 120.0,
            ..Transport::default()
        };
        let options = EmulationOptions {
            link_transports: &[
                (LinkSelector::Name("gpu"), transport),
                (LinkSelector::Name("controller"), logger),
            ],
            service_time: ServiceTime::None,
            ..EmulationOptions::default()
        };
        let mut replay = Replay {
            levels: expected.outcomes.iter(),
            jitters: [].iter(),
        };
        let result = emulate_with(&program, &options, &mut channel, &mut replay).unwrap();
        assert_eq!(result.outcomes, std::slice::from_ref(&expected.outcomes));
        assert_eq!(result.ends_ns, [expected.end_ns]);
        assert_eq!(result.late_fraction(), expected.late_fraction);
        assert_eq!(result.calls[0].len(), expected.calls.len());
        for (index, (actual, expected)) in result.calls[0].iter().zip(&expected.calls).enumerate() {
            assert_eq!(actual.waited, index != 0);
            assert_eq!(actual.function, expected.function);
            assert_eq!(actual.in_time, expected.in_time);
            assert_eq!(actual.submit_ns, expected.submit_ns);
            assert_eq!(actual.budget_ns, expected.budget_ns);
            assert_eq!(actual.latency_ns, expected.latency_ns);
            assert_eq!(actual.answer, [Value::U8(vec![1])]);
        }
    }
}

#[test]
fn in_process_history_is_per_shot_and_matches_python_dispatch() {
    let reference = oracle();
    let program = blocking_program(&reference.decoder);
    let expected = reference.history;
    let seen = RefCell::new(Vec::new());
    let record = |history: &[CallTrace]| {
        seen.borrow_mut().push(
            history
                .iter()
                .map(|call| call.function.clone())
                .collect::<Vec<_>>(),
        );
    };
    let bit = |values: &[Value]| {
        let [Value::U8(bits)] = values else {
            panic!("expected one bit field");
        };
        let [value] = bits.as_slice() else {
            panic!("expected a scalar bit");
        };
        *value
    };
    let remember = |inputs: &[Value], history: &[CallTrace]| {
        record(history);
        let previous = history.last().map_or(0, |call| bit(&call.answer));
        Ok(vec![Value::U8(vec![bit(inputs) ^ previous])])
    };
    let decide = |_: &[Value], history: &[CallTrace]| {
        record(history);
        Ok(vec![Value::U8(vec![1 ^ bit(&history[0].answer)])])
    };
    let unexpected =
        |_: &[Value]| Err(Error::InvalidWireInput("selected a lower-priority handler"));
    let base_decide = |inputs: &[Value], _: &[CallTrace]| unexpected(inputs);
    let mut channel = InProcess::new_with_history(
        &[ClassicalHandler {
            function: "log__1",
            handle: &unexpected,
        }],
        &[
            ClassicalHandlerWithHistory {
                function: "log",
                handle: &remember,
            },
            ClassicalHandlerWithHistory {
                function: "decide",
                handle: &base_decide,
            },
            ClassicalHandlerWithHistory {
                function: "decide__1",
                handle: &decide,
            },
        ],
    )
    .unwrap();
    let options = EmulationOptions {
        shots_count: expected.answers.len(),
        service_time: ServiceTime::None,
        ..EmulationOptions::default()
    };
    let mut replay = Replay {
        levels: expected.levels.iter(),
        jitters: [].iter(),
    };
    let result = emulate_with(&program, &options, &mut channel, &mut replay).unwrap();
    assert_eq!(result.outcomes.concat(), expected.levels);
    assert_eq!(*seen.borrow(), expected.seen);
    let answers: Vec<Vec<_>> = result
        .calls
        .iter()
        .map(|calls| calls.iter().map(|call| bit(&call.answer)).collect())
        .collect();
    assert_eq!(answers, expected.answers);
}

struct StubReply {
    status: i32,
    response_id: Option<u32>,
}

impl Channel for StubReply {
    fn call(
        &mut self,
        function: &ManifestFunction,
        schema: &Schema,
        request: &[u8],
        _history: &[CallTrace],
    ) -> Result<ChannelReply, Error> {
        let packet = Request::decode(request, Some(function.dispatch_key))?;
        let payload = if self.status == 0 {
            schema.pack(Part::Results, &[Field::U8(&[1])])?
        } else {
            Vec::new()
        };
        Ok(ChannelReply {
            bytes: Response {
                status: self.status,
                request_id: self.response_id.unwrap_or(packet.request_id),
                timestamp: packet.timestamp,
                payload: &payload,
            }
            .encode()?,
            service_ns: 0.0,
        })
    }
}

fn diagnostic_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap()
}

fn assert_execution_metadata(error: &Error, expected: &serde_json::Value) {
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.error_code().is_none() && expected["code"].is_null());
    assert!(error.location().is_none() && expected["location"].is_null());
    let problems: Vec<_> = error
        .problems()
        .map(|problem| serde_json::json!({"message": problem.message, "fix": problem.fix}))
        .collect();
    assert_eq!(serde_json::json!(problems), expected["problems"]);
}

#[test]
fn failed_host_response_diagnostic_matches_python() {
    let fixture = diagnostic_fixture();
    let program = decoded_feed_forward(&oracle().decoder);
    for case in fixture["emulation_host_failures"].as_array().unwrap() {
        assert_eq!(case["kind"], "ExecutionError");
        let status = i32::try_from(case["status"].as_i64().unwrap()).unwrap();
        let error = emulate_with(
            &program,
            &EmulationOptions::default(),
            &mut StubReply {
                status,
                response_id: None,
            },
            &mut NumpyEmulationRandom::from_seed(1),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ClassicalHostFailure { .. }));
        assert_execution_metadata(&error, case);
        assert_eq!(error.to_string(), case["exact_message"]);
    }
}

#[test]
fn repeated_host_response_diagnostic_matches_python() {
    let fixture = diagnostic_fixture();
    let case = &fixture["emulation_response_mismatch"];
    assert_eq!(case["kind"], "ExecutionError");
    let program = decoded_feed_forward(&oracle().decoder);
    let error = emulate_with(
        &program,
        &EmulationOptions {
            shots_count: 2,
            ..EmulationOptions::default()
        },
        &mut StubReply {
            status: 0,
            response_id: Some(0),
        },
        &mut NumpyEmulationRandom::from_seed(1),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Error::ClassicalResponseMismatch {
            request_id: 1,
            response_id: 0,
            ..
        }
    ));
    assert_execution_metadata(&error, case);
    assert_eq!(error.to_string(), case["exact_message"]);
}

#[test]
fn decoder_not_ready_uses_timeout_and_requires_one_for_an_answer() {
    let target = Target::from_json(oracle().wait.target.to_string()).unwrap();
    let return_not_ready = |_: &[Value]| Err(Error::ClassicalNotReady);
    let options = EmulationOptions {
        handlers: &[ClassicalHandler {
            function: "get_corrections__0_1",
            handle: &return_not_ready,
        }],
        service_time: ServiceTime::None,
        seed: Some(1),
        ..EmulationOptions::default()
    };
    #[kernel]
    fn not_ready(timeout: Option<f64>) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut input = readout_line(&qudit)?;
        let pulse = square(40, 0.05)?;
        let endpoint = DecoderEndpoint::new(0, 0)?;
        let mut call = qec_get_corrections(endpoint, 1, false, 100.0)?;
        let reply = wait_classical(&mut call, timeout)?;
        let Some(in_time) = reply.in_time else {
            return Ok(());
        };
        if in_time {
            readout(&mut input, pulse)?;
        }
        Ok(())
    }
    for timeout in [Some(20.0), None] {
        let kernel = not_ready(&target, timeout).unwrap();
        let program = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let result = emulate(&program, &options);
        if timeout.is_some() {
            let result = result.unwrap();
            assert!(result.outcomes[0].is_empty());
            assert_eq!(result.late_fraction(), 1.0);
            let call = &result.calls[0][0];
            assert!(call.answer.is_empty());
            assert!(!call.in_time);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(
                error,
                Error::DecoderNotReadyWithoutTimeout { request_id: 0, .. }
            ));
            let fixture = diagnostic_fixture();
            let case = &fixture["emulation_decoder_without_timeout"];
            assert_eq!(case["kind"], "ExecutionError");
            assert_execution_metadata(&error, case);
            assert_eq!(
                error.to_string(),
                case["message_template"]
                    .as_str()
                    .unwrap()
                    .replace("{request_id}", "0"),
            );
        }
    }
}

#[test]
#[ignore = "requires permission to bind a UDP loopback socket"]
fn udp_replies_use_the_service_time_footer_and_ignore_padding() {
    use std::{net::UdpSocket, thread, time::Duration};

    use cudaq_pulse::{
        classical::emulation::UdpChannel,
        wire::{Request, Response},
    };

    let server = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = server.local_addr().unwrap();
    server
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let service = thread::spawn(move || {
        let mut buffer = [0; 128];
        let (len, peer) = server.recv_from(&mut buffer).unwrap();
        let packet = Request::decode(&buffer[..len], None).unwrap();
        assert_eq!(packet.request_id, 0);
        assert_eq!(packet.payload, &[1]);
        let mut answer = Response {
            status: 0,
            request_id: packet.request_id,
            timestamp: packet.timestamp,
            payload: packet.payload,
        }
        .encode()
        .unwrap();
        answer.extend_from_slice(&0x4355_5154u32.to_le_bytes());
        answer.extend_from_slice(&25u64.to_le_bytes());
        answer.resize(128, 0);
        server.send_to(&answer, peer).unwrap();
    });

    let program = decoded_feed_forward(&oracle().decoder);
    let options = EmulationOptions {
        transport: Transport {
            fixed_ns: 3.0,
            bytes_per_ns: 1.0,
            ..Transport::default()
        },
        ..EmulationOptions::default()
    };
    let mut channel = UdpChannel::connect(address, 128, Duration::from_secs(2)).unwrap();
    let mut replay = Replay {
        levels: [1].iter(),
        jitters: [].iter(),
    };
    let result = emulate_with(&program, &options, &mut channel, &mut replay).unwrap();
    service.join().unwrap();
    let [call] = &result.calls[0][..] else {
        panic!("expected one decoder call");
    };
    assert_eq!(call.latency_ns, 81.0);
    assert_eq!(call.answer, [Value::U8(vec![1])]);
}
