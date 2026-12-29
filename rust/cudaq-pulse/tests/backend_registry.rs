// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Arc, Barrier,
    atomic::{AtomicUsize, Ordering},
};

use cudaq_pulse::{
    backends::{
        Backend, BackendError, BackendProblem, BackendRegistry, BackendValidator, FORMAT,
        FlatProgram, GROUP, MissingBackend, STRUCTURED_FORMAT,
    },
    system::{Problem, ProblemKind, QuantumSystem},
};
use serde_json::{Value, json};

const ORACLE: &str =
    include_str!("../../../tests/parity/fixtures/backend_registry_diagnostics.json");

#[derive(Clone)]
struct FixtureBackend(&'static str);

impl Backend for FixtureBackend {
    type Artifact = ();
    type Output = ();

    fn name(&self) -> &str {
        "fixture"
    }

    fn backend_id(&self) -> Option<&str> {
        Some(self.0)
    }

    fn control_system(&self) -> Value {
        Value::Null
    }

    fn formats(&self) -> &[&str] {
        match self.0 {
            "unsupported" => &["cudaq-pulse.controller/3"],
            "empty" => &[],
            "structured" => &[STRUCTURED_FORMAT],
            _ => &[FORMAT],
        }
    }

    fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
        Ok(())
    }

    fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
        Ok(())
    }
}

#[test]
fn backend_registry_diagnostics_match_python() -> Result<(), BackendError> {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let failure = &oracle["execution"];
    let error = BackendError::Execution(failure["message"].as_str().unwrap().into());
    assert_eq!(error.to_string(), failure["display"].as_str().unwrap());
    assert_unlocated(&error, failure);

    let registry = BackendRegistry::default();
    for case in oracle["invalid_names"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let error = registry
            .register(name, || Ok(FixtureBackend("unused")))
            .unwrap_err();
        assert_eq!(error.to_string(), case["message"].as_str().unwrap());
    }
    assert!(registry.available().is_empty());
    for case in oracle["formats"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let formats = if case["formats"].as_array().unwrap().is_empty() {
            "empty"
        } else {
            "unsupported"
        };
        registry.register(name, move || Ok(FixtureBackend(formats)))?;
        let error = registry
            .get(name)
            .err()
            .expect("incompatible backend formats");
        assert!(matches!(error, BackendError::Incompatible(_)));
        assert_eq!(error.to_string(), case["message"].as_str().unwrap());
        assert_unlocated(&error, case);
    }
    for case in oracle["missing"].as_array().unwrap() {
        let wanted = case["name"].as_str().unwrap();
        let registry = BackendRegistry::<FixtureBackend>::default();
        for name in case["available"].as_array().unwrap() {
            registry.register(name.as_str().unwrap(), || {
                panic!("missing-name diagnosis must not load available factories")
            })?;
        }
        let error = registry.get(wanted).err().expect("missing backend name");
        let BackendError::NotFound(missing) = &error else {
            panic!("expected a missing backend, got {error}");
        };
        assert_eq!(missing.name, wanted);
        assert_eq!(missing.available, registry.available());
        assert_eq!(error.to_string(), case["message"].as_str().unwrap());
        assert_unlocated(&error, case);
    }
    Ok(())
}

fn assert_unlocated(error: &BackendError, case: &Value) {
    assert_eq!(
        error.problems().len(),
        case["problems"].as_array().unwrap().len()
    );
    assert_eq!(error.location().is_none(), case["location"].is_null());
}

fn backend_problem(row: &Value) -> BackendProblem {
    let mut detail = BackendProblem::from(Problem {
        kind: ProblemKind::Invalid,
        message: row["message"].as_str().unwrap().to_owned(),
        path: row["path"].as_str().unwrap().to_owned(),
        value: row.get("value").cloned(),
        fix: row["fix"].as_str().map(str::to_owned),
    });
    detail.file = row["file"].as_str().map(Into::into);
    detail.line = row["line"].as_u64().map(|line| line as usize);
    detail.column = row["column"].as_u64().map(|column| column as usize);
    detail.source = row["source"].as_str().map(str::to_owned);
    detail
}

#[test]
fn backend_factory_problems_and_validation_refusals_match_python() -> Result<(), BackendError> {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let reference = &oracle["supplied"];
    let problems: Vec<_> = reference["metadata"]["problems"]
        .as_array()
        .unwrap()
        .iter()
        .map(backend_problem)
        .collect();
    let location = backend_problem(&reference["metadata"]["location"]);
    let registry = BackendRegistry::<FixtureBackend>::default();

    for case in reference["cases"].as_array().unwrap() {
        let kind = case["kind"].as_str().unwrap().to_owned();
        let header = case["header"].as_str().unwrap().to_owned();
        let missing = reference["missing"].as_str().unwrap().to_owned();
        let reported = problems.clone();
        let incompatible = kind == "IncompatibleBackendError";
        registry.register("annotated", move || {
            let error = match kind.as_str() {
                "BackendNotFoundError" => BackendError::NotFound(MissingBackend {
                    name: missing.clone(),
                    available: Vec::new(),
                }),
                "IncompatibleBackendError" => BackendError::Incompatible(header.clone()),
                "BackendError" => BackendError::Execution(header.clone()),
                _ => unreachable!("unknown fixture error kind"),
            };
            Err(error.with_problems(reported.clone()))
        })?;
        let error = registry.get("annotated").err().unwrap();
        assert_eq!(error.problems(), problems.as_slice());
        assert_eq!(error.location(), Some(&location));
        assert_eq!(error.to_string(), case["display"]);
        assert_eq!(error.is_incompatible(), incompatible);

        if incompatible {
            let mut validator = BackendValidator::new("fixture");
            let program = FlatProgram::from_value(json!({
                "format": FORMAT, "clock_ghz": 2.0, "lines": [], "events": [],
            }))?;
            let artifact = validator.check_program::<()>("annotated", &program, Err(error), |_| {
                panic!("an annotated refusal cannot produce readback")
            });
            assert!(artifact.is_none());
            validator.check_probe("probe", "unsupported format", registry.get("annotated"));
            let report = validator.finish();
            let row = &report.rows()[0];
            assert_eq!(
                json!([row.status.to_string(), row.name, row.detail]),
                reference["validation_row"]
            );
            assert_eq!(report.rows()[1].status.to_string(), "PASS");
        }
    }

    let capped =
        BackendError::Execution("too many problems".into())
            .with_problems(vec![problems[0].clone(); 11]);
    assert_eq!(capped.problems().len(), 11);
    assert!(capped.location().is_none());
    assert_eq!(capped.to_string(), reference["capped"]);
    Ok(())
}

#[test]
fn backend_group_and_format_checks_match_python() -> Result<(), BackendError> {
    assert_eq!(GROUP, "cudaq_pulse.backends");
    let registry = BackendRegistry::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let factory_calls = calls.clone();
    registry.register("future", move || {
        factory_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("unsupported"))
    })?;
    registry.register("structured", || Ok(FixtureBackend("structured")))?;
    assert_eq!(registry.available(), ["future", "structured"]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    for _ in 0..2 {
        assert_eq!(
            registry.get("future").err().unwrap().to_string(),
            "backend 'future' reads cudaq-pulse.controller/3; this cudaq-pulse exports cudaq-pulse.controller/1 and cudaq-pulse.controller/2"
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(registry.get("structured")?.formats(), [STRUCTURED_FORMAT]);
    Ok(())
}

#[cfg(feature = "linked-backends")]
#[test]
fn linked_factories_preserve_python_lazy_lookup_and_override_precedence() -> Result<(), BackendError>
{
    use cudaq_pulse::backends::LinkedBackend;

    static INSTALLED_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn installed() -> Result<FixtureBackend, BackendError> {
        INSTALLED_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("installed"))
    }

    const REGISTER: [LinkedBackend<FixtureBackend>; 3] = [
        LinkedBackend::new("fixture", || {
            Err(BackendError::Execution("shadowed factory".into()))
        }),
        LinkedBackend::new("vendor.fixture", || Ok(FixtureBackend("vendor"))),
        LinkedBackend::new("fixture", installed),
    ];
    let registry = BackendRegistry::from_linked(&REGISTER);
    assert_eq!(registry.available(), ["fixture", "vendor.fixture"]);
    let error = registry
        .get("vendor.fixtur")
        .err()
        .expect("missing backend");
    let BackendError::NotFound(missing) = &error else {
        panic!("expected a missing backend, got {error}");
    };
    assert_eq!(missing.available, ["fixture", "vendor.fixture"]);
    assert!(error.to_string().contains("did you mean 'vendor.fixture'?"));
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 0);
    registry.register("fixture", || Ok(FixtureBackend("runtime")))?;
    let dynamic = registry.get("fixture")?;
    assert_eq!(dynamic.backend_id(), Some("runtime"));
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 0);
    registry.unregister("fixture");
    let linked = registry.get("fixture")?;
    assert_eq!(linked.backend_id(), Some("installed"));
    assert_eq!(registry.get("vendor.fixture")?.backend_id(), Some("vendor"));
    registry.register("fixture", || Ok(FixtureBackend("unsupported")))?;
    assert!(matches!(
        registry.get("fixture"),
        Err(BackendError::Incompatible(_))
    ));
    registry.unregister("fixture");
    assert!(Arc::ptr_eq(&linked, &registry.get("fixture")?));
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(dynamic.backend_id(), Some("runtime"));
    Ok(())
}

#[test]
fn explicit_registration_matches_python_lookup_and_replacement() -> Result<(), BackendError> {
    let registry = Arc::new(BackendRegistry::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let factory_calls = calls.clone();
    registry.register("fixture", move || {
        factory_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("first"))
    })?;
    let registry_ref = Arc::downgrade(&registry);
    registry.register("alias", move || {
        let registry = registry_ref.upgrade().unwrap();
        assert_eq!(registry.available(), ["alias", "fixture"]);
        Ok(registry.get("fixture")?.as_ref().clone())
    })?;

    assert_eq!(registry.available(), ["alias", "fixture"]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(registry.get("alias")?.backend_id(), Some("first"));
    let original = registry.get("fixture")?;
    assert!(Arc::ptr_eq(&original, &registry.get("fixture")?));
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let registry_ref = Arc::downgrade(&registry);
    registry.register("fixture", move || {
        registry_ref
            .upgrade()
            .unwrap()
            .register("fixture", || Ok(FixtureBackend("replacement")))?;
        Ok(FixtureBackend("in progress"))
    })?;
    assert_eq!(registry.get("fixture")?.backend_id(), Some("in progress"));
    assert_eq!(registry.get("fixture")?.backend_id(), Some("replacement"));
    assert!(matches!(
        registry.register("invalid name", || Ok(FixtureBackend("unused"))),
        Err(BackendError::Incompatible(message)) if message.contains("identifier")
    ));
    registry.unregister("fixture");
    registry.unregister("fixture");
    assert_eq!(registry.available(), ["alias"]);
    assert!(matches!(
        registry.get("fixture"),
        Err(BackendError::NotFound(_))
    ));
    assert_eq!(original.backend_id(), Some("first"));
    Ok(())
}

#[test]
fn concurrent_lookups_share_the_first_published_backend() -> Result<(), BackendError> {
    let registry = BackendRegistry::default();
    let start = Barrier::new(3);
    registry.register("fixture", || Ok(FixtureBackend("from factory")))?;
    std::thread::scope(|scope| -> Result<(), BackendError> {
        let lookup = || {
            start.wait();
            registry.get("fixture")
        };
        let left = scope.spawn(lookup);
        let right = scope.spawn(lookup);
        start.wait();
        let left = left.join().unwrap()?;
        let right = right.join().unwrap()?;
        assert!(Arc::ptr_eq(&left, &right));
        assert!(Arc::ptr_eq(&left, &registry.get("fixture")?));
        Ok(())
    })
}

#[test]
fn controller_lookup_preserves_named_and_bound_python_backend_identity()
-> Result<(), Box<dyn std::error::Error>> {
    let mut source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/bound_backend.json"
    ))?;
    let given = FixtureBackend("unit-test-1");
    let system = QuantumSystem::from_dict_with_backends(&source, &[&given])?;
    let registry = BackendRegistry::default();
    registry.register("fixture", || Ok(FixtureBackend("unit-test-2")))?;
    assert!(matches!(
        registry.of(&system, 0),
        Err(BackendError::Incompatible(_))
    ));
    registry.register("fixture", || Ok(FixtureBackend("unit-test-1")))?;
    let found = registry.of(&system, 0)?.unwrap();
    assert!(Arc::ptr_eq(&found, &registry.get("fixture")?));

    source["format"] = "cudaq-pulse.system/1".into();
    source.as_object_mut().unwrap().remove("calibrations");
    source["control_system"]["controllers"][0]["backend"] = "fixture".into();
    let named = QuantumSystem::from_dict(&source)?;
    assert!(Arc::ptr_eq(&registry.of(&named, 0)?.unwrap(), &found));
    registry.unregister("fixture");
    assert!(matches!(
        registry.of(&named, 0),
        Err(BackendError::NotFound(_))
    ));

    source["control_system"]["controllers"][0]["backend"] = Value::Null;
    let plain = QuantumSystem::from_dict(&source)?;
    assert!(registry.of(&plain, 0)?.is_none());
    assert!(registry.of(&named, 1)?.is_none());
    Ok(())
}

#[test]
fn controller_reader_refuses_blank_backend_names() {
    let mut source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/bound_backend.json"
    ))
    .unwrap();
    source["format"] = "cudaq-pulse.system/1".into();
    source.as_object_mut().unwrap().remove("calibrations");
    for name in ["", "  ", "\t\n", "\u{2003}", "\x1c"] {
        source["control_system"]["controllers"][0]["backend"] = json!(name);
        let Err(error) = QuantumSystem::from_dict(&source) else {
            panic!("accepted blank backend name {name:?}");
        };
        let [problem] = error.problems() else {
            panic!("expected one backend-name problem, got {error}");
        };
        assert_eq!(problem.path, "control_system.controllers[0].backend");
        assert_eq!(problem.kind, ProblemKind::Invalid);
        assert_eq!(problem.value, Some(json!(name)));
        assert!(problem.message.starts_with(
            "Controller.backend names an installed backend, or is None for none, got "
        ));
    }
}
