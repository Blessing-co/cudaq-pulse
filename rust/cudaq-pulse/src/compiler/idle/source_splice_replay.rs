// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Module, ReadOptions, ScheduleOptions, module::SourceIdleDrive};

fn tile(qudit: i64, site: i64, marker: u32, cycles: i64) -> SourceIdleDrive<'static> {
    let bytes: &[u8] = match qudit {
        0 => include_bytes!("fixtures/source-tile-donor-q0.mlirbc"),
        1 => include_bytes!("fixtures/source-tile-donor-q1.mlirbc"),
        2 => include_bytes!("fixtures/source-tile-donor-q2.mlirbc"),
        _ => panic!("the reference system has three qudits"),
    };
    SourceIdleDrive {
        bytes,
        qudit,
        site,
        occurrence: 0,
        after: site >= 0,
        marker,
        wait_before: 0,
        wait_after: cycles - 40,
    }
}

fn assert_replay(policy: &str, authored: &[u8], reference: &[u8], drives: &[SourceIdleDrive<'_>]) {
    let read = |data| Module::read(data, &ReadOptions::default()).unwrap();
    let source = read(authored);
    let expected = read(reference);
    let schedule = ScheduleOptions {
        policy,
        max_drives: 4,
        max_readouts: 2,
        ..ScheduleOptions::default()
    };
    let original = source.site_tree().unwrap();
    let placed = source.splice_idle_drives(drives).unwrap();
    placed.schedule(&schedule).unwrap();
    expected.schedule(&schedule).unwrap();
    assert_eq!(placed.site_tree().unwrap(), expected.site_tree().unwrap());
    assert_eq!(source.site_tree().unwrap(), original);
}

#[test]
fn source_splicing_matches_forward_candidates_before_and_after_retry() {
    let authored = include_bytes!("fixtures/round-6000-asap-0.mlirbc");
    let all = [
        tile(0, 2, 0, 1_000),
        tile(0, -1, 1, 11_000),
        tile(2, 0, 2, 1_000),
        tile(2, -1, 3, 22_000),
    ];
    assert_replay(
        "asap",
        authored,
        include_bytes!("fixtures/round-6000-asap-1.mlirbc"),
        &all,
    );
    assert_replay(
        "rcp",
        authored,
        include_bytes!("fixtures/round-6000-rcp-1.mlirbc"),
        &all,
    );
    assert_replay(
        "rcp",
        authored,
        include_bytes!("fixtures/round-6000-rcp-6.mlirbc"),
        &[
            tile(0, 2, 0, 1_000),
            tile(0, -1, 1, 11_000),
            tile(2, -1, 2, 23_000),
        ],
    );
}

#[test]
fn source_splicing_matches_backward_candidates_before_and_after_retry() {
    let authored = include_bytes!("fixtures/sync-65537-alap-0.mlirbc");
    let all = [
        tile(0, 1, 0, 65_537_000),
        tile(1, -1, 1, 1_000),
        tile(2, -1, 2, 65_537_000),
    ];
    assert_replay(
        "alap",
        authored,
        include_bytes!("fixtures/sync-65537-alap-1.mlirbc"),
        &all,
    );
    assert_replay(
        "alap_rcp",
        authored,
        include_bytes!("fixtures/sync-65537-alap_rcp-1.mlirbc"),
        &all,
    );
    assert_replay(
        "alap_rcp",
        authored,
        include_bytes!("fixtures/sync-65537-alap_rcp-5.mlirbc"),
        &all[..2],
    );
}
