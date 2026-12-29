// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{
    BuildError, BuildResult, Duration, KernelBuilder, Line, LineKey, LineKind, LineState,
    MAX_CYCLES, Qudit, Tone, ToneOrigin, ToneState, Waveform, float_bits, word,
};
use crate::{Error, packed_schema as packed};

type Sites = BTreeMap<i64, i64>;
type Outcomes = BTreeMap<i64, bool>;
const MAX_MOTION_PATHS: usize = 64;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct MotionPath {
    sites: Sites,
    outcomes: Outcomes,
}

#[derive(Clone, Debug, Default)]
pub(super) struct MotionSnapshot {
    paths: Option<Arc<Vec<MotionPath>>>,
    unknown: bool,
}

#[derive(Debug, Default)]
pub(super) struct MotionState {
    pub(super) current: MotionSnapshot,
    pub(super) recorded: usize,
    pub(super) checked: usize,
}

impl MotionSnapshot {
    pub(super) fn in_arm(&self, condition: i64, taken: bool) -> Self {
        let mut snapshot = self.clone();
        if let Some(paths) = &self.paths
            && paths
                .iter()
                .any(|path| path.outcomes.get(&condition) == Some(&!taken))
        {
            snapshot.paths = Some(Arc::new(
                paths
                    .iter()
                    .filter(|path| path.outcomes.get(&condition) != Some(&!taken))
                    .cloned()
                    .collect(),
            ));
        }
        snapshot
    }

    pub(super) fn after_branch(
        yes: Self,
        no: Self,
        condition: i64,
        initial_sites: &Sites,
    ) -> BuildResult<Self> {
        let unknown = yes.unknown || no.unknown;
        let paths = [(yes, true), (no, false)]
            .into_iter()
            .flat_map(|(arm, taken)| {
                let mut paths = arm.paths.map_or_else(
                    || {
                        vec![MotionPath {
                            sites: initial_sites.clone(),
                            outcomes: BTreeMap::new(),
                        }]
                    },
                    Arc::unwrap_or_clone,
                );
                for path in &mut paths {
                    path.outcomes.insert(condition, taken);
                }
                paths
            });
        Ok(Self {
            paths: Some(Arc::new(merge_paths(paths)?)),
            unknown,
        })
    }

    pub(super) fn keep_outcomes(&mut self, keep: impl Fn(i64) -> bool) -> BuildResult<()> {
        if let Some(paths) = self.paths.take() {
            let mut paths = Arc::unwrap_or_clone(paths);
            for path in &mut paths {
                path.outcomes.retain(|&id, _| keep(id));
            }
            self.paths = Some(Arc::new(merge_paths(paths)?));
        }
        Ok(())
    }

    pub(super) fn still_starts_at(&self, start: &Self, initial_sites: &Sites) -> bool {
        if self.unknown {
            return false;
        }
        match (&self.paths, &start.paths) {
            (Some(end), Some(start)) => end == start,
            (Some(end), None) => {
                end.len() == 1 && end[0].sites == *initial_sites && end[0].outcomes.is_empty()
            }
            (None, _) => true,
        }
    }

    pub(super) fn mark_unknown(&mut self) {
        self.unknown = true;
    }
}

fn merge_paths(paths: impl IntoIterator<Item = MotionPath>) -> BuildResult<Vec<MotionPath>> {
    let mut groups = BTreeMap::<Sites, BTreeSet<Outcomes>>::new();
    for MotionPath { sites, outcomes } in paths {
        groups.entry(sites).or_default().insert(outcomes);
    }
    let mut merged = Vec::new();
    for (sites, mut group) in groups {
        while let Some((left, right, shared)) =
            group.iter().enumerate().find_map(|(index, left)| {
                group.iter().skip(index + 1).find_map(|right| {
                    merge_outcomes(left, right).map(|shared| (left.clone(), right.clone(), shared))
                })
            })
        {
            group.remove(&left);
            group.remove(&right);
            group.insert(shared);
        }
        merged.extend(group.into_iter().map(|outcomes| MotionPath {
            sites: sites.clone(),
            outcomes,
        }));
    }
    if merged.len() > MAX_MOTION_PATHS {
        return Err(BuildError::LimitExceeded(
            "measured branches leave movable qudits on more than 64 paths",
        ));
    }
    Ok(merged)
}

fn merge_outcomes(left: &Outcomes, right: &Outcomes) -> Option<Outcomes> {
    if left.iter().all(|(id, value)| right.get(id) == Some(value)) {
        return Some(left.clone());
    }
    if right.iter().all(|(id, value)| left.get(id) == Some(value)) {
        return Some(right.clone());
    }
    if left.len() != right.len() {
        return None;
    }
    let mut differences = left
        .iter()
        .filter(|(id, value)| right.get(id) != Some(value));
    let (&id, &value) = differences.next()?;
    if right.get(&id) != Some(&!value) || differences.next().is_some() {
        return None;
    }
    let mut shared = left.clone();
    shared.remove(&id);
    Some(shared)
}

/// Recorded control line for driving a carrier interaction.
#[derive(Debug)]
pub struct CouplingLine {
    pub(super) key: LineKey,
    carriers: Vec<i64>,
}

/// Recorded control line for moving a carrier between sites.
#[derive(Debug)]
pub struct MoveLine(pub(super) LineKey);

/// Placement already resolved in program-clock cycles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CouplingPlacement {
    /// Index of the controller driving the line, when explicitly assigned.
    pub controller: Option<i64>,
    /// Line delay expressed in program clock cycles.
    pub delay_cycles: i64,
    /// Line scheduling grid in program cycles. Zero leaves the grid unspecified.
    pub grid_cycles: u64,
}

/// A coupling tone and its signed phase multipliers in coupling order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingPump {
    /// Resolved pump carrier frequency in hertz.
    pub frequency_hz: f64,
    /// Physical carrier IDs and signed phase multipliers in coupling order.
    pub followers: [(i64, i64); 2],
}

/// A carrier's motion between sites. An unresolved source is `None`.
#[derive(Clone, Copy, Debug)]
pub struct SiteMove {
    /// Carrier to move.
    pub qudit: Qudit,
    /// Source site, when specified.
    pub source: Option<i64>,
    /// Destination site.
    pub destination: i64,
}

impl<'a> From<&'a mut CouplingLine> for Line<'a> {
    fn from(line: &'a mut CouplingLine) -> Self {
        Self::Coupling(line)
    }
}

impl<'a> From<&'a mut MoveLine> for Line<'a> {
    fn from(line: &'a mut MoveLine) -> Self {
        Self::Move(line)
    }
}

impl KernelBuilder<'_> {
    /// Acquire the single broadcast drive line declared for these physical carriers.
    /// The compiler drives all the members through one shared carrier and tone.
    #[track_caller]
    pub fn broadcast_drive_line(&mut self, qudits: &[Qudit]) -> BuildResult<super::DriveLine> {
        if qudits.len() < 2 {
            return Err(BuildError::InvalidInput(
                "a broadcast drive line requires at least two physical carriers",
            ));
        }
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
        }
        let mut qudits = qudits.to_vec();
        qudits.sort_unstable_by_key(|qudit| qudit.index);
        let members: Vec<_> = qudits.iter().map(|qudit| qudit.index).collect();
        if members[0] < 0 || members.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(BuildError::InvalidInput(
                "a broadcast drive line requires distinct physical carriers",
            ));
        }
        let (placement, frequency_hz) = self
            .target
            .and_then(|target| target.broadcast_drive_line(&members))
            .ok_or(BuildError::InvalidInput(
                "the target does not publish one broadcast drive line for these carriers",
            ))?;
        self.record_broadcast_drive_line(members, placement, frequency_hz)
    }

    /// Acquire the complete broadcast drive line by its configured name.
    #[track_caller]
    pub fn broadcast_drive_line_named(&mut self, name: &str) -> BuildResult<super::DriveLine> {
        let (members, placement, frequency_hz) = self
            .target
            .and_then(|target| target.named_broadcast_drive_line(name))
            .ok_or(BuildError::InvalidInput(
                "the target does not publish this named broadcast drive line",
            ))?;
        self.record_broadcast_drive_line(members, placement, frequency_hz)
    }

    #[track_caller]
    pub(super) fn record_broadcast_drive_line(
        &mut self,
        members: Vec<i64>,
        placement: crate::target::LineSpecification,
        frequency_hz: f64,
    ) -> BuildResult<super::DriveLine> {
        let first = self.qudit(members[0])?;
        let (key, tone) = self.allocate_line(&first, crate::LineRole::Drive, Some(placement))?;
        self.broadcast_drive_lines
            .insert((members, placement.number), frequency_hz);
        Ok(super::DriveLine(key, tone))
    }

    /// Acquire the coupling line for these carriers at its default placement.
    #[track_caller]
    pub fn coupling_line(&mut self, qudits: &[Qudit]) -> BuildResult<CouplingLine> {
        self.coupling_line_with_placement(qudits, CouplingPlacement::default())
    }

    /// Acquire a coupling line for these qudits using resolved placement.
    /// An existing line must have the same placement.
    #[track_caller]
    pub fn coupling_line_with_placement(
        &mut self,
        qudits: &[Qudit],
        placement: CouplingPlacement,
    ) -> BuildResult<CouplingLine> {
        if qudits.is_empty() {
            return Err(BuildError::InvalidInput(
                "a coupling line needs at least one qudit",
            ));
        }
        if placement
            .controller
            .is_some_and(|controller| controller < 0)
        {
            return Err(BuildError::InvalidInput(
                "a controller index cannot be negative",
            ));
        }
        let mut carriers = Vec::with_capacity(qudits.len());
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
            carriers.push(qudit.index);
        }
        carriers.sort_unstable();
        if carriers.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(BuildError::InvalidInput(
                "a coupling line needs distinct qudits",
            ));
        }
        let kind = LineKind::Coupling(placement, qudits.len());
        if let Some(index) = self.coupling_lines.get(&carriers).and_then(|lines| {
            lines
                .iter()
                .rev()
                .copied()
                .find(|index| self.scopes.contains(&self.lines[*index].scope))
        }) {
            if self.lines[index].kind != kind {
                return Err(BuildError::InvalidInput(
                    "a coupling line already has a different placement",
                ));
            }
            return Ok(CouplingLine {
                key: LineKey {
                    owner: self.owner,
                    index,
                },
                carriers,
            });
        }
        let mut payload = vec![word(qudits.len())?, 0];
        payload.extend_from_slice(&carriers);
        if placement.controller.is_some()
            || placement.delay_cycles != 0
            || placement.grid_cycles != 0
        {
            payload.extend([placement.controller.unwrap_or(-1), placement.delay_cycles]);
        }
        if placement.grid_cycles != 0 {
            payload
                .push(i64::try_from(placement.grid_cycles).map_err(|_| BuildError::ValueOverflow)?);
        }
        if payload.len() >= packed::EXTENDED_PAYLOAD {
            return Err(BuildError::LimitExceeded(
                "coupling line exceeds the carrier limit",
            ));
        }
        let id = self.reserve(qudits.len())?;
        payload[1] = id;
        self.op(packed::write_alloc_coupling, &payload, 0)?;
        let key = self.hold_timed_line(id, kind);
        self.coupling_lines
            .entry(carriers.clone())
            .or_default()
            .push(key.index);
        self.update_cycle_limit();
        Ok(CouplingLine { key, carriers })
    }

    /// Resolve and allocate the line's own tone from the target operator.
    #[track_caller]
    pub fn inferred_coupling_tone(&mut self, line: &CouplingLine) -> BuildResult<Tone> {
        let state = self.line_state(line.key)?;
        if let Some(index) = state
            .tone
            .filter(|index| self.scopes.contains(&self.tones[*index].scope))
        {
            return Ok(Tone {
                owner: self.owner,
                index,
            });
        }
        let &[a, b] = line.carriers.as_slice() else {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs a line of two qudits",
            ));
        };
        if a < 0 || b < 0 {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs two static qudits on its line",
            ));
        }
        let target = self.target.ok_or(BuildError::InvalidInput(
            "a coupling tone needs its compile target",
        ))?;
        self.coupling_tone(line, target.coupling_pump([a, b])?)
    }

    /// Allocate the line's own tone from an explicit frequency and followers.
    #[track_caller]
    pub fn coupling_tone(&mut self, line: &CouplingLine, pump: CouplingPump) -> BuildResult<Tone> {
        let state = self.line_state(line.key)?;
        let [(a, sa), (b, sb)] = pump.followers;
        if line.carriers.as_slice() != [a.min(b), a.max(b)] || a == b || a.min(b) < 0 {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs two static qudits on its line",
            ));
        }
        if pump.frequency_hz <= 0.0 {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs a positive frequency",
            ));
        }
        let frequency = float_bits(pump.frequency_hz)?;
        if let Some(index) = state
            .tone
            .filter(|index| self.scopes.contains(&self.tones[*index].scope))
        {
            if !matches!(self.tones[index].origin, ToneOrigin::Coupling(current) if current == pump)
            {
                return Err(BuildError::InvalidInput(
                    "a coupling tone already has a different pump",
                ));
            }
            return Ok(Tone {
                owner: self.owner,
                index,
            });
        }
        let id = self.reserve(1)?;
        self.op(
            packed::write_coupling_tone,
            &[id, frequency, 0, a, sa, b, sb],
            0,
        )?;
        let index = self.tones.len();
        self.tones.push(ToneState {
            id,
            scope: self.scope(),
            origin: ToneOrigin::Coupling(pump),
        });
        self.lines[line.key.index].tone = Some(index);
        Ok(Tone {
            owner: self.owner,
            index,
        })
    }

    /// Drive a coupling line at baseband with a real waveform.
    #[track_caller]
    pub fn drive_coupling(
        &mut self,
        line: &mut CouplingLine,
        waveform: Waveform,
    ) -> BuildResult<()> {
        let source = self.line_state(line.key)?.id;
        let wave = self.value_id(waveform.value)?;
        self.reject_area_on_non_drive(wave)?;
        if waveform.has_imaginary {
            return Err(BuildError::InvalidWaveform(
                "a baseband coupling drive needs a real waveform",
            ));
        }
        let result = self.reserve(1)?;
        self.op(
            packed::write_drive_coupling,
            &[
                source,
                wave,
                result,
                packed::UNSCHEDULED,
                packed::UNSCHEDULED,
            ],
            0,
        )?;
        self.set_line_id(line.key.index, result);
        Ok(())
    }

    /// Drive a coupling line with its allocated pump tone and waveform.
    #[track_caller]
    pub fn drive_coupling_with_tone(
        &mut self,
        line: &mut CouplingLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<()> {
        let state = self.line_state(line.key)?;
        let wave = self.value_id(waveform.value)?;
        self.reject_area_on_non_drive(wave)?;
        let tone_id = self.tone_id(tone)?;
        if state.tone != Some(tone.index) {
            return Err(BuildError::InvalidInput(
                "a coupling drive needs the line's own tone",
            ));
        }
        let result = self.reserve(2)?;
        self.op(
            packed::write_drive_coupling_toned,
            &[
                state.id,
                wave,
                tone_id,
                result,
                result + 1,
                packed::UNSCHEDULED,
                packed::UNSCHEDULED,
            ],
            0,
        )?;
        self.set_line_and_tone_ids(line.key.index, tone.index, result);
        Ok(())
    }

    /// Fetch a move line by its resolved control-system index.
    #[track_caller]
    pub fn move_line(&mut self, index: i64) -> BuildResult<MoveLine> {
        self.ready()?;
        if index < 0 {
            return Err(BuildError::InvalidInput(
                "a move line index cannot be negative",
            ));
        }
        let kind = LineKind::Move(index);
        if let Some(key) = self
            .lines
            .iter()
            .position(|line| line.kind == kind && self.scopes.contains(&line.scope))
        {
            return Ok(MoveLine(LineKey {
                owner: self.owner,
                index: key,
            }));
        }
        let id = self.reserve(1)?;
        self.op(packed::write_alloc_move, &[index, id], 0)?;
        Ok(MoveLine(self.hold_timed_line(id, kind)))
    }

    /// Fetch the named move line, or the target's only move line.
    #[track_caller]
    pub fn get_move_line(&mut self, name: Option<&str>) -> BuildResult<MoveLine> {
        let index = self
            .target
            .ok_or(BuildError::InvalidInput(
                "a named move line requires a target",
            ))?
            .resolve_move_line(name)
            .map_err(BuildError::InvalidInput)?;
        self.move_line(index)
    }

    /// Carry each qudit to the site in the same position of `destinations`.
    ///
    /// An omitted duration uses the greatest of the shortest durations the
    /// target's rule allows on each measured path. Counted rounds with checked
    /// moves must restore their starting sites and have no runtime exit.
    #[track_caller]
    pub fn move_to(
        &mut self,
        line: &mut MoveLine,
        qudits: &[Qudit],
        destinations: &[i64],
        duration: Option<Duration>,
    ) -> BuildResult<()> {
        let LineKind::Move(index) = self.line_state(line.0)?.kind else {
            unreachable!("a move line has a move channel");
        };
        if self.motion.current.unknown {
            return Err(BuildError::InvalidInput(
                "automatic moves require sites known after preceding loops",
            ));
        }
        if qudits.is_empty() || qudits.len() != destinations.len() {
            return Err(BuildError::InvalidInput(
                "a move needs one destination per qudit",
            ));
        }
        let motion = self
            .target
            .and_then(|target| target.motion.as_deref())
            .ok_or(BuildError::InvalidInput(
                "a move needs starting sites and a target motion rule",
            ))?;
        let mut moving = BTreeMap::new();
        let mut occupied = BTreeSet::new();
        for (&qudit, &destination) in qudits.iter().zip(destinations) {
            self.check_scope(qudit.owner, qudit.scope)?;
            if !usize::try_from(destination).is_ok_and(|site| site < motion.site_count()) {
                return Err(BuildError::InvalidInput(
                    "a move destination is absent from the target",
                ));
            }
            if moving.insert(qudit.index, destination).is_some() || !occupied.insert(destination) {
                return Err(BuildError::InvalidInput(
                    "a move needs distinct qudits and destinations",
                ));
            }
        }
        let sites: BTreeSet<_> = self.motion.current.paths.as_deref().map_or_else(
            || [&motion.initial_sites].into_iter().collect(),
            |paths| paths.iter().map(|path| &path.sites).collect(),
        );
        let mut paths = sites.into_iter();
        let first = paths
            .next()
            .ok_or(BuildError::InvalidInput("a move requires a reachable path"))?;
        let mut moves = qudits
            .iter()
            .zip(destinations)
            .map(|(&qudit, &destination)| {
                let source = first
                    .get(&qudit.index)
                    .copied()
                    .ok_or(BuildError::InvalidInput(
                        "a moved qudit must be static and have a known starting site",
                    ))?;
                Ok(SiteMove {
                    qudit,
                    source: Some(source),
                    destination,
                })
            })
            .collect::<BuildResult<Vec<_>>>()?;
        let mut required = 0.0_f64;
        for sites in std::iter::once(first).chain(paths) {
            if sites
                .iter()
                .any(|(qudit, site)| occupied.contains(site) && !moving.contains_key(qudit))
            {
                return Err(BuildError::InvalidInput(
                    "a move destination is occupied by a stationary qudit",
                ));
            }
            let duration =
                motion
                    .shortest_ns(index, sites, &moving)
                    .ok_or(BuildError::InvalidInput(
                        "the selected move line has no registered timing rule",
                    ))??;
            if !duration.is_finite() || duration < 0.0 {
                return Err(BuildError::InvalidInput(
                    "a move timing rule must return a finite nonnegative duration",
                ));
            }
            required = required.max(duration);
            for movement in &mut moves {
                if sites.get(&movement.qudit.index).copied() != movement.source {
                    movement.source = None;
                }
            }
        }
        let requested = match duration {
            Some(Duration::Cycles(cycles)) if (1..=MAX_CYCLES).contains(&cycles) => {
                Some((cycles as f64 / self.clock_ghz, Some(cycles)))
            }
            Some(Duration::Time(time)) => {
                let ns = time.as_nanoseconds();
                let cycles = ns * self.clock_ghz;
                if cycles < 0.0 || (cycles - cycles.round()).abs() > 1e-6 * cycles.abs().max(1.0) {
                    return Err(BuildError::InvalidInput(
                        "an explicit move duration must be a whole number of cycles",
                    ));
                }
                Some((ns, None))
            }
            Some(_) => {
                return Err(BuildError::InvalidInput(
                    "an explicit move duration must be known and positive in program cycles",
                ));
            }
            None => None,
        };
        if let Some((ns, _)) = requested
            && ns + 1e-9 < required
        {
            return Err(Error::ControllerLimit {
                violations: vec![format!(
                    "a move on line {index} lasts {ns} ns and needs at least {required} ns"
                )],
            }
            .into());
        }
        let cycles = match requested {
            Some((_, Some(cycles))) => cycles,
            _ => {
                let cycles = (requested.map_or(required, |(ns, _)| ns) * self.clock_ghz - 1e-9)
                    .ceil()
                    .max(1.0);
                if !cycles.is_finite() || cycles > MAX_CYCLES as f64 {
                    return Err(BuildError::InvalidInput(
                        "the move duration exceeds the cycle range",
                    ));
                }
                cycles as i64
            }
        };
        self.move_qudits(line, &moves, cycles)?;
        self.motion.checked += 1;
        Ok(())
    }

    /// Record a move with its source sites and duration already resolved.
    #[track_caller]
    pub fn move_qudits(
        &mut self,
        line: &mut MoveLine,
        moves: &[SiteMove],
        duration: impl Into<Duration>,
    ) -> BuildResult<()> {
        let source = self.line_state(line.0)?.id;
        let duration = self.known_duration(duration.into(), 1)?;
        if moves.is_empty() {
            return Err(BuildError::InvalidInput("a move needs at least one qudit"));
        }
        let mut carriers = BTreeSet::new();
        let mut destinations = BTreeSet::new();
        for movement in moves {
            self.check_scope(movement.qudit.owner, movement.qudit.scope)?;
            if movement.qudit.index < 0
                || movement.source.is_some_and(|site| site < 0)
                || movement.destination < 0
            {
                return Err(BuildError::InvalidInput(
                    "a move needs a static qudit and valid sites",
                ));
            }
            if !carriers.insert(movement.qudit.index) || !destinations.insert(movement.destination)
            {
                return Err(BuildError::InvalidInput(
                    "a move needs distinct qudits and destinations",
                ));
            }
        }
        let motion_paths = self
            .target
            .and_then(|target| target.motion.as_deref())
            .map(|motion| {
                let mut paths = self
                    .motion
                    .current
                    .paths
                    .as_deref()
                    .cloned()
                    .unwrap_or_else(|| {
                        vec![MotionPath {
                            sites: motion.initial_sites.clone(),
                            outcomes: BTreeMap::new(),
                        }]
                    });
                for path in &mut paths {
                    path.sites.extend(
                        moves
                            .iter()
                            .map(|movement| (movement.qudit.index, movement.destination)),
                    );
                }
                merge_paths(paths).map(Arc::new)
            })
            .transpose()?;
        let result = self.reserve(1)?;
        let mut payload = vec![source, result, duration, word(moves.len())?];
        payload.extend(moves.iter().map(|movement| movement.qudit.index));
        payload.extend(moves.iter().map(|movement| movement.source.unwrap_or(-1)));
        payload.extend(moves.iter().map(|movement| movement.destination));
        self.op(packed::write_move, &payload, 0)?;
        self.set_line_id(line.0.index, result);
        if let Some(paths) = motion_paths {
            self.motion.recorded += 1;
            self.motion.current.paths = Some(paths);
        }
        Ok(())
    }

    #[track_caller]
    fn hold_timed_line(&mut self, id: i64, kind: LineKind) -> LineKey {
        let index = self.lines.len();
        self.lines.push(LineState {
            id,
            kind,
            tone: None,
            scope: self.scope(),
            custom_line: false,
        });
        LineKey {
            owner: self.owner,
            index,
        }
    }
}
