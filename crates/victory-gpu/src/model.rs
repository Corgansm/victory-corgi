//! The memory model (the plan "VIctory: the plan to a pixel-exact picture",
//! Part I): for each 64 KiB page of title memory the card has been shown,
//! which side holds the newest bytes.
//!
//! - Processor newer: title memory. The card's copy lacks the 4 KiB parts in
//!   `cpu`, which go up before the next list that reads or writes the page.
//! - In step: both hold the same bytes.
//! - Card newer: the card's copy. Flights that may write the page are in the
//!   air, or their results have landed and are not in title memory yet. Then
//!   the page is guarded: the title's first touch faults and the fault merges
//!   them in. A card-newer page may carry processor parts too: the title wrote
//!   other bytes of it while a flight was in the air (the two-writer case; the
//!   title's own rule keeps their bytes apart). Those go up byte by byte, so
//!   that what the card wrote and title memory lacks is not overwritten.
//!
//! The state is not stored but follows from what is (flights in the air,
//! results not merged, processor parts), so the table cannot contradict
//! itself; [`Table::moves`] counts the moves between states for the log.
//!
//! Step MM1: the layer reports its events and the table decides nothing.
//! [`Do`] says what the model would have the layer do. The Layer 1 test at
//! the end drives a simulated title and card with random events against one
//! shared memory, which is what the console has, and checks every byte the
//! title reads and every byte a list reads.
//!
//! Units: a page is 64 KiB (the console's page, and the directory's unit in
//! `memory.rs`); its parts are the 4 KiB pages the write watch reports.
//! Merges are byte-exact, as `safecopy::merge` is.

#![cfg_attr(not(test), allow(dead_code))]

use std::collections::HashMap;

/// Parts of a page (4 KiB each).
pub(crate) const PARTS: usize = 16;
/// A set of a page's parts, bit `n` for part `n`.
pub(crate) type Parts = u16;
/// All of a page's parts.
pub(crate) const ALL: Parts = Parts::MAX;

/// Where a page's newest bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum State {
    /// The card has never been shown the page: plain title memory.
    NotShared,
    CpuNewer,
    InStep,
    CardNewer,
}

impl State {
    pub(crate) const ALL: [State; 4] = [State::NotShared, State::CpuNewer, State::InStep, State::CardNewer];

    fn index(self) -> usize {
        self as usize
    }
}

/// What the layer saw happen to a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// A list that reads the page, or (`writes`) may write it, is about to
    /// be sent. The write watch has been asked first ([`Event::Written`]).
    Sending { writes: bool },
    /// The write watch, or a write fault on a view, says the title wrote
    /// these parts. It may say so late: a write made before a guard.
    Written(Parts),
    /// A flight that may have written the page has landed: what the card
    /// wrote in it has been read back.
    Landed,
    /// The title touched the page while it was guarded.
    Touched { write: bool },
    /// The title freed or unmapped the page.
    Forgotten,
}

/// What the model would have the layer do, in this order: make the copies,
/// merge, copy up, guard or open, drop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Do {
    /// Make the page's copies (the card's, and what it last held of title
    /// memory). `up` fills them.
    pub(crate) make: bool,
    /// Merge into title memory, byte-exact, what the card wrote in the
    /// flights that have landed and are not merged yet.
    pub(crate) merge: bool,
    /// Parts to copy up to the card's copy before the list is sent.
    pub(crate) up: Parts,
    /// Copy up only the bytes the title changed since the copy last held
    /// them: the card's copy holds bytes title memory lacks (a flight in the
    /// air, or landed results not merged), which a whole part would overwrite.
    pub(crate) exact: bool,
    /// Make the page inaccessible to the title (every view of it).
    pub(crate) guard: bool,
    /// Give the title access to the page again.
    pub(crate) open: bool,
    /// Drop the page's copies and results.
    pub(crate) drop: bool,
}

/// A page the card has been shown.
#[derive(Clone, Copy, Debug, Default)]
struct Page {
    /// Parts the title wrote that the card's copy has not taken.
    cpu: Parts,
    /// Flights sent that may write the page and have not landed.
    in_air: u32,
    /// Results landed and not merged into title memory (the page is guarded).
    unmerged: bool,
    /// Merge on the title's touch, not at landing.
    lazy: bool,
    /// The last events and the state each left, oldest first from `next`.
    seen: [Option<(Event, State)>; 8],
    next: u8,
}

impl Page {
    fn state(&self) -> State {
        if self.in_air > 0 || self.unmerged {
            State::CardNewer
        } else if self.cpu != 0 {
            State::CpuNewer
        } else {
            State::InStep
        }
    }

    fn note(&mut self, e: Event, s: State) {
        self.seen[usize::from(self.next)] = Some((e, s));
        self.next = (self.next + 1) % self.seen.len() as u8;
    }
}

/// The pages the card has been shown, by number (address / 64 KiB).
#[derive(Default)]
pub(crate) struct Table {
    pages: HashMap<u64, Page>,
    /// Moves between states, by from and to ([`State`]'s order).
    moves: [[u64; 4]; 4],
    /// Faults served: touches of guarded pages.
    faults: u64,
    /// Events that should not come in the state they came in (a landing
    /// with nothing in the air, a touch of an open page, a page freed while
    /// a flight may write it): a missed event of ours or the title's mistake.
    /// The answer to each is defined and safe; they are counted.
    missed: u64,
}

impl Table {
    pub(crate) fn state(&self, page: u64) -> State {
        self.pages.get(&page).map_or(State::NotShared, Page::state)
    }

    /// Whether the title's touch of the page faults.
    pub(crate) fn guarded(&self, page: u64) -> bool {
        self.pages.get(&page).is_some_and(|p| p.unmerged)
    }

    /// Parts the title wrote that the card's copy has not taken (as far as
    /// the table has been told).
    pub(crate) fn cpu_parts(&self, page: u64) -> Parts {
        self.pages.get(&page).map_or(0, |p| p.cpu)
    }

    /// Flights that may write the page and have not landed.
    pub(crate) fn in_air(&self, page: u64) -> u32 {
        self.pages.get(&page).map_or(0, |p| p.in_air)
    }

    /// Merge the page's results on the title's touch (`true`) or at landing.
    /// A page starts at landing, as the layer does today. Takes effect at the
    /// next landing; results landed already wait for the touch either way.
    pub(crate) fn set_lazy(&mut self, page: u64, lazy: bool) {
        if let Some(p) = self.pages.get_mut(&page) {
            p.lazy = lazy;
        }
    }

    pub(crate) fn moves(&self) -> [[u64; 4]; 4] {
        self.moves
    }

    pub(crate) fn faults(&self) -> u64 {
        self.faults
    }

    pub(crate) fn missed(&self) -> u64 {
        self.missed
    }

    /// The page's last events, oldest first, for a report of a failed check.
    pub(crate) fn seen(&self, page: u64) -> Vec<(Event, State)> {
        let Some(p) = self.pages.get(&page) else {
            return Vec::new();
        };
        let n = p.seen.len();
        (0..n).filter_map(|i| p.seen[(usize::from(p.next) + i) % n]).collect()
    }

    /// The page saw `e`: what the layer is to do.
    pub(crate) fn on(&mut self, page: u64, e: Event) -> Do {
        let from = self.state(page);
        let did = match self.pages.get_mut(&page) {
            None => self.unknown(page, e),
            Some(p) => {
                let (did, gone) = known(p, e, &mut self.faults, &mut self.missed);
                if gone {
                    self.pages.remove(&page);
                }
                did
            }
        };
        let to = self.state(page);
        self.moves[from.index()][to.index()] += 1;
        if let Some(p) = self.pages.get_mut(&page) {
            p.note(e, to);
        }
        did
    }

    /// `e` on a page the card has not been shown.
    fn unknown(&mut self, page: u64, e: Event) -> Do {
        match e {
            Event::Sending { writes } => {
                self.pages.insert(page, Page { in_air: u32::from(writes), ..Page::default() });
                Do { make: true, up: ALL, ..Do::default() }
            }
            // Title memory alone: nothing to keep in step.
            Event::Written(_) | Event::Forgotten => Do::default(),
            Event::Landed | Event::Touched { .. } => {
                self.missed += 1;
                Do::default()
            }
        }
    }
}

/// `e` on a page the card has been shown: what to do, and whether the page
/// leaves the table.
fn known(p: &mut Page, e: Event, faults: &mut u64, missed: &mut u64) -> (Do, bool) {
    let mut d = Do::default();
    match e {
        Event::Sending { writes } => {
            if p.cpu != 0 {
                d.up = p.cpu;
                d.exact = p.in_air > 0 || p.unmerged;
                p.cpu = 0;
            }
            if writes {
                p.in_air += 1;
            }
        }
        Event::Written(parts) => p.cpu |= parts,
        Event::Landed => {
            if p.in_air == 0 {
                *missed += 1;
                return (d, false);
            }
            p.in_air -= 1;
            if p.lazy {
                d.guard = !p.unmerged;
                p.unmerged = true;
            } else {
                d.merge = true;
                d.open = p.unmerged;
                p.unmerged = false;
            }
        }
        Event::Touched { .. } => {
            if !p.unmerged {
                // Not guarded by us: someone else's fault.
                *missed += 1;
                return (d, false);
            }
            *faults += 1;
            d.merge = true;
            d.open = true;
            p.unmerged = false;
        }
        Event::Forgotten => {
            if p.in_air > 0 {
                *missed += 1;
            }
            d.drop = true;
            d.open = p.unmerged;
            return (d, true);
        }
    }
    (d, false)
}

/// The table beside the running layer (`VICTORY_MODEL_CHECK=1`, diagnostics
/// builds), deciding nothing (step MM1).
///
/// It follows every flight sent ahead: the pages its shaders may write (the
/// declared ranges and those of views they pick, as the landing takes them)
/// are card newer from the send until the flight lands. Every page a landing
/// then merges new bytes into must be card newer at that moment. One that is
/// not was written by the card where no flight in the air declared it may
/// write: a lazy merge (steps MM2 and MM3) would never guard it, and the
/// title would read old bytes there. That is a contradiction; the first
/// twenty are named with the page's last events.
///
/// Only the relay's landings, and the settles of sent-ahead flights, are
/// looked at: merges after a submission that was waited for at once (no
/// flight) are not, as the table was not told of those submissions.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use super::{Event, State, Table};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_MODEL_CHECK").is_some_and(|v| v == "1"))
    }

    #[derive(Default)]
    struct Live {
        table: Table,
        /// By submission number: the pages its shaders may write.
        flights: HashMap<u64, Vec<u64>>,
        landings: u64,
        /// Pages a landing merged new bytes into, looked at.
        checked: u64,
        contradictions: u64,
        told: u32,
    }

    static LIVE: Mutex<Option<Live>> = Mutex::new(None);
    /// Pages the landing under way merged new bytes into (any thread).
    static MERGED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    /// Whether a landing that the table follows is under way.
    static LANDING: AtomicBool = AtomicBool::new(false);

    fn page(at: usize) -> u64 {
        (at >> 16) as u64
    }

    /// Submission `number`, sent ahead, may write `ranges` (title address,
    /// end).
    pub(crate) fn sent(number: u64, ranges: impl Iterator<Item = (usize, usize)>) {
        let mut pages: Vec<u64> = ranges.filter(|r| r.0 < r.1).flat_map(|(a, b)| page(a)..=page(b - 1)).collect();
        pages.sort_unstable();
        pages.dedup();
        if pages.is_empty() {
            return;
        }
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let live = live.get_or_insert_with(Live::default);
        for &p in &pages {
            live.table.on(p, Event::Sending { writes: true });
        }
        live.flights.insert(number, pages);
    }

    /// A landing of flights the table was told of begins (`true`) or its
    /// merges are done.
    pub(crate) fn landing(on: bool) {
        LANDING.store(on, Ordering::Release);
    }

    /// New bytes went into title memory at `at` (a landing's merge).
    pub(crate) fn merged(at: usize) {
        if LANDING.load(Ordering::Acquire) {
            MERGED.lock().unwrap_or_else(|e| e.into_inner()).push(page(at));
        }
    }

    /// The flights `numbers` have landed and their merges are done.
    pub(crate) fn landed(numbers: &[u64]) {
        let mut merged = std::mem::take(&mut *MERGED.lock().unwrap_or_else(|e| e.into_inner()));
        merged.sort_unstable();
        merged.dedup();
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let live = live.get_or_insert_with(Live::default);
        for &p in &merged {
            live.checked += 1;
            let state = live.table.state(p);
            if state != State::CardNewer {
                live.contradictions += 1;
                if live.told < 20 {
                    live.told += 1;
                    tracing::warn!(
                        "memory model: the card wrote page {:#x} (title memory {:#x}) with no flight in the air that may write it; \
                         the table had it {state:?}; landing flights {numbers:?}; its last events {:?}",
                        p,
                        p << 16,
                        live.table.seen(p)
                    );
                }
            }
        }
        for n in numbers {
            if let Some(pages) = live.flights.remove(n) {
                for p in pages {
                    live.table.on(p, Event::Landed);
                }
            }
        }
        live.landings += 1;
    }

    /// For the 5-second lines.
    pub(crate) fn line() {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(live) = live.as_ref() else {
            return;
        };
        let held = live.table.pages.len();
        let card = live.table.pages.values().filter(|p| p.state() == State::CardNewer).count();
        let moves = live.table.moves();
        tracing::info!(
            "memory model (VICTORY_MODEL_CHECK=1), since the start: {} landings, {} pages with new bytes merged looked at, \
             {} contradictions; now {} flights in the air, {} pages held, {} card newer; moves to card newer {}, back to in step {}, \
             events that should not have come {}",
            live.landings,
            live.checked,
            live.contradictions,
            live.flights.len(),
            held,
            card,
            moves.iter().map(|row| row[State::CardNewer.index()]).sum::<u64>(),
            moves[State::CardNewer.index()][State::InStep.index()],
            live.table.missed()
        );
    }

    fn contradictions() -> u64 {
        LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |l| l.contradictions)
    }

    /// (The only test of the shared table: tests run side by side.)
    #[test]
    fn a_merge_where_no_flight_may_write_is_a_contradiction() {
        let base = 0x7_1234_0000usize;
        let before = contradictions();
        sent(901, [(base + 0x100, base + 0x200), (base + 0x1_fff0, base + 0x2_0010)].into_iter());
        landing(true);
        merged(base + 0x100);
        merged(base + 0x1_0000);
        merged(base + 0x2_0000);
        landing(false);
        landed(&[901]);
        assert_eq!(contradictions(), before, "pages the flight declared");
        // Landed: in step again. A merge there now was declared by nobody.
        landing(true);
        merged(base + 0x100);
        landing(false);
        landed(&[902]);
        assert_eq!(contradictions(), before + 1);
        // Merges outside a landing the table follows are not looked at.
        merged(base + 0x100);
        landed(&[]);
        assert_eq!(contradictions(), before + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    /// Bytes of a part and of a page in the simulation (small, so that the
    /// title and the card meet in the same parts often).
    const PART: usize = 8;
    const PAGE: usize = PARTS * PART;

    fn part_of(offset: usize) -> Parts {
        1 << (offset / PART)
    }

    /// xorshift64*.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn chance(&mut self, percent: usize) -> bool {
            self.below(100) < percent
        }
    }

    /// A list sent to the card: the byte ranges (address, length) it reads
    /// and may write, and once it ran what it wrote.
    struct Flight {
        id: u64,
        reads: Vec<(usize, usize)>,
        writes: Vec<(usize, usize)>,
        writing: Vec<u64>,
        ran: bool,
        wrote: Vec<(usize, u8)>,
    }

    /// The title, the card and the layer, beside one shared memory.
    struct Sim {
        rng: Rng,
        pages: usize,
        /// The console's one memory.
        reference: Vec<u8>,
        /// Title memory.
        title: Vec<u8>,
        /// Per page: the card's copy, and what it last held of title memory.
        card: Vec<Option<Vec<u8>>>,
        held: Vec<Option<Vec<u8>>>,
        /// Per page: what landed flights wrote, not merged into title memory.
        landed: Vec<Vec<Option<u8>>>,
        /// The kernel's write-watch bits, per page.
        watch: Vec<Parts>,
        /// Per byte: flights in the air that read it, that may write it.
        reading: Vec<u32>,
        writing: Vec<u32>,
        flights: VecDeque<Flight>,
        next_id: u64,
        table: Table,
        /// Pages that `Do` asked to guard and not to open yet (checked
        /// against the table's own answer).
        guards: Vec<bool>,
        ops: u64,
    }

    impl Sim {
        fn new(seed: u64, pages: usize) -> Sim {
            let mut rng = Rng(seed | 1);
            let title: Vec<u8> = (0..pages * PAGE).map(|_| rng.next() as u8).collect();
            Sim {
                rng,
                pages,
                reference: title.clone(),
                title,
                card: vec![None; pages],
                held: vec![None; pages],
                landed: vec![vec![None; PAGE]; pages],
                watch: vec![0; pages],
                reading: vec![0; pages * PAGE],
                writing: vec![0; pages * PAGE],
                flights: VecDeque::new(),
                next_id: 1,
                table: Table::default(),
                guards: vec![false; pages],
                ops: 0,
            }
        }

        fn fail(&self, page: usize, what: String) -> ! {
            panic!(
                "{what} (page {page}, state {:?}, after {} operations; its last events: {:?})",
                self.table.state(page as u64),
                self.ops,
                self.table.seen(page as u64)
            )
        }

        /// A range of up to `most` bytes inside one page.
        fn range(&mut self, most: usize) -> (usize, usize) {
            let page = self.rng.below(self.pages);
            let len = 1 + self.rng.below(most);
            let at = self.rng.below(PAGE - len + 1);
            (page * PAGE + at, len)
        }

        /// Does what the table said.
        fn apply(&mut self, page: usize, d: Do) {
            let base = page * PAGE;
            if d.make {
                self.card[page] = Some(vec![0; PAGE]);
                self.held[page] = Some(vec![0; PAGE]);
            }
            if d.merge {
                let held = self.held[page].as_mut().expect("merge without copies");
                for (i, v) in self.landed[page].iter_mut().enumerate() {
                    if let Some(v) = v.take() {
                        self.title[base + i] = v;
                        held[i] = v;
                    }
                }
            }
            if d.up != 0 {
                let (Some(card), Some(held)) = (self.card[page].as_mut(), self.held[page].as_mut()) else {
                    self.fail(page, "a copy up without copies".into())
                };
                for part in 0..PARTS {
                    if d.up & (1 << part) == 0 {
                        continue;
                    }
                    for i in part * PART..(part + 1) * PART {
                        let t = self.title[base + i];
                        if !d.exact || t != held[i] {
                            card[i] = t;
                            held[i] = t;
                        }
                    }
                }
            }
            if d.guard {
                if self.guards[page] {
                    self.fail(page, "guarded twice".into());
                }
                self.guards[page] = true;
            }
            if d.open {
                if !self.guards[page] {
                    self.fail(page, "opened, not guarded".into());
                }
                self.guards[page] = false;
            }
            if d.drop {
                self.card[page] = None;
                self.held[page] = None;
                self.landed[page].iter_mut().for_each(|v| *v = None);
                // What freed memory holds is the title's to fill again.
                self.reference[base..base + PAGE].copy_from_slice(&self.title[base..base + PAGE]);
            }
            if self.guards[page] != self.table.guarded(page as u64) {
                self.fail(page, format!("the guard is {} and the table says {}", self.guards[page], self.table.guarded(page as u64)));
            }
        }

        /// The title touches `[at, at + len)`: a fault first if guarded.
        fn touch(&mut self, at: usize, write: bool) {
            let page = at / PAGE;
            if self.table.guarded(page as u64) {
                let d = self.table.on(page as u64, Event::Touched { write });
                self.apply(page, d);
            }
        }

        fn title_writes(&mut self) {
            let (at, len) = self.range(6);
            if (at..at + len).any(|b| self.reading[b] > 0 || self.writing[b] > 0) {
                return; // the card's until a fence
            }
            self.touch(at, true);
            for b in at..at + len {
                let v = self.rng.next() as u8;
                self.title[b] = v;
                self.reference[b] = v;
                self.watch[b / PAGE] |= part_of(b % PAGE);
            }
        }

        fn title_reads(&mut self, at: usize, len: usize) {
            if (at..at + len).any(|b| self.writing[b] > 0) {
                return; // undefined until a fence
            }
            self.touch(at, false);
            for b in at..at + len {
                if self.title[b] != self.reference[b] {
                    self.fail(b / PAGE, format!("down: the title read {} at {b}, the console's memory holds {}", self.title[b], self.reference[b]));
                }
            }
        }

        /// The layer asks the write watch about `page`.
        fn ask(&mut self, page: usize) {
            let parts = std::mem::take(&mut self.watch[page]);
            if parts != 0 {
                let d = self.table.on(page as u64, Event::Written(parts));
                self.apply(page, d);
            }
        }

        fn send(&mut self) {
            if self.flights.len() >= 4 {
                return;
            }
            let reads: Vec<_> = (0..1 + self.rng.below(3)).map(|_| self.range(12)).collect();
            let writes: Vec<_> = (0..self.rng.below(3)).map(|_| self.range(12)).collect();
            let mut named: Vec<(usize, bool)> = Vec::new();
            for &(at, _) in &reads {
                if !named.iter().any(|n| n.0 == at / PAGE) {
                    named.push((at / PAGE, false));
                }
            }
            for &(at, _) in &writes {
                match named.iter_mut().find(|n| n.0 == at / PAGE) {
                    Some(n) => n.1 = true,
                    None => named.push((at / PAGE, true)),
                }
            }
            for &(page, writes) in &named {
                self.ask(page);
                let d = self.table.on(page as u64, Event::Sending { writes });
                self.apply(page, d);
            }
            for &(at, len) in &reads {
                (at..at + len).for_each(|b| self.reading[b] += 1);
            }
            for &(at, len) in &writes {
                (at..at + len).for_each(|b| self.writing[b] += 1);
            }
            let writing = named.iter().filter(|n| n.1).map(|n| n.0 as u64).collect();
            self.flights.push_back(Flight { id: self.next_id, reads, writes, writing, ran: false, wrote: Vec::new() });
            self.next_id += 1;
        }

        /// The card runs the oldest list it has not run. What it writes
        /// depends on what it read, so a stale read shows up later too.
        fn run(&mut self) {
            let Some(i) = self.flights.iter().position(|f| !f.ran) else {
                return;
            };
            let mut seed = self.flights[i].id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for &(at, len) in &self.flights[i].reads {
                let page = at / PAGE;
                let card = self.card[page].as_ref().expect("a list read a page with no copy");
                for b in at..at + len {
                    let c = card[b % PAGE];
                    if c != self.reference[b] {
                        self.fail(page, format!("up: the card read {c} at {b}, the console's memory holds {}", self.reference[b]));
                    }
                    seed = (seed ^ u64::from(c)).wrapping_mul(0x100_0000_01b3);
                }
            }
            let mut wrote = Vec::new();
            for &(at, len) in &self.flights[i].writes.clone() {
                for b in at..at + len {
                    seed = (seed ^ b as u64).wrapping_mul(0x100_0000_01b3);
                    let v = (seed >> 24) as u8;
                    self.card[b / PAGE].as_mut().expect("a list wrote a page with no copy")[b % PAGE] = v;
                    self.reference[b] = v;
                    wrote.push((b, v));
                }
            }
            self.flights[i].ran = true;
            self.flights[i].wrote = wrote;
        }

        /// The oldest flight's fence: run if it has not, its results read
        /// back, the table told, the bytes it held given back to the title.
        fn land(&mut self) {
            if self.flights.front().is_some_and(|f| !f.ran) {
                self.run();
            }
            let Some(f) = self.flights.pop_front() else {
                return;
            };
            for &(b, v) in &f.wrote {
                self.landed[b / PAGE][b % PAGE] = Some(v);
            }
            for &page in &f.writing {
                let d = self.table.on(page, Event::Landed);
                self.apply(page as usize, d);
            }
            for &(at, len) in &f.reads {
                (at..at + len).for_each(|b| self.reading[b] -= 1);
            }
            for &(at, len) in &f.writes {
                (at..at + len).for_each(|b| self.writing[b] -= 1);
            }
        }

        fn forget(&mut self) {
            let page = self.rng.below(self.pages);
            let base = page * PAGE;
            if self.table.in_air(page as u64) > 0 || (base..base + PAGE).any(|b| self.reading[b] > 0 || self.writing[b] > 0) {
                return;
            }
            let d = self.table.on(page as u64, Event::Forgotten);
            self.apply(page, d);
        }

        /// What the table says against the copies: a page in step holds the
        /// same bytes on both sides, but for parts the write watch has not
        /// been asked about; a processor-newer one differs only in its parts
        /// and those; results not merged are guarded.
        fn check(&self) {
            for page in 0..self.pages {
                let base = page * PAGE;
                let state = self.table.state(page as u64);
                if self.landed[page].iter().any(Option::is_some) && !self.table.guarded(page as u64) {
                    self.fail(page, "results not merged and the page open".into());
                }
                if !matches!(state, State::CpuNewer | State::InStep) {
                    continue;
                }
                let card = self.card[page].as_ref().expect("a shared page has a copy");
                let free = self.table.cpu_parts(page as u64) | self.watch[page];
                for i in 0..PAGE {
                    if card[i] != self.title[base + i] && free & part_of(i) == 0 {
                        self.fail(page, format!("{state:?} and the copies differ at {} in a part nobody wrote", base + i));
                    }
                }
            }
        }

        fn step(&mut self) {
            self.ops += 1;
            match self.rng.below(100) {
                0..30 => self.title_writes(),
                30..55 => {
                    let (at, len) = self.range(10);
                    self.title_reads(at, len);
                }
                55..70 => self.send(),
                70..80 => self.run(),
                80..91 => self.land(),
                91..95 => {
                    let page = self.rng.below(self.pages) as u64;
                    let lazy = self.rng.chance(60);
                    self.table.set_lazy(page, lazy);
                }
                // The layer asks the write watch at other times than sending
                // too (`VICTORY_ASK_EARLY`, the frame's sweep).
                95..99 => {
                    let page = self.rng.below(self.pages);
                    self.ask(page);
                }
                _ => self.forget(),
            }
            self.check();
        }

        /// Every flight landed, then the title reads all of its memory.
        fn finish(&mut self) {
            while !self.flights.is_empty() {
                self.land();
            }
            for page in 0..self.pages {
                self.title_reads(page * PAGE, PAGE);
            }
            self.check();
        }
    }

    /// Layer 1 (plan I.5): random sequences of title writes and reads,
    /// lists that read and write, the card running them in order, fences.
    /// Every byte the title reads, and every byte a list reads, equals the
    /// console's one memory.
    #[test]
    fn every_read_sees_the_consoles_memory() {
        let runs = std::env::var("VICTORY_MODEL_RUNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 3_000 } else { 50_000 });
        let mut totals = [0u64; 3];
        for seed in 0..runs {
            let mut sim = Sim::new(0x5eed_0000 + seed, 2 + (seed % 5) as usize);
            for _ in 0..400 {
                sim.step();
            }
            sim.finish();
            totals[0] += sim.ops;
            totals[1] += sim.table.faults();
            totals[2] += sim.table.moves().iter().flatten().sum::<u64>();
            // A right sequence of events has none the table calls missed.
            assert_eq!(sim.table.missed(), 0, "seed {seed}");
        }
        // The sequences reach the states and the faults, not only the start.
        assert!(totals[1] > runs, "too few faults served: {totals:?}");
        eprintln!("{runs} sequences, {} operations, {} faults served, {} events", totals[0], totals[1], totals[2]);
    }

    /// Every move between states a run makes is reached: the sequences are
    /// not stuck in a corner of the table.
    #[test]
    fn the_sequences_reach_every_state() {
        let mut moves = [[0u64; 4]; 4];
        for seed in 0..300 {
            let mut sim = Sim::new(0xfeed_0000 + seed, 3);
            for _ in 0..400 {
                sim.step();
            }
            sim.finish();
            for (row, add) in moves.iter_mut().zip(sim.table.moves()) {
                row.iter_mut().zip(add).for_each(|(m, a)| *m += a);
            }
        }
        use State::*;
        for (from, to) in [
            (NotShared, InStep),
            (NotShared, CardNewer),
            (InStep, CpuNewer),
            (CpuNewer, InStep),
            (CpuNewer, CardNewer),
            (InStep, CardNewer),
            (CardNewer, InStep),
            (CardNewer, CpuNewer),
            (CardNewer, CardNewer),
            (InStep, NotShared),
            (CardNewer, NotShared),
        ] {
            assert!(moves[from.index()][to.index()] > 0, "{from:?} to {to:?} never happened: {moves:?}");
        }
    }

    /// Every page the table can hold, with every event: a defined answer,
    /// guards set and opened in pairs, whole parts never copied up over
    /// bytes only the card holds.
    #[test]
    fn every_state_and_event_has_an_answer() {
        let mut pages: Vec<Option<Page>> = vec![None];
        for cpu in [0, 0b10] {
            for in_air in 0..3 {
                for unmerged in [false, true] {
                    for lazy in [false, true] {
                        pages.push(Some(Page { cpu, in_air, unmerged, lazy, ..Page::default() }));
                    }
                }
            }
        }
        let events = [
            Event::Sending { writes: false },
            Event::Sending { writes: true },
            Event::Written(0),
            Event::Written(0b100),
            Event::Landed,
            Event::Touched { write: false },
            Event::Touched { write: true },
            Event::Forgotten,
        ];
        let mut answered = 0;
        for page in &pages {
            for e in events {
                let mut t = Table::default();
                if let Some(p) = page {
                    t.pages.insert(7, *p);
                }
                let before = (t.state(7), t.guarded(7), t.in_air(7), page.is_some_and(|p| p.unmerged));
                let d = t.on(7, e);
                let after = (t.state(7), t.guarded(7));
                let what = format!("{page:?} {e:?} -> {d:?}, {after:?}");
                assert!(!d.guard || (!before.1 && after.1), "{what}");
                assert!(!d.open || (before.1 && !after.1), "{what}");
                assert!(before.1 == after.1 || d.guard || d.open, "{what}");
                assert!(d.up == 0 || d.exact || (before.2 == 0 && !before.3), "{what}");
                assert!(!d.make || before.0 == State::NotShared, "{what}");
                assert!(!d.merge || before.3 || e == Event::Landed, "{what}");
                assert!(!after.1 || after.0 == State::CardNewer, "{what}");
                assert!(State::ALL.contains(&after.0), "{what}");
                answered += 1;
            }
        }
        assert_eq!(answered, pages.len() * events.len());
    }

    /// The checks can fail: a model that copies whole parts up over a flight
    /// in the air, or merges nothing at landing, is caught.
    #[test]
    fn a_wrong_model_is_caught() {
        for wrong in 0..2 {
            let caught = std::panic::catch_unwind(|| {
                for seed in 0..2_000 {
                    let mut sim = Sim::new(0xbad_0000 + seed, 3);
                    for _ in 0..400 {
                        sim.ops += 1;
                        if wrong == 0 && sim.rng.chance(15) {
                            // Copies up as if nothing were in the air.
                            let page = sim.rng.below(sim.pages);
                            if sim.card[page].is_some() && sim.table.in_air(page as u64) > 0 {
                                let mut d = sim.table.on(page as u64, Event::Written(ALL));
                                d.up = sim.table.on(page as u64, Event::Sending { writes: false }).up;
                                d.exact = false;
                                sim.apply(page, d);
                            }
                        }
                        if wrong == 1 && sim.rng.chance(15) {
                            // Results thrown away at landing.
                            sim.landed.iter_mut().flatten().for_each(|v| *v = None);
                        }
                        sim.step();
                    }
                    sim.finish();
                }
            });
            assert!(caught.is_err(), "wrong model {wrong} passed");
        }
    }
}
