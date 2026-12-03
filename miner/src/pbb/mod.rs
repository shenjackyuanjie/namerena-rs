//! 纯 Rust PBB CPU 测号主入口、多线程调度、对拍验证与 CSV 输出。

#![cfg_attr(feature = "cpp-pbb", allow(dead_code, unused_imports))]

#[cfg_attr(feature = "cpp-pbb", allow(dead_code))]
mod config;
mod front;
#[cfg_attr(feature = "cpp-pbb", allow(dead_code))]
mod models;
#[cfg_attr(feature = "cpp-pbb", allow(dead_code))]
mod score;

use std::{
    cell::UnsafeCell,
    fs::{self, File},
    io::{BufWriter, Write},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use self::{
    config::{
        FAMILY_NAMES, Launch, NAME_LIMIT, Options, fill_decode, load_fill, make_fill, make_name, parse_arguments, parse_rules,
        prepare_launch,
    },
    front::{Front, FrontScratch, W as FRONT_WIDTH},
    score::{Counts, NameState, Record, ScorePlan, gate_level_of, score_full, score_output_keep, selection, wire},
};
use crate::interrupt;

const K_SPIN_LIMIT: u32 = 4096;
const K_DYNAMIC_CHUNK: u32 = 4096; // front_width (8) 的整数倍

#[derive(Default)]
struct Batch {
    counts: Counts,
    records: Vec<Record>,
    kernel_s: f64,
    gate_levels: Vec<u32>,
    gate_indices: Vec<u32>,
}

#[repr(C, align(64))]
#[derive(Default)]
struct Part {
    counts: Counts,
    rows: Vec<Record>,
    indices: Vec<u32>,
    error: Option<String>,
}

#[derive(Clone, Copy)]
struct Task {
    first: u64,
    n: u32,
    active: u32,
    capture: bool,
    verify_indices: bool,
}

#[repr(C, align(64))]
struct CacheAligned<T>(T);

struct SharedState {
    input: Launch,
    plan: ScorePlan,
    front: Option<Front>,
    dynamic_steal: bool,
    parts: Vec<UnsafeCell<Part>>,
    capture_records: UnsafeCell<Vec<Record>>,
    capture_levels: UnsafeCell<Vec<u32>>,
    task: UnsafeCell<Task>,
    epoch: CacheAligned<AtomicU64>,
    pending: CacheAligned<AtomicU32>,
    next_cursor: CacheAligned<AtomicU32>,
    closed: CacheAligned<AtomicBool>,
    sleep_mutex: Mutex<()>,
    sleep_cv: Condvar,
    sleepers: AtomicU32,
}

// Worker 线程只读写各自的 `parts[worker]` 槽位以及按不相交下标写 `capture_*` 切片。
unsafe impl Sync for SharedState {}

struct Device {
    shared: Arc<SharedState>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl Device {
    fn new(launch: Launch, opts: &Options) -> Self {
        let plan = ScorePlan::from_rules(&launch.rules);
        let front_env = std::env::var("TSWN_PBB_FRONT").ok();
        let mode = front_env.as_deref().unwrap_or("rust");
        if mode == "cpp" {
            eprintln!("提示：PBB CPU 已完全纯 Rust 化，TSWN_PBB_FRONT=cpp 自动走纯 Rust 前核");
        }
        let front = if !opts.cpu_scalar && mode != "scalar" {
            Some(Front::new(&launch))
        } else {
            None
        };
        let dynamic_steal = std::env::var("TSWN_PBB_SCHED").ok().as_deref() != Some("static");

        let threads = opts.threads as usize;
        let parts = (0..threads).map(|_| UnsafeCell::new(Part::default())).collect();
        let shared = Arc::new(SharedState {
            input: launch,
            plan,
            front,
            dynamic_steal,
            parts,
            capture_records: UnsafeCell::new(Vec::new()),
            capture_levels: UnsafeCell::new(Vec::new()),
            task: UnsafeCell::new(Task {
                first: 0,
                n: 0,
                active: 0,
                capture: false,
                verify_indices: false,
            }),
            epoch: CacheAligned(AtomicU64::new(0)),
            pending: CacheAligned(AtomicU32::new(0)),
            next_cursor: CacheAligned(AtomicU32::new(0)),
            closed: CacheAligned(AtomicBool::new(false)),
            sleep_mutex: Mutex::new(()),
            sleep_cv: Condvar::new(),
            sleepers: AtomicU32::new(0),
        });

        let mut workers = Vec::with_capacity(threads.saturating_sub(1));
        for worker_id in 1..threads {
            let shared_clone = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(&shared_clone, worker_id)));
        }
        Self { shared, workers }
    }

    fn run(&mut self, first: u64, n: u32, capture: bool, verify_indices: bool) -> Result<Batch, String> {
        let mut out = Batch::default();
        if n == 0 {
            return Ok(out);
        }
        if capture {
            let levels = unsafe { &mut *self.shared.capture_levels.get() };
            let records = unsafe { &mut *self.shared.capture_records.get() };
            levels.clear();
            levels.resize(n as usize, 0);
            records.clear();
            records.resize_with(n as usize, Record::default);
        }
        let active = n.min(self.shared.parts.len() as u32);
        unsafe {
            *self.shared.task.get() = Task {
                first,
                n,
                active,
                capture,
                verify_indices,
            };
        }
        self.shared.next_cursor.0.store(0, Ordering::Relaxed);
        let used_dynamic = self.shared.dynamic_steal && active > 1 && n >= K_DYNAMIC_CHUNK * 2;
        if active > 1 {
            self.shared.pending.0.store(active - 1, Ordering::Relaxed);
            self.shared.epoch.0.fetch_add(1, Ordering::Release);
            if self.shared.sleepers.load(Ordering::Acquire) > 0 {
                let _guard = self.shared.sleep_mutex.lock().unwrap();
                self.shared.sleep_cv.notify_all();
            }
        }
        work_one(&self.shared, 0);
        if active > 1 {
            let mut spins = 0u32;
            while self.shared.pending.0.load(Ordering::Acquire) != 0 {
                spins += 1;
                if spins < K_SPIN_LIMIT {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                    spins = 0;
                }
            }
        }
        for part in self.shared.parts.iter().take(active as usize) {
            let part = unsafe { &*part.get() };
            if let Some(err) = &part.error {
                return Err(err.clone());
            }
            out.counts.passed += part.counts.passed;
            out.counts.keep += part.counts.keep;
            out.counts.blue += part.counts.blue;
            out.counts.ptt += part.counts.ptt;
            out.counts.eligible += part.counts.eligible;
        }
        if capture {
            let levels = unsafe { &mut *self.shared.capture_levels.get() };
            let records = unsafe { &mut *self.shared.capture_records.get() };
            out.gate_levels = std::mem::take(levels);
            out.records = std::mem::take(records);
        } else {
            out.records.reserve(out.counts.keep as usize + out.counts.blue as usize);
            if verify_indices {
                out.gate_indices.reserve(out.counts.eligible as usize);
            }
            for part in self.shared.parts.iter().take(active as usize) {
                let part = unsafe { &*part.get() };
                out.records.extend(part.rows.iter().cloned());
                out.gate_indices.extend_from_slice(&part.indices);
            }
            if used_dynamic {
                if out.records.len() > 1 {
                    out.records.sort_unstable_by_key(|r| r.index);
                }
                if verify_indices && out.gate_indices.len() > 1 {
                    out.gate_indices.sort_unstable();
                }
            }
        }
        out.counts.written = out.records.len() as u32;
        Ok(out)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.shared.closed.0.store(true, Ordering::Release);
        {
            let _guard = self.shared.sleep_mutex.lock().unwrap();
        }
        self.shared.sleep_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: &SharedState, worker: usize) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        while shared.epoch.0.load(Ordering::Acquire) == seen {
            if shared.closed.0.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins < K_SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                shared.sleepers.fetch_add(1, Ordering::AcqRel);
                let mut guard = shared.sleep_mutex.lock().unwrap();
                while !shared.closed.0.load(Ordering::Acquire) && shared.epoch.0.load(Ordering::Acquire) == seen {
                    guard = shared.sleep_cv.wait(guard).unwrap();
                }
                drop(guard);
                shared.sleepers.fetch_sub(1, Ordering::Relaxed);
                spins = 0;
            }
        }
        if shared.closed.0.load(Ordering::Acquire) {
            return;
        }
        seen = shared.epoch.0.load(Ordering::Acquire);
        let active = unsafe { (*shared.task.get()).active };
        if (worker as u32) < active {
            work_one(shared, worker);
            shared.pending.0.fetch_sub(1, Ordering::Release);
        }
    }
}

fn work_one(shared: &SharedState, worker: usize) {
    let part = unsafe { &mut *shared.parts[worker].get() };
    part.counts = Counts::default();
    part.rows.clear();
    part.indices.clear();
    part.error = None;

    let task = unsafe { *shared.task.get() };
    let mut name_state = NameState::default();
    name_state.init_candidate(&shared.input);
    let mut name_buf = [0u8; NAME_LIMIT + 1];
    let mut scratch = FrontScratch::default();

    if shared.dynamic_steal && task.active > 1 && task.n >= K_DYNAMIC_CHUNK * 2 {
        loop {
            let begin = shared.next_cursor.0.fetch_add(K_DYNAMIC_CHUNK, Ordering::Relaxed);
            if begin >= task.n {
                break;
            }
            let end = (begin + K_DYNAMIC_CHUNK).min(task.n);
            run_range(shared, part, &task, &mut name_state, &mut name_buf, &mut scratch, begin, end);
        }
    } else {
        let begin = ((task.n as u64 * worker as u64) / task.active as u64) as u32;
        let end = ((task.n as u64 * (worker as u64 + 1)) / task.active as u64) as u32;
        run_range(shared, part, &task, &mut name_state, &mut name_buf, &mut scratch, begin, end);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn evaluate_candidate(
    shared: &SharedState,
    part: &mut Part,
    task: &Task,
    name_state: &mut NameState,
    name_buf: &mut [u8; NAME_LIMIT + 1],
    capture_levels: &mut [u32],
    capture_records: &mut [Record],
    i: u32,
    level: u32,
) {
    if level != u32::MAX {
        if task.capture {
            capture_levels[i as usize] = level;
        }
        if level != 0 {
            part.counts.eligible += 1;
            if task.verify_indices {
                part.indices.push(i);
            }
        } else {
            if task.capture {
                capture_records[i as usize].index = i;
            }
            return;
        }
    }
    make_name(&shared.input, task.first + i as u64, name_buf);
    let (scored, _) = score_full(name_buf, shared.input.name_len, name_state, &shared.plan);
    let flags = selection(&shared.input.rules, &scored);
    part.counts.passed += u32::from(scored.flag);
    part.counts.keep += u32::from(flags.keep);
    part.counts.blue += u32::from(flags.blue);
    part.counts.ptt += u32::from(flags.ptt);
    if task.capture {
        capture_records[i as usize] = wire(i, flags, &scored);
    } else if flags.keep || flags.blue {
        part.rows.push(wire(i, flags, &scored));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_range(
    shared: &SharedState,
    part: &mut Part,
    task: &Task,
    name_state: &mut NameState,
    name_buf: &mut [u8; NAME_LIMIT + 1],
    scratch: &mut FrontScratch,
    begin: u32,
    end: u32,
) {
    let capture_records = unsafe { &mut *shared.capture_records.get() };
    let capture_levels = unsafe { &mut *shared.capture_levels.get() };

    let mut i = begin;
    let aggressive = shared.front.is_some();
    if let Some(front) = &shared.front {
        if !task.capture {
            const K_SCAN_BATCH: u32 = 4096;
            let mut hit_offsets = [0u32; K_SCAN_BATCH as usize];
            let mut hit_levels = [0u32; K_SCAN_BATCH as usize];
            while end - i >= FRONT_WIDTH as u32 {
                let count = K_SCAN_BATCH.min((end - i) & !(FRONT_WIDTH as u32 - 1));
                let hits = front.scan_hits(task.first + i as u64, count, &mut hit_offsets, &mut hit_levels, scratch);
                for h in 0..hits {
                    evaluate_candidate(
                        shared,
                        part,
                        task,
                        name_state,
                        name_buf,
                        capture_levels,
                        capture_records,
                        i + hit_offsets[h],
                        hit_levels[h],
                    );
                }
                i += count;
            }
        } else {
            let mut levels = [0u32; FRONT_WIDTH];
            while end - i >= FRONT_WIDTH as u32 {
                front.levels(task.first + i as u64, &mut levels, scratch);
                for (lane, &lvl) in levels.iter().enumerate() {
                    evaluate_candidate(
                        shared,
                        part,
                        task,
                        name_state,
                        name_buf,
                        capture_levels,
                        capture_records,
                        i + lane as u32,
                        lvl,
                    );
                }
                i += FRONT_WIDTH as u32;
            }
        }
    }

    while i < end {
        let mut level = u32::MAX;
        if aggressive || task.capture || task.verify_indices {
            make_name(&shared.input, task.first + i as u64, name_buf);
            name_state.load_name(name_buf);
            level = gate_level_of(&name_state.name_base) as u32;
        }
        evaluate_candidate(
            shared,
            part,
            task,
            name_state,
            name_buf,
            capture_levels,
            capture_records,
            i,
            level,
        );
        i += 1;
    }
}

fn cpu_reference(input: &Launch, first: u64, n: u32, threads: u32) -> Result<Batch, String> {
    let jobs = n;
    let threads = threads.min(jobs).max(1);
    let mut out = Batch::default();
    out.gate_levels.resize(n as usize, 0);
    out.records.resize_with(n as usize, Record::default);
    let plan = ScorePlan::from_rules(&input.rules);
    let check_keep = input.rules.any_gate != 0;

    let mut parts: Vec<Counts> = vec![Counts::default(); threads as usize];
    let gate_ptr = out.gate_levels.as_mut_ptr() as usize;
    let rec_ptr = out.records.as_mut_ptr() as usize;

    thread::scope(|s| -> Result<(), String> {
        let mut handles = Vec::with_capacity(threads as usize);
        for (t, counts) in parts.iter_mut().enumerate() {
            handles.push(s.spawn(move || -> Result<(), String> {
                let mut state = NameState::default();
                state.init_candidate(input);
                let mut name_buf = [0u8; NAME_LIMIT + 1];
                let begin = (jobs as u64 * t as u64 / threads as u64) as u32;
                let end = (jobs as u64 * (t as u64 + 1) / threads as u64) as u32;
                let gate_slice = unsafe { std::slice::from_raw_parts_mut(gate_ptr as *mut u32, n as usize) };
                let rec_slice = unsafe { std::slice::from_raw_parts_mut(rec_ptr as *mut Record, n as usize) };
                for i in begin..end {
                    make_name(input, first + i as u64, &mut name_buf);
                    let (scored, lvl) = score_full(&name_buf, input.name_len, &mut state, &plan);
                    gate_slice[i as usize] = lvl as u32;
                    let flags = selection(&input.rules, &scored);
                    if flags.keep != score_output_keep(&plan, &scored, check_keep) {
                        return Err("主收集判定与 PBB 原版不同".to_string());
                    }
                    counts.passed += u32::from(scored.flag);
                    counts.keep += u32::from(flags.keep);
                    counts.blue += u32::from(flags.blue);
                    counts.ptt += u32::from(flags.ptt);
                    rec_slice[i as usize] = wire(i, flags, &scored);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().map_err(|_| "参考线程崩溃".to_string())??;
        }
        Ok(())
    })?;

    for part in parts {
        out.counts.passed += part.passed;
        out.counts.keep += part.keep;
        out.counts.blue += part.blue;
        out.counts.ptt += part.ptt;
    }
    out.counts.written = out.records.len() as u32;
    Ok(out)
}

fn records_equal(a: &Record, b: &Record) -> bool {
    let close_enough = |x: f64, y: f64| x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-11 * (1.0 + y.abs());
    a.index == b.index
        && a.passed == b.passed
        && a.keep == b.keep
        && a.blue == b.blue
        && a.ptt == b.ptt
        && a.xp == b.xp
        && a.xd == b.xd
        && a.sum == b.sum
        && a.tag == b.tag
        && a.shadow == b.shadow
        && a.illusion == b.illusion
        && a.pp_ref == b.pp_ref
        && a.qp_ref == b.qp_ref
        && a.scores == b.scores
        && a.potential == b.potential
        && a.props == b.props
        && a.ids == b.ids
        && a.freqs == b.freqs
        && close_enough(a.effective, b.effective)
        && close_enough(a.strength, b.strength)
        && close_enough(a.deduction, b.deduction)
}

fn write_fields(out: &mut impl Write, r: &Record) -> std::io::Result<()> {
    write!(out, ",{},{},{},{}", u8::from(r.keep), u8::from(r.blue), u8::from(r.ptt), r.sum)?;
    for v in r.scores {
        write!(out, ",{v}")?;
    }
    for v in r.potential {
        write!(out, ",{v}")?;
    }
    for v in r.props {
        write!(out, ",{v}")?;
    }
    for v in r.ids {
        write!(out, ",{v}")?;
    }
    for v in r.freqs {
        write!(out, ",{v}")?;
    }
    Ok(())
}

fn write_csv_field(out: &mut impl Write, s: &str) -> std::io::Result<()> {
    out.write_all(b"\"")?;
    for &b in s.as_bytes() {
        if b == b'"' {
            out.write_all(b"\"\"")?;
        } else {
            out.write_all(&[b])?;
        }
    }
    out.write_all(b"\"")
}

fn write_header(out: &mut impl Write) -> std::io::Result<()> {
    out.write_all(b"id,full_name,keep,blue,ptt,sum")?;
    for s in FAMILY_NAMES {
        write!(out, ",{s}")?;
    }
    for s in FAMILY_NAMES {
        write!(out, ",ptt_{s}")?;
    }
    for i in 0..8 {
        write!(out, ",prop{i}")?;
    }
    for i in 0..16 {
        write!(out, ",skill{i}")?;
    }
    for i in 0..16 {
        write!(out, ",freq{i}")?;
    }
    out.write_all(b"\n")
}

fn write_batch(out: &mut impl Write, opts: &Options, input: &Launch, first: u64, batch: &Batch) -> std::io::Result<()> {
    let mut name_buf = [0u8; NAME_LIMIT + 1];
    for record in &batch.records {
        let id = first + record.index as u64;
        make_name(input, id, &mut name_buf);
        let name = std::str::from_utf8(&name_buf[..input.name_len]).unwrap_or("");
        write!(out, "{id},")?;
        write_csv_field(out, &format!("{name}@{}", opts.team))?;
        write_fields(out, record)?;
        out.write_all(b"\n")?;
    }
    Ok(())
}

fn validate(opts: &Options, input: &Launch, device: &mut Device) -> Result<(), String> {
    let mut id = opts.start;
    let mut remaining = opts.validate;
    if remaining as u64 > u64::MAX - id {
        return Err("validation range overflow".to_string());
    }
    let mut passed = 0u64;
    let mut keep = 0u64;
    let mut blue = 0u64;
    let mut ptt = 0u64;

    while remaining != 0 {
        let n = remaining.min(opts.batch);
        if interrupt::requested() {
            return Ok(());
        }
        let actual = device.run(id, n, true, false)?;
        let verify_gate_indices = !actual.gate_levels.is_empty();
        let expected = cpu_reference(input, id, n, opts.threads)?;
        let expected_eligible = expected.gate_levels.iter().filter(|&&l| l != 0).count() as u32;
        if actual.counts.eligible != expected_eligible {
            return Err(format!("Q gate count mismatch at {id}"));
        }
        if verify_gate_indices && actual.gate_levels != expected.gate_levels {
            let idx = actual
                .gate_levels
                .iter()
                .zip(&expected.gate_levels)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!("Q 门档位不同，ID {}", id + idx as u64));
        }
        if actual.records.len() != n as usize {
            return Err(format!("validation output count mismatch at {id}"));
        }
        for i in 0..n as usize {
            if !records_equal(&actual.records[i], &expected.records[i]) {
                return Err(format!("validation field mismatch: ID {}", id + i as u64));
            }
        }
        let same_counts = |c: Counts| {
            c.passed == expected.counts.passed
                && c.keep == expected.counts.keep
                && c.blue == expected.counts.blue
                && c.ptt == expected.counts.ptt
        };
        if !same_counts(actual.counts) {
            return Err(format!("validation stage count mismatch at {id}"));
        }

        let emitted = device.run(id, n, false, verify_gate_indices)?;
        if !same_counts(emitted.counts) || emitted.counts.eligible != actual.counts.eligible {
            return Err(format!("filtered stage count mismatch at {id}"));
        }
        if verify_gate_indices {
            let mut slot = 0usize;
            for (i, &lvl) in expected.gate_levels.iter().enumerate() {
                if lvl == 0 {
                    continue;
                }
                if slot == emitted.gate_indices.len() || emitted.gate_indices[slot] != i as u32 {
                    return Err(format!("Q 门压缩下标不同 ID {}", id + i as u64));
                }
                slot += 1;
            }
            if slot != emitted.gate_indices.len() {
                return Err(format!("extra Q gate indices at {id}"));
            }
        }
        let mut slot = 0usize;
        for r in &expected.records {
            if r.keep || r.blue {
                if slot >= emitted.records.len() || !records_equal(&emitted.records[slot], r) {
                    return Err(format!("filtered output mismatch: ID {}", id + r.index as u64));
                }
                slot += 1;
            }
        }
        if slot != emitted.records.len() {
            return Err(format!("extra filtered records at {id}"));
        }

        passed += actual.counts.passed as u64;
        keep += actual.counts.keep as u64;
        blue += actual.counts.blue as u64;
        ptt += actual.counts.ptt as u64;
        remaining -= n;
        id += n as u64;
    }
    println!(
        "validated={} passed={passed} keep={keep} blue={blue} nonzero_ptt={ptt}",
        opts.validate
    );
    Ok(())
}

struct Progress {
    next: u64,
    passed: u64,
    keep: u64,
    blue: u64,
    ptt: u64,
    eligible: u64,
    kernel: f64,
}

impl Progress {
    fn new(start: u64) -> Self {
        Self {
            next: start,
            passed: 0,
            keep: 0,
            blue: 0,
            ptt: 0,
            eligible: 0,
            kernel: 0.0,
        }
    }

    fn add(&mut self, batch: &Batch, n: u32) {
        self.passed += batch.counts.passed as u64;
        self.keep += batch.counts.keep as u64;
        self.blue += batch.counts.blue as u64;
        self.ptt += batch.counts.ptt as u64;
        self.eligible += batch.counts.eligible as u64;
        self.kernel += batch.kernel_s;
        self.next += n as u64;
    }
}

fn mine(opts: &Options, input: &Launch, label: &str, device: &mut Device) -> Result<(), String> {
    let end = opts.end.unwrap();
    let start = Instant::now();
    let file = File::create(opts.out.join("results.csv")).map_err(|e| format!("无法创建结果文件：{e}"))?;
    let mut out = BufWriter::new(file);
    write_header(&mut out).and_then(|_| out.flush()).map_err(|e| e.to_string())?;

    let mut progress = Progress::new(opts.start);
    let mut last_report = start;
    let report = |status: &str, progress: &Progress| {
        let elapsed = start.elapsed().as_secs_f64().max(1e-9);
        let n = progress.next - opts.start;
        let rate = n as f64 / elapsed;
        eprintln!(
            "{label} {status} count={n} keep={} blue={} nonzero_ptt={} next_id={} names/s={rate:.2} T/day={:.2} T/week={:.2}",
            progress.keep,
            progress.blue,
            progress.ptt,
            progress.next,
            rate * 86400.0 / 1e12,
            rate * 604800.0 / 1e12,
        );
    };

    let mut first = opts.start;
    while !interrupt::requested() {
        let rem = end - first;
        let n = (opts.batch as u64).min(rem) as u32;
        if n == 0 {
            break;
        }
        let batch = device.run(first, n, false, false)?;
        write_batch(&mut out, opts, input, first, &batch).map_err(|e| e.to_string())?;
        progress.add(&batch, n);
        first += n as u64;
        if last_report.elapsed() >= Duration::from_secs(opts.report as u64) {
            out.flush().map_err(|e| e.to_string())?;
            report("运行中", &progress);
            last_report = Instant::now();
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    let status = if progress.next == end { "已完成" } else { "已停止" };
    report(status, &progress);
    Ok(())
}

fn measure(opts: &Options, input: &Launch, label: &str, device: &mut Device, metrics: &mut impl Write) -> Result<(), String> {
    let end = if input.shuffle.domain != 0 {
        input.shuffle.domain
    } else {
        u64::MAX
    };
    let warmup = (opts.batch as u64).min(end - opts.start) as u32;
    let _ = device.run(opts.start, warmup, false, false)?;

    let start = Instant::now();
    let file = File::create(opts.out.join(format!("{label}.csv"))).map_err(|e| format!("无法创建结果文件：{e}"))?;
    let mut out = BufWriter::new(file);
    write_header(&mut out).map_err(|e| e.to_string())?;

    let mut progress = Progress::new(opts.start);
    let mut first = opts.start;
    while !interrupt::requested() && start.elapsed() < Duration::from_secs(opts.seconds as u64) {
        let n = (opts.batch as u64).min(end - first) as u32;
        if n == 0 {
            break;
        }
        let batch = device.run(first, n, false, false)?;
        write_batch(&mut out, opts, input, first, &batch).map_err(|e| e.to_string())?;
        progress.add(&batch, n);
        first += n as u64;
    }
    out.flush().map_err(|e| e.to_string())?;

    let elapsed = start.elapsed().as_secs_f64();
    let n = progress.next - opts.start;
    let rate = n as f64 / elapsed;
    writeln!(
        metrics,
        "{label},{n},{},{},{},{},{elapsed:.9},{:.9},{rate:.9},{:.9},{:.9},{}",
        progress.passed,
        progress.keep,
        progress.blue,
        progress.ptt,
        progress.kernel,
        rate * 86400.0 / 1e12,
        rate * 604800.0 / 1e12,
        progress.eligible
    )
    .and_then(|_| metrics.flush())
    .map_err(|e| e.to_string())?;

    println!(
        "{label} elapsed={elapsed} count={n} scored={} keep={} blue={} nonzero_ptt={} names/s={rate}",
        progress.passed, progress.keep, progress.blue, progress.ptt
    );
    Ok(())
}

#[cfg(feature = "cpp-pbb")]
mod pbb_cpp {
    use std::{ffi::CString, os::raw::c_char};

    unsafe extern "C" {
        fn tswn_pbb_main(argc: i32, argv: *const *const c_char) -> i32;
    }

    pub(crate) fn run() -> i32 {
        match dispatch() {
            Ok(code) => code,
            Err(error) => {
                eprintln!("PBB CPU：{error}");
                2
            }
        }
    }

    fn dispatch() -> Result<i32, &'static str> {
        let args = std::env::args_os()
            .skip(1)
            .map(|arg| {
                let arg = arg.into_string().map_err(|_| "参数需要 UTF-8")?;
                CString::new(arg).map_err(|_| "参数不能含 NUL")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let argv: Vec<_> = args.iter().map(|arg| arg.as_ptr()).collect();
        let argc = i32::try_from(argv.len()).map_err(|_| "命令行参数过多")?;
        Ok(unsafe { tswn_pbb_main(argc, argv.as_ptr()) })
    }
}

pub(crate) fn run() -> i32 {
    #[cfg(feature = "cpp-pbb")]
    {
        pbb_cpp::run()
    }
    #[cfg(not(feature = "cpp-pbb"))]
    match dispatch() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("PBB cpu：{error}");
            1
        }
    }
}

#[cfg_attr(feature = "cpp-pbb", allow(dead_code))]
fn dispatch() -> Result<i32, String> {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().map_err(|_| "参数需要 UTF-8".to_string()))
        .collect::<Result<Vec<_>, _>>()?;

    if args.len() == 1 || (args.len() == 2 && args[1] == "--help") {
        println!(
            "PBB cpu 测号\n  \
            --mine --out 新目录 [--start ID] [--end ID | --count N] [--report-interval 秒]\n  \
            --out 新目录 [--cpu-path fast|scalar] [--seconds 60 | --validate N]\n  \
            共用选项：--plan 文件 --team 队名 --name-template 模板 --batch N --threads N\n  \
            测号结果写入 results.csv；Ctrl+C 完成当前批次后报告 next_id。\n  \
            --fill-plan 文件 --shuffle affine|mix|feistel --seed N\n  \
            --encode-id ID | --decode-fill 填充（不需要 --out）"
        );
        return Ok(0);
    }

    let mut opts = parse_arguments(&args)?;
    let plan = parse_rules(&mut opts)?;
    let fill = load_fill(&opts.fill_plan)?;
    let fill_domain = fill.domain;
    let fill_length = fill.length;
    let input = prepare_launch(&opts, plan, fill)?;

    if let Some(text) = &opts.decode {
        println!("{}", fill_decode(&input, text)?);
        return Ok(0);
    }
    if let Some(id) = opts.encode {
        if fill_domain != 0 && id >= fill_domain {
            return Err("ID 超出填充容量".to_string());
        }
        let mut bytes = [0u8; NAME_LIMIT];
        make_fill(&input, id, &mut bytes[..fill_length]);
        let s = std::str::from_utf8(&bytes[..fill_length]).map_err(|_| "生成填充非 UTF-8".to_string())?;
        println!("{s}");
        return Ok(0);
    }

    let range_end = if fill_domain != 0 { fill_domain } else { u64::MAX };
    if opts.mine {
        let end = opts.end.unwrap_or(range_end);
        opts.end = Some(end);
        if opts.start > end || end > range_end {
            return Err("测号区间必须满足 start <= end <= 填充容量".to_string());
        }
    } else if opts.start >= range_end || (opts.validate as u64) > range_end - opts.start {
        return Err("基准区间超出填充容量".to_string());
    }

    interrupt::install().map_err(|_| "无法注册 Ctrl+C 处理器".to_string())?;
    fs::create_dir(&opts.out).map_err(|_| "输出目录已经存在".to_string())?;

    let mut device = Device::new(input.clone(), &opts);
    if opts.validate != 0 {
        validate(&opts, &input, &mut device)?;
    } else if opts.mine {
        mine(&opts, &input, "cpu", &mut device)?;
    } else {
        let metrics_file = File::create(opts.out.join("metrics.csv")).map_err(|e| format!("无法创建指标文件：{e}"))?;
        let mut metrics = BufWriter::new(metrics_file);
        writeln!(
            metrics,
            "backend,candidates,passed,normal,blue,nonzero_ptt,e2e_s,kernel_s,names_s,T_per_day,T_per_week,eligible"
        )
        .map_err(|e| e.to_string())?;
        measure(&opts, &input, "cpu", &mut device, &mut metrics)?;
    }

    Ok(if interrupt::requested() { 130 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip_and_legacy() {
        let mut opts = Options::default();
        let rules = parse_rules(&mut opts).unwrap();
        let legacy_launch = prepare_launch(&opts, rules, Default::default()).unwrap();
        assert_eq!(fill_decode(&legacy_launch, "一亙幩侾最㴁").unwrap(), 10_531_700_325_988);

        for shuffle in [1u32, 2, 3] {
            opts.shuffle = shuffle;
            opts.seed = Some(u64::MAX);
            let launch = prepare_launch(&opts, rules, Default::default()).unwrap();
            for id in [0u64, 1, 4294967296, u64::MAX] {
                let mut bytes = [0u8; NAME_LIMIT];
                make_fill(&launch, id, &mut bytes[..launch.fill_len]);
                let text = std::str::from_utf8(&bytes[..launch.fill_len]).unwrap();
                assert_eq!(fill_decode(&launch, text).unwrap(), id);
            }
        }
    }

    #[test]
    fn fast_front_matches_scalar_reference_on_football_hit() {
        let mut opts = Options {
            threads: 2,
            batch: 256,
            ..Options::default()
        };
        let rules = parse_rules(&mut opts).unwrap();
        let launch = prepare_launch(&opts, rules, Default::default()).unwrap();
        let first = 460_778_700u64;
        let n = 64u32;

        let mut dev = Device::new(launch.clone(), &opts);
        let fast = dev.run(first, n, true, false).unwrap();
        let ref_batch = cpu_reference(&launch, first, n, 2).unwrap();
        assert_eq!(fast.gate_levels, ref_batch.gate_levels);
        assert_eq!(fast.counts.passed, ref_batch.counts.passed);
        assert_eq!(fast.counts.keep, ref_batch.counts.keep);
        for (a, b) in fast.records.iter().zip(&ref_batch.records) {
            assert!(records_equal(a, b));
        }
        // ID 460778730 is offset 30 -> known football hit
        assert!(fast.records[30].keep);
    }
}
