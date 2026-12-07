//! Per-phase wall-clock timers of an engine load.
//!
//! Off unless `CHIME_CANDLE_LOAD_PROFILE` is set (to anything but `0`, `off`, `false` or `no`) or a
//! program calls [`enable`]; then every [`span`] records how long a phase took, which thread ran it
//! and how many bytes it moved, and [`scope`] prints the table of what ran inside it to stderr when
//! it ends. Spans nest per thread (the table shows the nesting), a worker thread attaches its spans
//! under the span that started it with [`Context`], and spans with the same path are summed.
//!
//! ```text
//! CHIME_CANDLE_LOAD_PROFILE=1 <a program that loads the 0.6B voice pack>    # measured on a loaded machine
//! voice load: 59.7 ms (phases in order of their first start; sum adds the threads)
//!   start ms   wall ms    sum ms      n  phase                                         MB (GB/s)  threads
//!        0.0      83.8      83.8      1  gpu_start                                                chime-candle-gpu
//!       56.5      59.7      59.7      1  voice load                                               main
//!       56.5       0.1       0.1      1    prewarm.spawn                                          main
//!       56.7      46.5      46.5      1    weights                                                main
//!       56.7      34.1      34.1      1    arena                                                  chime-candle-arena
//!       58.4       2.8       2.8      1        allocate                               507.8 (179.1)  main
//!       61.4      38.2      38.2      1        resident                                           chime-candle-resident
//!       61.4      34.2     248.2   1236        read                                   507.8 (2.0)  chime-candle-load-1,...,main
//! ```
//!
//! (an excerpt: the table lists every phase of the load. `start` is the offset of the first span of
//! a path from the first use of the profile, `wall` the time from its first start to its last end,
//! `sum` the total of its spans, `n` how many there were.)
//!
//! The cost when the profile is off is one relaxed atomic load per span; the engines call it at the
//! boundaries of the phases of `load` (tens of calls, a few hundred for the per-tensor spans of the
//! loader), never inside a step. `sum` is the total time of the spans of a path (a path that runs
//! on several threads adds the times of the threads, so it can exceed `wall`), `wall` the time from
//! the first start to the last end of the spans of the path.

use std::{
    cell::RefCell,
    collections::HashMap,
    fmt::Write as _,
    marker::PhantomData,
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

/// The environment variable that turns the profile on.
pub const ENV: &str = "CHIME_CANDLE_LOAD_PROFILE";

/// 0 = not decided yet, 1 = off, 2 = on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// What a finished span recorded.
#[derive(Debug, Clone)]
struct Record {
    /// The names of the enclosing spans and the span's own, joined by `/`.
    path: String,
    /// Name of the thread (or its id).
    thread: String,
    /// Start, since the first use of the profile in this process.
    start: Duration,
    /// How long it took.
    elapsed: Duration,
    /// Bytes that the phase moved (0 when it does not move any).
    bytes: u64,
}

fn records() -> &'static Mutex<Vec<Record>> {
    static RECORDS: OnceLock<Mutex<Vec<Record>>> = OnceLock::new();
    RECORDS.get_or_init(|| Mutex::new(Vec::new()))
}

/// The instant that start offsets are measured from.
fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

thread_local! {
    /// The names of the spans that are open on this thread, outermost first.
    static STACK: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    /// The path of the span that started this thread's work (see [`Context`]).
    static BASE: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Whether spans are recorded (the environment is read once).
#[must_use]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var(ENV).is_ok_and(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "off" | "false" | "no"
                )
            });
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Turns the profile on (or off) for this process, whatever the environment says.
pub fn enable(on: bool) {
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    if on {
        let _ = epoch();
    }
}

/// A running timer; the phase is recorded when it is dropped.
#[derive(Debug)]
#[must_use = "a span measures until it is dropped"]
pub struct Span {
    live: Option<Live>,
    /// A span ends on the thread that started it (the open spans of a thread are a stack).
    not_send: PhantomData<*const ()>,
}

#[derive(Debug)]
struct Live {
    start: Instant,
    bytes: u64,
}

/// Starts timing the phase `name` (nothing happens when the profile is off).
pub fn span(name: &'static str) -> Span {
    if !enabled() {
        return Span {
            live: None,
            not_send: PhantomData,
        };
    }
    let _ = epoch();
    STACK.with(|s| s.borrow_mut().push(name));
    Span {
        live: Some(Live {
            start: Instant::now(),
            bytes: 0,
        }),
        not_send: PhantomData,
    }
}

impl Span {
    /// Says that the phase moved `bytes` more bytes (the table shows the rate).
    pub fn add_bytes(&mut self, bytes: u64) {
        if let Some(live) = &mut self.live {
            live.bytes = live.bytes.saturating_add(bytes);
        }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let Some(live) = self.live.take() else {
            return;
        };
        let elapsed = live.start.elapsed();
        let path = STACK.with(|s| {
            let mut stack = s.borrow_mut();
            let base = BASE.with(|b| b.borrow().clone());
            let mut path = base;
            for name in stack.iter() {
                if !path.is_empty() {
                    path.push('/');
                }
                path.push_str(name);
            }
            stack.pop();
            path
        });
        let thread = std::thread::current();
        let record = Record {
            path,
            thread: thread
                .name()
                .map_or_else(|| format!("{:?}", thread.id()), str::to_string),
            start: live.start.saturating_duration_since(epoch()),
            elapsed,
            bytes: live.bytes,
        };
        records()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(record);
    }
}

/// The path of the spans that are open on a thread, to hand to a worker thread: the spans that the
/// worker records are then listed under the span that started it.
#[derive(Debug, Clone, Default)]
pub struct Context {
    path: String,
}

impl Context {
    /// The context of the calling thread (empty when the profile is off).
    #[must_use]
    pub fn current() -> Self {
        if !enabled() {
            return Self::default();
        }
        let path = STACK.with(|s| {
            let stack = s.borrow();
            let mut path = BASE.with(|b| b.borrow().clone());
            for name in stack.iter() {
                if !path.is_empty() {
                    path.push('/');
                }
                path.push_str(name);
            }
            path
        });
        Self { path }
    }

    /// Makes the calling thread's spans start under this context until the guard is dropped.
    #[must_use]
    pub fn enter(&self) -> ContextGuard {
        let previous = BASE.with(|b| std::mem::replace(&mut *b.borrow_mut(), self.path.clone()));
        ContextGuard { previous }
    }
}

/// Restores the previous context of the thread when dropped, see [`Context::enter`].
#[derive(Debug)]
pub struct ContextGuard {
    previous: String,
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        BASE.with(|b| *b.borrow_mut() = std::mem::take(&mut self.previous));
    }
}

/// A top-level span that prints the table of everything recorded since the last table when it
/// ends: the engines wrap their `load` in one.
#[derive(Debug)]
#[must_use = "the table is printed when the scope is dropped"]
pub struct Scope {
    label: &'static str,
    span: Option<Span>,
}

/// Starts timing the load of `label` (`"voice load"`); prints the table when the returned value is
/// dropped. Nothing happens when the profile is off.
pub fn scope(label: &'static str) -> Scope {
    Scope {
        label,
        span: enabled().then(|| span(label)),
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if self.span.take().is_some() {
            eprint!("{}", report(self.label, &take()));
        }
    }
}

/// Removes and returns what was recorded so far.
fn take() -> Vec<Record> {
    std::mem::take(&mut *records().lock().unwrap_or_else(PoisonError::into_inner))
}

/// One row of the table: the spans of one path.
#[derive(Debug, Default)]
struct Row {
    count: usize,
    sum: Duration,
    first_start: Option<Duration>,
    last_end: Duration,
    bytes: u64,
    threads: Vec<String>,
}

/// The table of `records` as text: one line per path, in the order of the first start, indented by
/// the depth of the path.
fn report(label: &str, records: &[Record]) -> String {
    let mut rows: HashMap<&str, Row> = HashMap::new();
    for r in records {
        let row = rows.entry(r.path.as_str()).or_default();
        row.count += 1;
        row.sum += r.elapsed;
        row.first_start = Some(row.first_start.map_or(r.start, |s| s.min(r.start)));
        row.last_end = row.last_end.max(r.start + r.elapsed);
        row.bytes = row.bytes.saturating_add(r.bytes);
        if !row.threads.contains(&r.thread) {
            row.threads.push(r.thread.clone());
        }
    }
    let mut paths: Vec<&str> = rows.keys().copied().collect();
    // a parent is listed before its children (equal starts: the shorter path first)
    paths.sort_by(|a, b| {
        let key = |p: &str| (rows[p].first_start.unwrap_or_default(), p.len());
        key(a).cmp(&key(b)).then_with(|| a.cmp(b))
    });
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let origin = paths
        .iter()
        .filter_map(|p| rows[p].first_start)
        .min()
        .unwrap_or_default();
    let mut out = String::new();
    let total = rows.get(label).map_or(0.0, |r| {
        ms(r.last_end.saturating_sub(r.first_start.unwrap_or_default()))
    });
    let _ = writeln!(
        out,
        "{label}: {total:.1} ms (phases in order of their first start; sum adds the threads)"
    );
    let _ = writeln!(
        out,
        "  {:>8} {:>9} {:>9} {:>6}  {:<44} {:>10}  threads",
        "start ms", "wall ms", "sum ms", "n", "phase", "MB (GB/s)"
    );
    for path in paths {
        let row = &rows[path];
        let depth = path.matches('/').count();
        let name = path.rsplit('/').next().unwrap_or(path);
        let wall = row
            .last_end
            .saturating_sub(row.first_start.unwrap_or_default());
        let start = row.first_start.unwrap_or_default().saturating_sub(origin);
        #[allow(clippy::cast_precision_loss)]
        let moved = if row.bytes == 0 {
            String::new()
        } else {
            let mb = row.bytes as f64 / 1e6;
            let gbs = row.bytes as f64 / row.sum.as_secs_f64().max(1e-9) / 1e9;
            format!("{mb:.1} ({gbs:.1})")
        };
        let indented = format!("{}{name}", "  ".repeat(depth));
        let _ = writeln!(
            out,
            "  {:>8.1} {:>9.1} {:>9.1} {:>6}  {:<44} {:>10}  {}",
            ms(start),
            ms(wall),
            ms(row.sum),
            row.count,
            indented,
            moved,
            row.threads.join(",")
        );
    }
    out
}

/// One row of a printed table: the phase (without its indentation) and the threads that ran it.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhaseRow {
    /// The name of the phase (the last name of its path).
    pub phase: String,
    /// The names of the threads that ran spans of it.
    pub threads: Vec<String>,
}

/// The rows of the tables that profiled loads printed (`CHIME_CANDLE_LOAD_PROFILE`), read back from
/// their text: tests that pin what an engine's load does (reads on the threads of the loader, the
/// bounds of the norm check, no fusion left to the layers) run the load in a child process and read
/// the table from its stderr. The lines that are not a row (the title, the header) are skipped.
#[doc(hidden)]
#[must_use]
pub fn parse_tables(text: &str) -> Vec<PhaseRow> {
    text.lines()
        .filter_map(|line| {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            // start ms, wall ms, sum ms, n, then the phase (and the bytes, which a row may have),
            // and the threads last
            let numbers = tokens.iter().take(3).all(|t| t.parse::<f64>().is_ok());
            if tokens.len() < 6 || !numbers || tokens[3].parse::<usize>().is_err() {
                return None;
            }
            Some(PhaseRow {
                phase: tokens[4].to_string(),
                threads: tokens[tokens.len() - 1]
                    .split(',')
                    .map(str::to_string)
                    .collect(),
            })
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// The rows that `parse_tables` reads are the rows that `report` wrote: phases at every depth,
    /// with and without bytes, on one thread and on several.
    #[test]
    fn a_printed_table_is_read_back_row_by_row() {
        let at = |path: &str, thread: &str, bytes: u64| Record {
            path: path.to_string(),
            thread: thread.to_string(),
            start: Duration::from_millis(1),
            elapsed: Duration::from_millis(2),
            bytes,
        };
        let records = vec![
            at("voice load", "main", 0),
            at("voice load/weights", "main", 0),
            at("voice load/weights/read", "chime-candle-load-1", 1_000_000),
            at("voice load/weights/read", "chime-candle-load-2", 1_000_000),
            at("voice load/weights/read", "main", 1_000_000),
            at("voice load/weights/bounds", "main", 0),
        ];
        let rows = parse_tables(&report("voice load", &records));
        let row = |phase: &str| rows.iter().find(|r| r.phase == phase).unwrap();
        assert_eq!(rows.len(), 4, "{rows:?}");
        assert_eq!(
            row("voice").threads,
            ["main"],
            "(the title is no row: `load`)"
        );
        let mut read = row("read").threads.clone();
        read.sort();
        assert_eq!(read, ["chime-candle-load-1", "chime-candle-load-2", "main"]);
        assert_eq!(row("bounds").threads, ["main"]);
        assert!(rows.iter().all(|r| r.phase != "weights/read"));
    }

    /// The profile is process-wide state: these tests run one after the other.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// The records of the threads that a test made: the other tests of the process (the loader's)
    /// record spans too while the profile is on, and `take` takes theirs with it.
    fn records_of(threads: &[&str]) -> Vec<Record> {
        take()
            .into_iter()
            .filter(|r| threads.contains(&r.thread.as_str()))
            .collect()
    }

    fn current_thread() -> String {
        let thread = std::thread::current();
        thread
            .name()
            .map_or_else(|| format!("{:?}", thread.id()), str::to_string)
    }

    #[test]
    fn spans_nest_sum_and_report_in_order() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        enable(true);
        let _ = take();
        {
            let _outer = span("outer");
            for _ in 0..3 {
                let mut inner = span("inner");
                inner.add_bytes(1_000_000);
                std::thread::sleep(Duration::from_millis(2));
            }
            let _other = span("other");
        }
        let taken = records_of(&[&current_thread()]);
        let paths: Vec<&str> = taken.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "outer/inner",
                "outer/inner",
                "outer/inner",
                "outer/other",
                "outer"
            ]
        );
        let text = report("outer", &taken);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("outer: "), "{text}");
        // outer, then inner (3 spans, 3 MB), then other, with the nesting shown by the indent
        let find = |needle: &str| lines.iter().position(|l| l.contains(needle)).unwrap();
        assert!(
            find("outer ") < find("inner") && find("inner") < find("other"),
            "{text}"
        );
        let inner = lines[find("inner")];
        assert!(
            inner.contains("   3  "),
            "three spans of the same path are one row: {inner}"
        );
        assert!(inner.contains("3.0 ("), "bytes are summed: {inner}");
        enable(false);
    }

    #[test]
    fn a_worker_thread_attaches_under_the_context_of_its_parent() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        enable(true);
        let _ = take();
        {
            let _outer = span("load");
            let context = Context::current();
            std::thread::Builder::new()
                .name("worker".into())
                .spawn(move || {
                    let _entered = context.enter();
                    let _s = span("read");
                })
                .unwrap()
                .join()
                .unwrap();
        }
        let taken = records_of(&["worker"]);
        let read = taken.iter().find(|r| r.path.ends_with("read")).unwrap();
        assert_eq!(read.path, "load/read");
        assert_eq!(read.thread, "worker");
        enable(false);
    }

    #[test]
    fn nothing_is_recorded_when_the_profile_is_off() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        enable(false);
        let _ = take();
        {
            let _s = span("quiet");
            let _c = scope("quiet load");
        }
        assert!(records_of(&[&current_thread()]).is_empty());
        assert_eq!(Context::current().path, "");
    }
}
