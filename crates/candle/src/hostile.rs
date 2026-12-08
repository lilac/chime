//! Test support for the tests of hostile inputs (hidden from the documentation, not part of the API
//! of the kit): runs ONE test of the current test binary in a child process and watches its time
//! and its resident memory.
//!
//! A hostile file is an `Err`: never a hang, never unbounded memory. A test of that contract fails
//! when the code under test is wrong, and the way it fails must not be the very thing it guards
//! against (a loop that allocates 2 GB a second for as long as the test process lives has taken
//! more than one machine down). So the test that asks is a parent, which starts the test binary
//! again on a second test, the child, whose body does the hostile work, and kills it when it holds
//! more memory than its cap or runs longer than its limit; the parent then judges what [`Watched`]
//! says.
//!
//! ```ignore
//! #[test]
//! fn a_hostile_count_is_an_error_at_once() {                    // the parent
//!     let run = hostile::run_test("child_loads_with_a_hostile_count", &[(CHILD, "1e9")],
//!         Limits { rss_mib: 512, time: Duration::from_secs(20) });
//!     assert!(run.passed(), "{run}");
//! }
//!
//! #[test]
//! fn child_loads_with_a_hostile_count() {                       // the child
//!     let Some(count) = hostile::child_value(CHILD) else { return };   // not asked for: nothing
//!     /* load with the count, assert that it is an error */
//! }
//! ```
//!
//! The memory is read with `ps -o rss=` (macOS and Linux), every few milliseconds: a loop that
//! allocates fast enough to pass the cap between two reads is far beyond the cap by the time it
//! is killed, which is still a failure and still bounded. Where `ps` does not run, the memory is
//! not watched ([`Watched::peak_rss_kib`] is `None`) and the time limit still is.

use std::{
    fmt,
    fs::{self, File},
    path::PathBuf,
    process::{Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

/// How long the parent sleeps between two looks at the child.
const POLL: Duration = Duration::from_millis(5);

/// What a child may use before the parent kills it.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// The resident memory, in MiB (the test binary itself starts with a few tens).
    pub rss_mib: u64,
    /// The wall time.
    pub time: Duration,
}

/// Why the parent killed the child.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Killed {
    /// The resident memory passed [`Limits::rss_mib`] (the value read, in KiB).
    Memory(u64),
    /// The child ran longer than [`Limits::time`].
    Time,
}

/// What became of the child.
#[derive(Debug)]
pub struct Watched {
    /// The test (the name given to [`run_test`]).
    pub test: String,
    /// The child exited with status 0 (its test passed).
    pub exited_ok: bool,
    /// Set when the parent had to kill it.
    pub killed: Option<Killed>,
    /// The largest resident memory that a look at the child read, in KiB (`None` without `ps`).
    pub peak_rss_kib: Option<u64>,
    /// How long it ran.
    pub elapsed: Duration,
    /// What it printed to stderr (the report of the test harness, the message of a panic).
    pub stderr: String,
}

impl Watched {
    /// Whether the child's test passed without being killed.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.exited_ok && self.killed.is_none()
    }
}

impl fmt::Display for Watched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "child test `{}`: {} after {:.2} s, peak resident memory {}",
            self.test,
            match self.killed {
                Some(Killed::Memory(kib)) => format!("KILLED at {} MiB", kib / 1024),
                Some(Killed::Time) => "KILLED for running too long".to_string(),
                None if self.exited_ok => "passed".to_string(),
                None => "FAILED".to_string(),
            },
            self.elapsed.as_secs_f64(),
            self.peak_rss_kib.map_or_else(
                || "not measured".to_string(),
                |k| format!("{} MiB", k / 1024)
            ),
        )?;
        if !self.passed() {
            write!(f, "\n--- stderr of the child ---\n{}", self.stderr)?;
        }
        Ok(())
    }
}

/// The resident memory of process `pid` in KiB (`ps -o rss=`), `None` where `ps` cannot say.
fn rss_kib(pid: u32) -> Option<u64> {
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Starts the current test binary again on the test `test` (an exact name, as the harness lists
/// it) with the environment `env`, and watches it until it ends or passes `limits`.
///
/// # Panics
///
/// When the binary cannot be started: a test that cannot run its child has proven nothing.
#[must_use]
pub fn run_test(test: &str, env: &[(&str, &str)], limits: Limits) -> Watched {
    let env: Vec<(&str, Option<&str>)> = env.iter().map(|&(k, v)| (k, Some(v))).collect();
    run_test_env(test, &env, limits)
}

/// Like [`run_test`] with an environment that can also take variables away: `Some(value)` sets
/// one, `None` removes it from the environment that the child inherits from this process (for a
/// test about what happens when a variable is **not set**, whatever the run that started the
/// parent had in its environment).
///
/// # Panics
///
/// When the binary cannot be started: a test that cannot run its child has proven nothing.
#[must_use]
#[allow(clippy::expect_used)]
pub fn run_test_env(test: &str, env: &[(&str, Option<&str>)], limits: Limits) -> Watched {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let log: PathBuf = std::env::temp_dir().join(format!(
        "chime-hostile-{}-{}.log",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let stderr = File::create(&log).expect("the log of the child");
    let mut command = Command::new(std::env::current_exe().expect("the path of the test binary"));
    command
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env("RUST_BACKTRACE", "0")
        .stdout(Stdio::null())
        .stderr(stderr);
    for &(name, value) in env {
        match value {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
    }
    let mut child = command.spawn().expect("the test binary starts again");
    let (started, pid) = (Instant::now(), child.id());
    let (mut peak, mut killed, mut exited_ok) = (None::<u64>, None, false);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exited_ok = status.success();
                break;
            }
            Ok(None) => {}
            Err(_) => break,
        }
        if let Some(kib) = rss_kib(pid) {
            peak = Some(peak.map_or(kib, |p| p.max(kib)));
            if kib > limits.rss_mib * 1024 {
                killed = Some(Killed::Memory(kib));
            }
        }
        if killed.is_none() && started.elapsed() > limits.time {
            killed = Some(Killed::Time);
        }
        if killed.is_some() {
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        std::thread::sleep(POLL);
    }
    let elapsed = started.elapsed();
    let stderr = fs::read_to_string(&log).unwrap_or_default();
    let _ = fs::remove_file(&log);
    Watched {
        test: test.to_string(),
        exited_ok,
        killed,
        peak_rss_kib: peak,
        elapsed,
        stderr,
    }
}

/// The value of the environment variable `var` that the parent set for this child: `None` in the
/// normal run of the test binary, where a child test has nothing to do.
#[must_use]
pub fn child_value(var: &str) -> Option<String> {
    std::env::var(var).ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// What the child of the tests below is told to do.
    const CHILD: &str = "CHIME_HOSTILE_SELFTEST";

    /// The child of the tests below: does what its environment says (nothing at all in the normal
    /// run of the test binary).
    #[test]
    fn child_does_what_it_is_told() {
        let Some(what) = child_value(CHILD) else {
            return;
        };
        match what.as_str() {
            "ok" => {}
            "fail" => panic!("the child fails on purpose"),
            "sleep" => std::thread::sleep(Duration::from_secs(120)),
            "allocate" => {
                // 32 MiB every 40 ms with every page touched (0.8 GB a second), held until the
                // parent has seen enough. The child stops at 1 GiB whatever happens to the parent
                // (a parent that is not scheduled for a while must not see a test that eats the
                // machine), and waits for the kill.
                let mut held: Vec<Vec<u8>> = Vec::new();
                while held.len() < 32 {
                    held.push(vec![1_u8; 32 << 20]);
                    std::thread::sleep(Duration::from_millis(40));
                }
                std::thread::sleep(Duration::from_secs(120));
            }
            other => panic!("unknown instruction {other}"),
        }
    }

    fn run(what: &str, rss_mib: u64, time: Duration) -> Watched {
        run_test(
            "hostile::tests::child_does_what_it_is_told",
            &[(CHILD, what)],
            Limits { rss_mib, time },
        )
    }

    #[test]
    fn a_child_that_passes_is_reported_as_passed() {
        let run = run("ok", 4096, Duration::from_secs(60));
        assert!(run.passed(), "{run}");
        assert!(run.elapsed < Duration::from_secs(60), "{run}");
    }

    #[test]
    fn a_child_that_fails_is_reported_as_failed_with_what_it_said() {
        let run = run("fail", 4096, Duration::from_secs(60));
        assert!(!run.passed() && run.killed.is_none(), "{run}");
        assert!(run.stderr.contains("the child fails on purpose"), "{run}");
    }

    /// A child that allocates fast is killed once it is past the cap, long before the machine
    /// feels it: the cap is what keeps a test of a runaway allocation safe (this child would stop
    /// at 1 GiB by itself, a runaway one would not).
    #[test]
    fn a_child_that_allocates_fast_is_killed_at_the_cap() {
        let run = run("allocate", 256, Duration::from_secs(60));
        if run.peak_rss_kib.is_none() {
            eprintln!("SKIP: no `ps` to read the memory of a child with");
            return;
        }
        assert!(
            matches!(run.killed, Some(Killed::Memory(kib)) if kib > 256 * 1024),
            "{run}"
        );
        assert!(!run.passed(), "{run}");
        // (what it holds at most is the 1 GiB that it stops at, and a baseline of tens of MiB)
        assert!(run.peak_rss_kib.unwrap() < 1536 * 1024, "{run}");
    }

    #[test]
    fn a_child_that_runs_too_long_is_killed_at_the_limit() {
        let run = run("sleep", 4096, Duration::from_secs(1));
        assert_eq!(run.killed, Some(Killed::Time), "{run}");
        assert!(run.elapsed < Duration::from_secs(30), "{run}");
    }
}
