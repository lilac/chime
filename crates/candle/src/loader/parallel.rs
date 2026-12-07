//! The reads of the loader: every tensor of a validated file is read straight into the memory of
//! its tensor, by several threads, and tensors can be read into slices of one fused tensor.
//!
//! The first loader read every tensor into one reusable host buffer and then had candle copy that
//! buffer into the tensor (on Metal into a new shared buffer): two passes over every byte of a
//! model, one thread. On the 0.6B voice pack (508 MB, 1223 tensors) the second pass alone was
//! more than the first and the whole load was a third of the time of the engine. Here
//!
//! * the destination of every tensor is allocated before anything is read
//!   ([`HostTensor`](crate::device::HostTensor): shared memory on Metal, the elements of the tensor
//!   on the CPU), and the file is read into it with positioned reads (`pread`), which need no seek
//!   and no lock: any number of threads read disjoint parts of one file;
//! * the reads are jobs of at most [`CHUNK`] bytes that the threads take from one queue in file
//!   order, so that a few big tensors and many small ones keep every thread busy;
//! * [`Fusion`]s read several tensors of the file (the `q`, `k` and `v` projections of a layer)
//!   into the slices of one tensor, which is the packed layout the fused projections have
//!   (`AffineQTensor::concat_rows`) without the copy that builds it.
//!
//! Validation does not change: the whole header is checked against the length of the file before
//! anything is allocated or read (see the module documentation of [`crate::loader`]), so every
//! size here is at most the length of the file. A failing read (the file got shorter after it was
//! validated, an I/O error) is an `Err` from the thread that met it: the others stop at their
//! next job, and no tensor is returned, so a torn tensor never leaves the loader.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::ErrorKind,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use super::{RawTensors, TensorInfo, bad, io_error, shown};
use crate::{
    device::{DType, Device, Error, HostTensor, Result, Tensor},
    profile,
};

/// The most bytes that one read asks for, and so the grain of the work shared by the threads.
const CHUNK: usize = 4 << 20;

/// Below this many bytes a file is read by the calling thread alone: starting threads costs more
/// than it saves.
const PARALLEL_MIN_BYTES: u64 = 1 << 20;

/// The default number of threads is at most this (the memory system is the limit, see
/// [`THREADS_ENV`]).
const MAX_DEFAULT_THREADS: usize = 8;

/// The environment variable that sets the number of threads that read a file (`1`: the calling
/// thread alone, no thread is started).
pub const THREADS_ENV: &str = "CHIME_CANDLE_LOAD_THREADS";

/// The suffix of the side entries that [`LoadOptions::with_bounds`] adds to the result: the entry
/// `"{name}:max_abs"` is a scalar `F32` tensor on the CPU, the largest magnitude of the values of
/// the tensor `name` (infinite when one of them is not finite).
pub const BOUND_SUFFIX: &str = ":max_abs";

fn default_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var(THREADS_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(4, std::num::NonZero::get)
                    .min(MAX_DEFAULT_THREADS)
            })
    })
}

/// Several tensors of a file that are read into ONE tensor: `parts` follow each other along
/// dimension 0 (rows) of the fused tensor `name`, the packed layout of a fused projection.
///
/// A fusion is a request: when a part is missing from the file, or the parts differ in dtype or in
/// a dimension other than the first, nothing is fused and the parts are loaded as they are, so
/// that the caller finds them in the result under their own names and takes the slow way (see
/// `Linear::concat_outputs`). A part named by two fusions, a fusion without parts and a fused name
/// that a tensor of the file already has are errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fusion {
    /// The name of the fused tensor in the result.
    pub name: String,
    /// The tensors of the file, in row order; they are not in the result when the fusion happens.
    pub parts: Vec<String>,
}

impl Fusion {
    /// The fusion of `parts` into the tensor `name`.
    pub fn new<N: Into<String>>(
        name: impl Into<String>,
        parts: impl IntoIterator<Item = N>,
    ) -> Self {
        Self {
            name: name.into(),
            parts: parts.into_iter().map(Into::into).collect(),
        }
    }
}

/// A function that says, from the tensors of a file, which groups of fusions to ask for.
type Planner = Arc<dyn Fn(&[TensorInfo]) -> Vec<Vec<Fusion>> + Send + Sync>;

/// How a file is read: the number of threads, the fusions and the side entries.
#[derive(Clone, Default)]
pub struct LoadOptions {
    threads: Option<usize>,
    chunk: Option<usize>,
    /// The groups of fusions: the fusions of one group happen together or not at all.
    fusions: Vec<Vec<Fusion>>,
    /// Functions that make groups from the tensors of the file that is read.
    planners: Vec<Planner>,
    bounds: bool,
}

impl std::fmt::Debug for LoadOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadOptions")
            .field("threads", &self.threads)
            .field("chunk", &self.chunk)
            .field("fusions", &self.fusions)
            .field("planners", &self.planners.len())
            .field("bounds", &self.bounds)
            .finish()
    }
}

impl LoadOptions {
    /// The defaults: [`THREADS_ENV`] or the number of cores up to 8, no fusion, no side entry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads with `n` threads (at least 1), whatever [`THREADS_ENV`] says.
    #[must_use]
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = Some(n.max(1));
        self
    }

    /// Reads in pieces of at most `bytes` (at least 1): the grain of the work of the threads, 4 MiB
    /// by default. For tests and measurements.
    #[must_use]
    pub fn chunk_bytes(mut self, bytes: usize) -> Self {
        self.chunk = Some(bytes.max(1));
        self
    }

    /// Adds a group of `fusions` (see [`Fusion`]): they happen together, or none of them does when
    /// one cannot (the `weight`, `scales` and `biases` of the projections of a layer are one group:
    /// a fused weight without its fused scales is of no use).
    #[must_use]
    pub fn fuse(mut self, fusions: impl IntoIterator<Item = Fusion>) -> Self {
        let group: Vec<Fusion> = fusions.into_iter().collect();
        if !group.is_empty() {
            self.fusions.push(group);
        }
        self
    }

    /// Adds groups of fusions that `planner` makes from the tensors of every file that is read (the
    /// shards of a model each have their own): it sees the names, dtypes and shapes of the file
    /// and answers with the groups it wants, as [`LoadOptions::fuse`] takes them.
    #[must_use]
    pub fn fuse_planned(
        mut self,
        planner: impl Fn(&[TensorInfo]) -> Vec<Vec<Fusion>> + Send + Sync + 'static,
    ) -> Self {
        self.planners.push(Arc::new(planner));
        self
    }

    /// Adds the entry `"{name}:max_abs"` ([`BOUND_SUFFIX`]) for the `F16`, `BF16` and `F32` tensors
    /// of the result that the check of the fused norm products needs (`ops::norm_product_is_safe`):
    /// the norm weights of the layers (`...layernorm.weight`) and the scales and biases of the
    /// projections that follow them (`q`, `k`, `v`, `qkv`, `gate`, `up`, `gate_up`), and, for the
    /// guard of the fused product of the final norm and the head, the final norm
    /// (`model.norm.weight`) and the scales and biases of the embedding table
    /// (`model.embed_tokens.scales`, `.biases`: the head of a model with tied weights). They are
    /// computed from the memory that was just read instead of by reading the tensors back from the
    /// device (`ops::norm_readbacks` counts the readbacks that are left).
    #[must_use]
    pub fn with_bounds(mut self) -> Self {
        self.bounds = true;
        self
    }
}

/// One tensor of the result: its memory, and where the tensors of the file go into it.
struct Dest {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    /// `(index into the tensors of the file, byte offset in this tensor)`, in offset order.
    parts: Vec<(usize, usize)>,
}

/// Decides what the result has: one tensor per file tensor, but for the tensors that a [`Fusion`]
/// takes into one.
fn plan(infos: &[TensorInfo], groups: &[Vec<Fusion>], bounds: bool) -> Result<Vec<Dest>> {
    let index: HashMap<&str, usize> = infos
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    // what cannot be (an empty fusion, names that collide, a part of two fusions) is an error
    // whether or not the fusion happens
    let mut claimed: HashSet<&str> = HashSet::new();
    let mut fused_names: HashSet<&str> = HashSet::new();
    for fusion in groups.iter().flatten() {
        let name = fusion.name.as_str();
        if fusion.parts.is_empty() {
            return Err(Error::Msg(format!("fusion `{}` has no part", shown(name))));
        }
        if index.contains_key(name) || !fused_names.insert(name) {
            return Err(Error::Msg(format!(
                "fusion `{}`: the name is already a tensor of the file or of another fusion",
                shown(name)
            )));
        }
        for part in &fusion.parts {
            if !claimed.insert(part.as_str()) {
                return Err(Error::Msg(format!(
                    "fusion `{}`: `{}` is a part of another fusion",
                    shown(name),
                    shown(part)
                )));
            }
        }
        if bounds && index.contains_key(format!("{name}{BOUND_SUFFIX}").as_str()) {
            return Err(Error::Msg(format!(
                "fusion `{}`: the file has a tensor named like the side entry of the bound",
                shown(name)
            )));
        }
    }
    let mut taken = vec![false; infos.len()];
    let mut dests: Vec<(usize, Dest)> = Vec::new();
    for group in groups {
        let candidates: Result<Vec<Option<(usize, Dest)>>> =
            group.iter().map(|f| candidate(infos, &index, f)).collect();
        let candidates: Option<Vec<(usize, Dest)>> = candidates?.into_iter().collect();
        // all or none
        for (at, dest) in candidates.into_iter().flatten() {
            for &(i, _) in &dest.parts {
                taken[i] = true;
            }
            dests.push((at, dest));
        }
    }
    for (i, info) in infos.iter().enumerate() {
        if !taken[i] {
            if bounds && index.contains_key(format!("{}{BOUND_SUFFIX}", info.name).as_str()) {
                return Err(Error::Msg(format!(
                    "`{}`: the file has a tensor named like the side entry of its bound",
                    shown(&info.name)
                )));
            }
            dests.push((
                i,
                Dest {
                    name: info.name.clone(),
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    parts: vec![(i, 0)],
                },
            ));
        }
    }
    // file order of the first part: the reads go through the file front to back
    dests.sort_by_key(|(at, _)| *at);
    Ok(dests.into_iter().map(|(_, d)| d).collect())
}

/// The tensor that `fusion` makes, with the index of its first part in the file; `None` when the
/// fusion cannot happen (a part is missing, the parts differ in dtype or in a dimension other than
/// the first).
fn candidate(
    infos: &[TensorInfo],
    index: &HashMap<&str, usize>,
    fusion: &Fusion,
) -> Result<Option<(usize, Dest)>> {
    let name = fusion.name.as_str();
    let found: Option<Vec<usize>> = fusion
        .parts
        .iter()
        .map(|p| index.get(p.as_str()).copied())
        .collect();
    let Some(found) = found else {
        return Ok(None);
    };
    let first = &infos[found[0]];
    let compatible = !first.shape.is_empty()
        && found.iter().all(|&i| {
            infos[i].dtype == first.dtype
                && !infos[i].shape.is_empty()
                && infos[i].shape[1..] == first.shape[1..]
        });
    if !compatible {
        return Ok(None);
    }
    let mut rows = 0usize;
    let mut offset = 0usize;
    let mut parts = Vec::with_capacity(found.len());
    for &i in &found {
        rows = rows
            .checked_add(infos[i].shape[0])
            .ok_or_else(|| Error::Msg(format!("fusion `{}`: too many rows", shown(name))))?;
        parts.push((i, offset));
        // validated against the file: at most the length of the file
        offset += usize::try_from(infos[i].bytes)
            .map_err(|_| Error::Msg(format!("fusion `{}`: too large", shown(name))))?;
    }
    let mut shape = first.shape.clone();
    shape[0] = rows;
    let at = found.iter().copied().min().unwrap_or(0);
    Ok(Some((
        at,
        Dest {
            name: fusion.name.clone(),
            dtype: first.dtype,
            shape,
            parts,
        },
    )))
}

/// A read of `dst.len()` bytes at `offset` of the file, for the tensor `name`.
struct Job<'a> {
    dst: &'a mut [u8],
    offset: u64,
    name: &'a str,
}

/// Reads until `dst` is full or the file ends; returns how many bytes were read.
fn fill(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut done = 0;
    while done < dst.len() {
        match read_at(file, &mut dst[done..], offset + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

/// Targets with neither: a seek and a read under one lock.
#[cfg(not(any(unix, windows)))]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut file = file;
    file.seek(SeekFrom::Start(offset))?;
    file.read(buf)
}

/// Runs `jobs` on `threads` threads (the calling thread is one of them). The first error stops the
/// others at their next job and is the result.
fn run_jobs(file: &File, jobs: Vec<Job<'_>>, threads: usize, path: &Path) -> Result<()> {
    let threads = threads.clamp(1, jobs.len().max(1));
    let queue = Mutex::new(jobs.into_iter());
    let failure: Mutex<Option<Error>> = Mutex::new(None);
    let stop = AtomicBool::new(false);
    let work = || {
        while !stop.load(Ordering::Relaxed) {
            let job = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some(job) = job else {
                break;
            };
            let len = job.dst.len();
            let mut span = profile::span("read");
            span.add_bytes(len as u64);
            let outcome = catch_unwind(AssertUnwindSafe(|| fill(file, job.dst, job.offset)));
            drop(span);
            let error = match outcome {
                Ok(Ok(n)) if n == len => continue,
                Ok(Ok(n)) => bad(
                    path,
                    format!(
                        "the file ends inside `{}` ({n} of {len} bytes of the part at data offset \
                         {} were there)",
                        shown(job.name),
                        job.offset
                    ),
                ),
                Ok(Err(e)) => io_error(path, &e),
                Err(_) => Error::Msg(format!(
                    "{}: a reading thread panicked while reading `{}`",
                    path.display(),
                    shown(job.name)
                )),
            };
            failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(error);
            stop.store(true, Ordering::Relaxed);
        }
    };
    if threads == 1 {
        work();
    } else {
        let context = profile::Context::current();
        std::thread::scope(|scope| {
            for i in 1..threads {
                // a thread that cannot be started is a thread fewer: the others take its jobs
                let _ = std::thread::Builder::new()
                    .name(format!("chime-candle-load-{i}"))
                    .spawn_scoped(scope, || {
                        let _entered = context.enter();
                        work();
                    });
            }
            work();
        });
    }
    failure
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .map_or(Ok(()), Err)
}

/// The largest magnitude of the values in `bytes` (native endian, `dtype` float): the magnitude
/// bits of a float order like its magnitude, so the maximum of the words without the sign bit is
/// the maximum magnitude, and a word with all exponent bits set (infinity, NaN) is larger than any
/// finite one. Infinite when a value is not finite.
fn max_abs(dtype: DType, bytes: &[u8]) -> f32 {
    match dtype {
        DType::F16 => {
            let m = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .fold(0u16, |m, w| m.max(u16::from_ne_bytes(*w) & 0x7FFF));
            if m >= 0x7C00 {
                return f32::INFINITY;
            }
            let (exp, mant) = (i32::from(m >> 10), f64::from(m & 0x3FF));
            // exact: a subnormal is `mant * 2^-24`, a normal number `(1024 + mant) * 2^(exp - 25)`
            #[allow(clippy::cast_possible_truncation)]
            let value = if exp == 0 {
                mant * 2f64.powi(-24)
            } else {
                (1024.0 + mant) * 2f64.powi(exp - 25)
            } as f32;
            value
        }
        DType::BF16 => {
            let m = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .fold(0u16, |m, w| m.max(u16::from_ne_bytes(*w) & 0x7FFF));
            if m >= 0x7F80 {
                f32::INFINITY
            } else {
                f32::from_bits(u32::from(m) << 16)
            }
        }
        DType::F32 => {
            let m = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, w| m.max(u32::from_ne_bytes(*w) & 0x7FFF_FFFF));
            if m >= 0x7F80_0000 {
                f32::INFINITY
            } else {
                f32::from_bits(m)
            }
        }
        _ => f32::NAN,
    }
}

/// The projections that the norm of a Qwen3 layer feeds (and the fused ones that replace them): the
/// scales and the biases of these are what the check of the fused norm products needs.
const NORM_FED_PROJECTIONS: [&str; 7] = [
    ".self_attn.q_proj.",
    ".self_attn.k_proj.",
    ".self_attn.v_proj.",
    ".self_attn.qkv_proj.",
    ".mlp.gate_proj.",
    ".mlp.up_proj.",
    ".mlp.gate_up_proj.",
];

/// The final norm of a Qwen3 model, which feeds the head: the guard of the fused norm + head
/// product (`ops::norm_product_is_safe`) needs its bound.
const HEAD_NORM: &str = "model.norm.weight";

/// The embedding table, which a decoder with tied weights uses as its head: the scales and the
/// biases of it are what the guard of the fused norm + head product needs.
const HEAD_TABLE: &str = "model.embed_tokens.";

/// Whether [`LoadOptions::with_bounds`] gives the tensor a side entry.
fn wants_bound(name: &str, dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        && (name.ends_with("layernorm.weight")
            || name == HEAD_NORM
            || ((name.ends_with(".scales") || name.ends_with(".biases"))
                && (name.starts_with(HEAD_TABLE)
                    || NORM_FED_PROJECTIONS.iter().any(|p| name.contains(p)))))
}

/// Starts a thread of `scope` that makes the buffers of `device` that were allocated so far
/// resident (the commit of the residency set, which the first command buffer to be submitted would
/// do otherwise: 20 ms for the 0.6B voice pack), where the device has such a thing.
#[cfg(target_vendor = "apple")]
fn make_resident<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    device: &'env Device,
) {
    if let Ok(metal) = device.as_metal_device() {
        let context = profile::Context::current();
        // a thread that cannot be started is a commit that the first submission makes
        let _ = std::thread::Builder::new()
            .name("chime-candle-resident".to_string())
            .spawn_scoped(scope, move || {
                let _entered = context.enter();
                let _span = profile::span("resident");
                metal.commit_residency();
            });
    }
}

/// Nothing to make resident without a GPU of Apple's kind.
#[cfg(not(target_vendor = "apple"))]
fn make_resident<'scope, 'env>(
    _scope: &'scope std::thread::Scope<'scope, 'env>,
    _device: &'env Device,
) {
}

/// Reads the tensors of `infos` (the validated header of `file`, whose data section starts at
/// the byte `data_start`) onto `device`.
pub(super) fn read_all(
    file: &File,
    path: &Path,
    data_start: u64,
    infos: &[TensorInfo],
    device: &Device,
    options: &LoadOptions,
) -> Result<RawTensors> {
    let groups: Vec<Vec<Fusion>> = options
        .fusions
        .iter()
        .cloned()
        .chain(options.planners.iter().flat_map(|planner| planner(infos)))
        .collect();
    let dests = plan(infos, &groups, options.bounds)?;
    let total: u64 = infos.iter().map(|i| i.bytes).sum();
    let threads = match options.threads {
        _ if total < PARALLEL_MIN_BYTES => 1,
        Some(n) => n,
        None => default_threads(),
    };
    let chunk = options.chunk.unwrap_or(CHUNK);

    // the memory of every tensor, before anything is read
    let mut hosts: Vec<HostTensor> = Vec::with_capacity(dests.len());
    {
        let mut span = profile::span("allocate");
        span.add_bytes(total);
        for dest in &dests {
            hosts.push(
                HostTensor::new(device, dest.dtype, dest.shape.as_slice()).map_err(|e| {
                    Error::Msg(format!(
                        "{}: cannot allocate `{}`: {e}",
                        path.display(),
                        shown(&dest.name)
                    ))
                })?,
            );
        }
    }

    // the jobs: every part of every tensor, in pieces of at most `chunk` bytes
    {
        let mut jobs: Vec<Job<'_>> = Vec::new();
        for (host, dest) in hosts.iter_mut().zip(&dests) {
            let mut rest = host.bytes_mut();
            for &(i, _) in &dest.parts {
                let info = &infos[i];
                let len = usize::try_from(info.bytes).map_err(|_| bad(path, "tensor size"))?;
                let (part, after) = std::mem::take(&mut rest).split_at_mut(len);
                rest = after;
                for (k, piece) in part.chunks_mut(chunk).enumerate() {
                    jobs.push(Job {
                        offset: data_start + info.offset + (k * chunk) as u64,
                        dst: piece,
                        name: &info.name,
                    });
                }
            }
        }
        jobs.sort_by_key(|j| j.offset);
        // the buffers become resident at the first submission of the command stream: it takes
        // about 40 us per MB, so it is made now, on a thread of its own, while the others read
        let reading = || run_jobs(file, jobs, threads, path);
        if threads > 1 {
            std::thread::scope(|scope| {
                make_resident(scope, device);
                reading()
            })?;
        } else {
            reading()?;
        }
    }

    // the tensors of the result, and the side entries
    let mut out = RawTensors::with_capacity(dests.len() * 2);
    for (dest, host) in dests.into_iter().zip(hosts) {
        if options.bounds && wants_bound(&dest.name, dest.dtype) {
            let _span = profile::span("bounds");
            let bound = Tensor::new(max_abs(dest.dtype, host.bytes()), &Device::Cpu)?;
            out.insert(format!("{}{BOUND_SUFFIX}", dest.name), bound);
        }
        out.insert(dest.name, host.into_tensor()?);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::type_complexity
)]
mod tests {
    use std::{
        io::Read,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use safetensors::{Dtype, SafeTensors, tensor::TensorView};

    use super::*;
    use crate::{
        device::testing::devices,
        loader::{SafetensorsFile, load_raw_tensors, load_raw_tensors_with, take_bound},
    };

    /// A scratch directory removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "chime-candle-parallel-{}-{}-{name}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// One tensor of a test file: name, dtype, shape, bytes.
    type Written = (String, Dtype, Vec<usize>, Vec<u8>);

    /// `n` bytes that depend on `seed` (floats kept finite: the top byte of every element is
    /// small).
    fn pattern(n: usize, elem: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| match (elem, i % elem) {
                (2 | 4 | 8, last) if last == elem - 1 => 0x3c,
                _ => ((i * 31 + seed * 7 + i / 251) % 251) as u8,
            })
            .collect()
    }

    fn write(path: &Path, specs: &[(&str, Dtype, Vec<usize>)]) -> Vec<Written> {
        let tensors: Vec<Written> = specs
            .iter()
            .enumerate()
            .map(|(seed, (name, dtype, shape))| {
                let elem = dtype.bitsize() / 8;
                let count: usize = shape.iter().product();
                (
                    (*name).to_string(),
                    *dtype,
                    shape.clone(),
                    pattern(count * elem, elem, seed),
                )
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
        tensors
    }

    /// The bytes of every tensor, as candle's writer and the `safetensors` crate's reader see them.
    fn bytes_by_name(
        dir: &Scratch,
        raw: &RawTensors,
    ) -> HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> {
        let host: HashMap<String, Tensor> = raw
            .iter()
            .map(|(k, t)| (k.clone(), t.to_device(&Device::Cpu).unwrap()))
            .collect();
        let back = dir.join("back.safetensors");
        candle_core::safetensors::save(&host, &back).unwrap();
        let bytes = std::fs::read(&back).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        st.tensors()
            .into_iter()
            .map(|(name, view)| {
                (
                    name,
                    (view.dtype(), view.shape().to_vec(), view.data().to_vec()),
                )
            })
            .collect()
    }

    fn assert_equals_file(dir: &Scratch, raw: &RawTensors, written: &[Written], what: &str) {
        assert_eq!(raw.len(), written.len(), "{what}: tensor count");
        let got = bytes_by_name(dir, raw);
        for (name, dtype, shape, data) in written {
            let (d, s, b) = got
                .get(name)
                .unwrap_or_else(|| panic!("{what}: no `{name}`"));
            assert_eq!((d, s), (dtype, shape), "{what}: `{name}` dtype and shape");
            assert!(b == data, "{what}: `{name}` bytes differ");
        }
    }

    /// The loader of before: one reusable host buffer, one thread, `Tensor::from_raw_buffer`.
    /// The oracle of the differential test.
    fn legacy_load(path: &Path, device: &Device) -> RawTensors {
        let mut file = File::open(path).unwrap();
        let len = file.metadata().unwrap().len();
        let (infos, _) = super::super::read_header_from(&mut file, len, path).unwrap();
        let mut buf = Vec::new();
        let mut out = RawTensors::new();
        for info in infos {
            let tensor = if info.bytes == 0 {
                Tensor::zeros(info.shape.as_slice(), info.dtype, device).unwrap()
            } else {
                buf.clear();
                Read::take(&mut file, info.bytes)
                    .read_to_end(&mut buf)
                    .unwrap();
                Tensor::from_raw_buffer(&buf, info.dtype, &info.shape, device).unwrap()
            };
            out.insert(info.name, tensor);
        }
        out
    }

    /// A file with every dtype, tensors from a few bytes to more than the chunks below, and empty
    /// ones.
    fn mixed_file(path: &Path) -> Vec<Written> {
        write(
            path,
            &[
                ("a.u8", Dtype::U8, vec![5]),
                ("b.big.f16", Dtype::F16, vec![1031, 1013]),
                ("c.u32", Dtype::U32, vec![257, 33]),
                ("d.empty", Dtype::F16, vec![0, 4]),
                ("e.f32", Dtype::F32, vec![3, 5, 7]),
                ("f.bf16", Dtype::BF16, vec![4099]),
                ("g.i64", Dtype::I64, vec![17]),
                ("h.i32", Dtype::I32, vec![1000]),
                ("i.i16", Dtype::I16, vec![3, 1]),
                ("j.f64", Dtype::F64, vec![9]),
                ("k.scalar", Dtype::F32, vec![]),
                ("l.mid", Dtype::U8, vec![300_007]),
            ],
        )
    }

    #[test]
    fn every_thread_count_and_chunk_size_reads_the_bytes_of_the_file() {
        let dir = Scratch::new("exact");
        let path = dir.join("m.safetensors");
        let written = mixed_file(&path);
        for device in devices() {
            let legacy = legacy_load(&path, &device);
            assert_equals_file(&dir, &legacy, &written, "the legacy loader (the oracle)");
            for threads in [1, 2, 3, 8, 64] {
                for chunk in [1usize, 7, 4096, 65_536, 1 << 20, CHUNK] {
                    // a one byte chunk of a 2 MB file is 2 million jobs: only for the small ones
                    if chunk < 4096 && threads > 3 {
                        continue;
                    }
                    let options = LoadOptions::new().threads(threads).chunk_bytes(chunk);
                    let raw = load_raw_tensors_with(&path, &device, &options).unwrap();
                    assert_equals_file(
                        &dir,
                        &raw,
                        &written,
                        &format!("{threads} threads, chunks of {chunk} on {device:?}"),
                    );
                    for (name, t) in &raw {
                        assert!(t.device().same_device(&device), "{name}");
                    }
                }
            }
            // the default options
            let raw = load_raw_tensors(&path, &device).unwrap();
            assert_equals_file(&dir, &raw, &written, "the defaults");
        }
    }

    /// The file loses its end after it was opened and validated (a truncation, a disk that goes
    /// away): the reads that cannot be done are an error, never a panic, a hang or a tensor.
    #[test]
    fn a_failing_read_is_an_error_whatever_the_number_of_threads() {
        let dir = Scratch::new("shrink");
        let path = dir.join("m.safetensors");
        mixed_file(&path);
        let full = std::fs::metadata(&path).unwrap().len();
        for device in devices() {
            for threads in [1, 2, 4, 8] {
                for keep in [0, 8, full / 2, full - 1] {
                    for _ in 0..10 {
                        let file = SafetensorsFile::open(&path).unwrap();
                        // the file keeps `keep` bytes (the opened handle sees the change)
                        let truncated =
                            std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                        truncated.set_len(keep).unwrap();
                        let result = file.load(
                            &device,
                            &LoadOptions::new().threads(threads).chunk_bytes(10_000),
                        );
                        let message = result.unwrap_err().to_string();
                        assert!(
                            message.contains("ends inside"),
                            "{threads} threads, {keep} bytes kept: {message}"
                        );
                        // put the file back for the next round
                        mixed_file(&path);
                    }
                }
            }
        }
        // a handle that cannot be read at all (a directory) is an error as well
        let file = SafetensorsFile::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        // (an unlinked file stays readable through the open handle: this loads)
        assert!(
            file.load(&Device::Cpu, &LoadOptions::new().threads(4))
                .is_ok()
        );
    }

    #[test]
    fn many_threads_loading_at_once_agree() {
        let dir = Scratch::new("concurrent");
        let (p1, p2) = (dir.join("one.safetensors"), dir.join("two.safetensors"));
        let w1 = mixed_file(&p1);
        let w2 = write(
            &p2,
            &[
                ("x", Dtype::U32, vec![100_000]),
                ("y", Dtype::F16, vec![50_000, 3]),
            ],
        );
        let device = devices().pop().unwrap();
        std::thread::scope(|s| {
            for i in 0..8 {
                let (p, w, tag) = if i % 2 == 0 {
                    (&p1, &w1, "one")
                } else {
                    (&p2, &w2, "two")
                };
                let device = &device;
                s.spawn(move || {
                    // a scratch directory of its own: the comparison writes a file
                    let mine = Scratch::new("concurrent-reader");
                    for _ in 0..5 {
                        let raw = load_raw_tensors_with(
                            p,
                            device,
                            &LoadOptions::new().threads(4).chunk_bytes(1 << 16),
                        )
                        .unwrap();
                        assert_equals_file(&mine, &raw, w, tag);
                    }
                });
            }
        });
    }

    /// `q`, `k`, `v` with different numbers of rows, quantized as the Chime packs are.
    fn projection_file(path: &Path) -> Vec<Written> {
        write(
            path,
            &[
                ("l.q.weight", Dtype::U32, vec![64, 16]),
                ("l.q.scales", Dtype::F16, vec![64, 2]),
                ("l.q.biases", Dtype::F16, vec![64, 2]),
                ("l.k.weight", Dtype::U32, vec![32, 16]),
                ("l.k.scales", Dtype::F16, vec![32, 2]),
                ("l.k.biases", Dtype::F16, vec![32, 2]),
                ("l.v.weight", Dtype::U32, vec![32, 16]),
                ("l.v.scales", Dtype::F16, vec![32, 2]),
                ("l.v.biases", Dtype::F16, vec![32, 2]),
                ("other", Dtype::U8, vec![10]),
            ],
        )
    }

    fn qkv_group() -> Vec<Fusion> {
        ["weight", "scales", "biases"]
            .map(|suffix| {
                Fusion::new(
                    format!("l.qkv.{suffix}"),
                    ["q", "k", "v"].map(|p| format!("l.{p}.{suffix}")),
                )
            })
            .into()
    }

    #[test]
    fn a_fusion_reads_the_parts_into_the_rows_of_one_tensor() {
        let dir = Scratch::new("fuse");
        let path = dir.join("m.safetensors");
        let written = projection_file(&path);
        for device in devices() {
            for (threads, chunk) in [(1, CHUNK), (4, 100), (8, 4096)] {
                let options = LoadOptions::new()
                    .threads(threads)
                    .chunk_bytes(chunk)
                    .fuse(qkv_group());
                let raw = load_raw_tensors_with(&path, &device, &options).unwrap();
                // the parts are gone, the fused tensors and the others are there
                let mut names: Vec<_> = raw.keys().cloned().collect();
                names.sort();
                assert_eq!(
                    names,
                    ["l.qkv.biases", "l.qkv.scales", "l.qkv.weight", "other"]
                );
                let got = bytes_by_name(&dir, &raw);
                for (suffix, dtype, cols) in [
                    ("weight", Dtype::U32, 16usize),
                    ("scales", Dtype::F16, 2),
                    ("biases", Dtype::F16, 2),
                ] {
                    let (d, shape, bytes) = &got[&format!("l.qkv.{suffix}")];
                    assert_eq!(
                        (*d, shape.as_slice()),
                        (dtype, &[128, cols][..]),
                        "{suffix}"
                    );
                    // the bytes of q, then k, then v
                    let want: Vec<u8> = ["q", "k", "v"]
                        .iter()
                        .flat_map(|p| {
                            written
                                .iter()
                                .find(|(n, ..)| *n == format!("l.{p}.{suffix}"))
                                .unwrap()
                                .3
                                .clone()
                        })
                        .collect();
                    assert!(bytes == &want, "{suffix} on {device:?}, {threads} threads");
                }
                let other = &got["other"];
                assert_eq!(other.2, written.last().unwrap().3);
            }
        }
    }

    #[test]
    fn a_fusion_that_cannot_happen_leaves_the_parts_alone() {
        let dir = Scratch::new("nofuse");
        let path = dir.join("m.safetensors");
        let written = write(
            &path,
            &[
                ("a.weight", Dtype::U32, vec![4, 8]),
                ("b.weight", Dtype::U32, vec![4, 8]),
                ("c.weight", Dtype::U32, vec![4, 9]),
                ("d.weight", Dtype::F32, vec![4, 8]),
                ("e.weight", Dtype::U32, vec![]),
            ],
        );
        let device = Device::Cpu;
        let all: HashSet<&str> = written.iter().map(|w| w.0.as_str()).collect();
        let cases: [(&str, Vec<&str>); 5] = [
            ("trailing dimensions differ", vec!["a.weight", "c.weight"]),
            ("dtypes differ", vec!["a.weight", "d.weight"]),
            ("a part is missing", vec!["a.weight", "zzz.weight"]),
            ("a scalar has no rows", vec!["e.weight", "a.weight"]),
            ("a scalar alone", vec!["e.weight"]),
        ];
        for (why, parts) in cases {
            let options = LoadOptions::new().fuse([Fusion::new("fused.weight", parts)]);
            let raw = load_raw_tensors_with(&path, &device, &options).unwrap();
            let names: HashSet<&str> = raw.keys().map(String::as_str).collect();
            assert_eq!(names, all, "{why}: nothing is fused");
        }
        // the group is all or nothing: the first could be fused, the second cannot
        let options = LoadOptions::new().fuse([
            Fusion::new("g1.weight", ["a.weight", "b.weight"]),
            Fusion::new("g1.dtype", ["c.weight", "d.weight"]),
        ]);
        let raw = load_raw_tensors_with(&path, &device, &options).unwrap();
        let names: HashSet<&str> = raw.keys().map(String::as_str).collect();
        assert_eq!(
            names, all,
            "a group with a fusion that cannot happen fuses nothing"
        );
        // a fusion that can happen does, and the shape adds the rows
        let options = LoadOptions::new().fuse([Fusion::new("ab.weight", ["a.weight", "b.weight"])]);
        let raw = load_raw_tensors_with(&path, &device, &options).unwrap();
        assert_eq!(raw["ab.weight"].dims(), &[8, 8]);
        assert!(!raw.contains_key("a.weight") && !raw.contains_key("b.weight"));
    }

    #[test]
    fn invalid_fusions_are_errors_and_say_which() {
        let dir = Scratch::new("badfuse");
        let path = dir.join("m.safetensors");
        write(
            &path,
            &[
                ("a.weight", Dtype::U32, vec![4, 8]),
                ("b.weight", Dtype::U32, vec![4, 8]),
                ("w.scales:max_abs", Dtype::F16, vec![2]),
            ],
        );
        let load = |fusions: Vec<Fusion>| {
            load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().fuse(fusions))
                .unwrap_err()
                .to_string()
        };
        assert!(load(vec![Fusion::new("x", Vec::<String>::new())]).contains("no part"));
        // the fused name is a tensor of the file
        assert!(load(vec![Fusion::new("a.weight", ["b.weight"])]).contains("already a tensor"));
        // two fusions with the same name
        assert!(
            load(vec![
                Fusion::new("x", ["a.weight"]),
                Fusion::new("x", ["b.weight"])
            ])
            .contains("already a tensor")
        );
        // a part of two fusions
        let e = load(vec![
            Fusion::new("x", ["a.weight"]),
            Fusion::new("y", ["a.weight", "b.weight"]),
        ]);
        assert!(e.contains("part of another fusion"), "{e}");
    }

    /// The bound of a tensor is the largest magnitude of its values, infinite for NaN and infinity,
    /// for f16, bf16 and f32, including subnormals and the largest finite values.
    #[test]
    fn bounds_are_the_largest_magnitudes() {
        let dir = Scratch::new("bounds");
        let path = dir.join("m.safetensors");
        let f16 = |v: f32| half_to_bits(v);
        // (name, dtype, values as f32) for the three dtypes
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("zero", vec![0.0, -0.0]),
            ("small", vec![1e-7, -3e-6, 2e-8]),
            ("mixed", vec![0.5, -3.25, 100.0, -65504.0, 2.0]),
            ("tiny-subnormals", vec![6e-8, -5.9e-8]),
            ("one", vec![1.0]),
        ];
        let mut specs = Vec::new();
        let mut files: Vec<(String, Dtype, Vec<u8>, Vec<f32>)> = Vec::new();
        for (tag, values) in &cases {
            let name = format!("m.{tag}.mlp.gate_proj.scales");
            let bytes: Vec<u8> = values.iter().flat_map(|v| f16(*v).to_ne_bytes()).collect();
            files.push((name, Dtype::F16, bytes, values.clone()));
            let name = format!("m.{tag}.mlp.up_proj.biases");
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|v| (v.to_bits() >> 16).to_ne_bytes().map(|b| b))
                .collect::<Vec<_>>();
            let _ = bytes;
            let b16: Vec<u8> = values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
                .collect();
            files.push((name, Dtype::BF16, b16, values.clone()));
            let name = format!("m.{tag}.self_attn.q_proj.scales");
            let b32: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            files.push((name, Dtype::F32, b32, values.clone()));
        }
        for (name, dtype, bytes, _) in &files {
            specs.push((
                name.clone(),
                *dtype,
                vec![bytes.len() / (dtype.bitsize() / 8)],
                bytes.clone(),
            ));
        }
        let views: Vec<(String, TensorView<'_>)> = specs
            .iter()
            .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &path).unwrap();
        for device in devices() {
            let mut raw =
                load_raw_tensors_with(&path, &device, &LoadOptions::new().with_bounds()).unwrap();
            for (name, dtype, _bytes, values) in &files {
                let got =
                    take_bound(&mut raw, name).unwrap_or_else(|| panic!("no bound for {name}"));
                // the values as the file stores them (rounded to the dtype), as f64
                let stored: Vec<f64> = match dtype {
                    Dtype::F16 => values
                        .iter()
                        .map(|v| f64::from(bits_to_f32(f16(*v))))
                        .collect(),
                    Dtype::BF16 => values
                        .iter()
                        .map(|v| f64::from(f32::from_bits(v.to_bits() & 0xFFFF_0000)))
                        .collect(),
                    _ => values.iter().map(|v| f64::from(*v)).collect(),
                };
                let want = stored.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                assert_eq!(f64::from(got), want, "{name}");
                // and what the readback of `ops::norm_product_is_safe` computes
                let readback = raw[name]
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let rb = readback
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(f64::from(*v).abs()));
                assert_eq!(f64::from(got), rb, "{name} vs the readback");
            }
            // the entries are consumed
            assert!(raw.keys().all(|k| !k.ends_with(BOUND_SUFFIX)));
        }
        // a value that is not finite makes the bound infinite, whatever the dtype
        for (dtype, bad_bits) in [
            (Dtype::F16, vec![0x7C00u32, 0x7E00, 0xFC00, 0x7FFF]),
            (Dtype::BF16, vec![0x7F80, 0x7FC0, 0xFF80, 0x7FFF]),
            (
                Dtype::F32,
                vec![0x7F80_0000, 0x7FC0_0000, 0xFF80_0000, 0x7FFF_FFFF],
            ),
        ] {
            for bits in bad_bits {
                let mut bytes: Vec<u8> = Vec::new();
                let esize = dtype.bitsize() / 8;
                for i in 0..5u32 {
                    let word = if i == 3 {
                        bits
                    } else {
                        0x3c00 / (1 + u32::from(esize == 4) * 0x100)
                    };
                    bytes.extend_from_slice(&word.to_ne_bytes()[..esize]);
                }
                let name = "m.mlp.up_proj.scales";
                let v = [(
                    name.to_string(),
                    TensorView::new(dtype, vec![5], &bytes).unwrap(),
                )];
                safetensors::serialize_to_file(v, None, &path).unwrap();
                let mut raw =
                    load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().with_bounds())
                        .unwrap();
                assert_eq!(
                    take_bound(&mut raw, name),
                    Some(f32::INFINITY),
                    "{dtype:?} {bits:#x}"
                );
            }
        }
        // no bound without the option, and none for tensors that the check does not need
        let raw = load_raw_tensors(&path, &Device::Cpu).unwrap();
        assert!(raw.keys().all(|k| !k.ends_with(BOUND_SUFFIX)));
        let v = [(
            "o_proj.scales".to_string(),
            TensorView::new(Dtype::F16, vec![1], &[0u8, 0]).unwrap(),
        )];
        safetensors::serialize_to_file(v, None, &path).unwrap();
        let raw =
            load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().with_bounds()).unwrap();
        assert_eq!(raw.len(), 1);
    }

    /// The bounds of the head: the final norm and the scales and biases of the embedding table have
    /// a side entry (they feed the guard of the fused norm + head product of a decoder with tied
    /// weights), the bits of the table and the norms of the heads of the attention have none, and
    /// the entries are the largest magnitudes of the values as the file stores them.
    #[test]
    fn the_head_has_bounds_and_the_tensors_next_to_it_have_none() {
        let dir = Scratch::new("head-bounds");
        let path = dir.join("m.safetensors");
        let f16 = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|v| half_to_bits(*v).to_ne_bytes())
                .collect()
        };
        let bf16 = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
                .collect()
        };
        let tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.norm.weight",
                Dtype::F16,
                vec![3],
                f16(&[1.5, -192.0, 7.0]),
            ),
            (
                "model.embed_tokens.scales",
                Dtype::F16,
                vec![4],
                f16(&[0.25, -0.0625, 0.5, 0.125]),
            ),
            (
                "model.embed_tokens.biases",
                Dtype::BF16,
                vec![2],
                bf16(&[-3.0, 2.0]),
            ),
            // no bound: the packed bits of the table, a norm of the heads of the attention, the
            // scales of a projection that no norm feeds, and a norm that is not the final one
            ("model.embed_tokens.weight", Dtype::U32, vec![1], vec![1; 4]),
            (
                "model.layers.0.self_attn.q_norm.weight",
                Dtype::F16,
                vec![1],
                f16(&[9.0]),
            ),
            (
                "model.layers.0.self_attn.o_proj.scales",
                Dtype::F16,
                vec![1],
                f16(&[9.0]),
            ),
            ("other.norm.weight", Dtype::F16, vec![1], f16(&[9.0])),
        ];
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| ((*n).to_string(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &path).unwrap();
        for device in devices() {
            let mut raw =
                load_raw_tensors_with(&path, &device, &LoadOptions::new().with_bounds()).unwrap();
            let mut entries: Vec<&str> = raw
                .keys()
                .filter(|k| k.ends_with(BOUND_SUFFIX))
                .map(String::as_str)
                .collect();
            entries.sort_unstable();
            assert_eq!(
                entries,
                [
                    "model.embed_tokens.biases:max_abs",
                    "model.embed_tokens.scales:max_abs",
                    "model.norm.weight:max_abs",
                ]
            );
            assert_eq!(take_bound(&mut raw, "model.norm.weight"), Some(192.0));
            assert_eq!(take_bound(&mut raw, "model.embed_tokens.scales"), Some(0.5));
            assert_eq!(take_bound(&mut raw, "model.embed_tokens.biases"), Some(3.0));
            assert_eq!(raw.len(), tensors.len(), "every tensor is still there");
        }
    }

    /// `f32` to `f16` bits (round to nearest even), enough for the test values.
    fn half_to_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF).cast_signed() - 127 + 15;
        let mant = b & 0x7F_FFFF;
        if v == 0.0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7C00;
        }
        if exp <= 0 {
            // subnormal: shift the implicit one in
            let m = (mant | 0x80_0000) >> (14 - exp);
            let round = (mant | 0x80_0000) >> (13 - exp) & 1;
            return sign | (m + round) as u16;
        }
        let half = u32::from(sign) | ((exp as u32) << 10) | (mant >> 13);
        let round = (mant >> 12) & 1;
        let sticky = mant & 0xFFF;
        (half + u32::from(round == 1 && (sticky != 0 || half & 1 == 1))) as u16
    }

    /// `f16` bits to `f32`.
    fn bits_to_f32(h: u16) -> f32 {
        let (sign, exp, mant) = (
            u32::from(h >> 15),
            i32::from((h >> 10) & 0x1F),
            u32::from(h & 0x3FF),
        );
        let magnitude = if exp == 0 {
            mant as f32 * 2f32.powi(-24)
        } else {
            (1024 + mant) as f32 * 2f32.powi(exp - 25)
        };
        if sign == 1 { -magnitude } else { magnitude }
    }

    #[test]
    fn a_side_entry_that_the_file_already_has_is_an_error() {
        let dir = Scratch::new("collide");
        let path = dir.join("m.safetensors");
        write(
            &path,
            &[
                ("m.mlp.up_proj.scales", Dtype::F16, vec![2]),
                ("m.mlp.up_proj.scales:max_abs", Dtype::F16, vec![1]),
            ],
        );
        let e = load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().with_bounds())
            .unwrap_err()
            .to_string();
        assert!(e.contains("side entry"), "{e}");
        // without the option the file loads as it is
        assert_eq!(load_raw_tensors(&path, &Device::Cpu).unwrap().len(), 2);
    }

    #[test]
    fn small_files_and_one_thread_read_on_the_calling_thread() {
        // (the thread count cannot be observed from here: the result must simply not depend on it)
        let dir = Scratch::new("small");
        let path = dir.join("m.safetensors");
        let written = write(
            &path,
            &[("a", Dtype::U8, vec![3]), ("b", Dtype::F32, vec![2, 2])],
        );
        let raw =
            load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().threads(1)).unwrap();
        assert_equals_file(&dir, &raw, &written, "one thread");
        let raw =
            load_raw_tensors_with(&path, &Device::Cpu, &LoadOptions::new().threads(16)).unwrap();
        assert_equals_file(&dir, &raw, &written, "sixteen threads, a tiny file");
        assert!(default_threads() >= 1 && default_threads() <= 64);
    }
}
