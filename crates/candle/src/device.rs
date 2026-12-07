//! Device selection and the process-wide device policy of the candle kit.
//!
//! Replaces `chime_mlx::configure_metallib` / `eval_batch` / `Device::set_default` for the candle
//! backend. The policy is deliberately tiny:
//!
//! * the default device is **Metal on Apple targets** (when a GPU can be created) and the **CPU
//!   everywhere else**;
//! * [`ComputeDevice::Cpu`] (see [`select`]) and [`set_force_cpu`] force the CPU for every device
//!   resolved *afterwards*: this is the path of the ffi `set_cpu_mode` switch (iOS background audio
//!   mode must not touch the GPU). A tensor is bound to the device it was created on, so engines
//!   that were already loaded keep their device until they move themselves with the `to_device`
//!   methods of the kit types.
//!
//! The module also re-exports the candle types that appear in the signatures of the whole kit, so
//! that the engine crates, which depend on `chime-candle` only, name them through the kit and
//! always get exactly the candle build (the Chime fork) the kit was compiled against.
//!
//! # Empty tensors
//!
//! A tensor with no element (a step of no rows, a prompt of no tokens, an empty parent handle, no
//! candidate rows) is a legal input of every kit function that computes with activations, and
//! gives an empty result of the right shape (the documented exception: attention over no key
//! returns zeros). That is the guarantee, on every device: such a call neither panics nor fails
//! nor leaves the device unusable. It is tested for every public entry point on the CPU and on
//! Metal (the sweep of `tests/degenerate_inputs.rs` and the unit tests of each module).
//!
//! It takes care on Metal. Several of candle's Metal kernels (casts, `index_select`,
//! comparisons, reductions, convolutions, ...) size their grid by dividing by the element count,
//! so running one on zero elements panics, and because the panic happens while the device's
//! command lock is held, every later Metal call of the process fails with a `PoisonError`. The
//! kit therefore answers empty inputs itself (an empty tensor, zeros or an error) instead of
//! running those kernels, and every such guard is covered by a test that fails on Metal without
//! it, **except four** (the fused attention of no query, the ragged attention of no row, and the
//! KV copy and the KV append of no position): there the pinned fork's kernels tolerate an empty
//! dispatch, so the guard is defensive and no test can see it (neither candle nor its allocator
//! exposes a dispatch counter). Whether a given call dispatches nothing is therefore an
//! implementation detail, not a promise; the promise is the one of the first paragraph.
//!
//! Engines that post-process kit results with plain candle calls (`to_dtype`, `index_select`,
//! ...) must apply the same rule to the empty results: [`cast`] is the safe `to_dtype`.
//!
//! # No GPU, no abort
//!
//! Creating the Metal device can fail, and candle's constructor even panics on a machine without
//! any Metal device (a virtual machine, a sandbox, a headless runner). [`default_device`] and
//! [`select`] treat both as "no GPU": the default device is then the CPU and an explicit GPU
//! request is an error. See [`gpu_available`].

#[cfg(target_vendor = "apple")]
use std::sync::Mutex;
use std::{
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

pub use candle_core::{D, DType, Device, Error, HostTensor, PendingVec, Result, Tensor};
use chime_nn::{ComputeDevice, NnError};

use crate::profile;

/// The most rows a *count argument* of the kit may ask for (rows of a step, copies of a start
/// position, candidate rows): the real values are tens to a few thousand. A larger request is an
/// error, so that a hostile count cannot make the kit allocate or loop without bound.
pub(crate) const MAX_ROWS: usize = 1 << 20;

/// Set by [`set_force_cpu`]; read by [`default_device`] and [`select`].
static FORCE_CPU: AtomicBool = AtomicBool::new(false);

/// The lazily created GPU of this process (one per process: candle compiles its Metal kernels per
/// device, and all engines must share one command queue and one allocator).
static GPU: OnceLock<Option<Device>> = OnceLock::new();

/// The requested cap (bytes) of the GPU allocator cache; `usize::MAX` = not requested (candle's
/// default of 1/8 of the recommended working set, or `CANDLE_METAL_CACHE_LIMIT_MB`, applies).
static CACHE_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The lowest ceiling that [`cap_gpu_cache`] was asked for (bytes); `usize::MAX` = none.
static CACHE_CAP: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Set by [`enable_pipeline_cache`]: the compiled pipelines of the GPU are kept in a file.
static PIPELINE_CACHE: AtomicBool = AtomicBool::new(false);

/// Set by [`start_gpu`]: the thread that creates the GPU and makes the first submission was
/// started.
static GPU_STARTED: AtomicBool = AtomicBool::new(false);

/// A directory for the file of compiled pipelines.
#[cfg(target_vendor = "apple")]
#[derive(Clone, Debug, PartialEq, Eq)]
enum CacheDirectory {
    /// The user's caches directory.
    Default,
    /// The directory that `CHIME_CANDLE_PIPELINE_CACHE_DIR` names.
    Path(std::path::PathBuf),
}

/// The directory that the file of compiled pipelines was last asked for (`None`: not yet), see
/// `apply_pipeline_cache`.
#[cfg(target_vendor = "apple")]
static CACHE_ASKED: Mutex<Option<CacheDirectory>> = Mutex::new(None);

/// Forces (`true`) or releases (`false`) the CPU for every device resolved afterwards by
/// [`default_device`] and [`select`].
///
/// Mirrors `mlx_rs::Device::set_default(cpu)` as used by the ffi `set_cpu_mode` switch. Already
/// created tensors and engines are unaffected.
pub fn set_force_cpu(force: bool) {
    FORCE_CPU.store(force, Ordering::SeqCst);
}

/// Whether [`set_force_cpu`] currently forces the CPU.
#[must_use]
pub fn force_cpu() -> bool {
    FORCE_CPU.load(Ordering::SeqCst)
}

/// The GPU of this process, created on first use, `None` when there is none (no Metal compiled
/// in, no GPU, or the device could not be created).
fn gpu() -> Option<&'static Device> {
    GPU.get_or_init(|| {
        if cfg!(target_vendor = "apple") {
            create_gpu(|| Device::new_metal(0))
        } else {
            None
        }
    })
    .as_ref()
}

/// Runs the GPU constructor `create`; `None` when it fails **or panics**.
///
/// This is the one `catch_unwind` of the kit, and it has a reason: candle's `MetalDevice::new`
/// selects the GPU with `Device::all().swap_remove(ordinal)`, which panics (index out of bounds)
/// instead of returning an error when the machine has no Metal device (a VM, a sandbox without GPU
/// access, a headless CI runner), and the panic would abort the process of an IME that is
/// perfectly able to run on the CPU. The call is guarded where the device is created and nowhere
/// else: nothing of the kit exists yet that an unwind could leave inconsistent (the result is
/// cached by the caller, so the failed creation is not retried).
fn create_gpu(create: impl FnOnce() -> Result<Device>) -> Option<Device> {
    let device = {
        let _span = profile::span("new_metal");
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(create))
            .ok()?
            .ok()?
    };
    apply_cache_limit(&device);
    apply_pipeline_cache(&device);
    Some(device)
}

/// Applies the requested allocator cache limit and ceiling to `device` (a Metal device; no-op for
/// others and when none was requested): the limit as it is, then the ceiling, which only ever
/// lowers the limit that is in force (the allocator's own default included).
#[cfg(target_vendor = "apple")]
fn apply_cache_limit(device: &Device) {
    let Ok(metal) = device.as_metal_device() else {
        return;
    };
    let limit = CACHE_LIMIT.load(Ordering::SeqCst);
    if limit != usize::MAX {
        metal.set_cache_limit(limit);
    }
    let cap = CACHE_CAP.load(Ordering::SeqCst);
    if cap < metal.cache_limit() {
        metal.set_cache_limit(cap);
    }
}

/// Non-Apple builds have no GPU device.
#[cfg(not(target_vendor = "apple"))]
fn apply_cache_limit(_device: &Device) {}

/// The environment variables that turn on Metal's validation layers: the API validation, which
/// wraps the device in a debug device (`METAL_DEVICE_WRAPPER_TYPE` is its older name), and the
/// shader validation, which instruments the kernels.
#[cfg(target_vendor = "apple")]
const VALIDATION_LAYER_ENV: [&str; 3] = [
    "MTL_DEBUG_LAYER",
    "METAL_DEVICE_WRAPPER_TYPE",
    "MTL_SHADER_VALIDATION",
];

/// Whether a validation layer is on, given the environment as `var`: any of
/// [`VALIDATION_LAYER_ENV`] set to something other than nothing, `0`, `off`, `false` or `no`.
#[cfg(target_vendor = "apple")]
fn validation_layers_on(var: impl Fn(&str) -> Option<String>) -> bool {
    VALIDATION_LAYER_ENV.iter().any(|name| {
        var(name).is_some_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "off" | "false" | "no"
            )
        })
    })
}

/// Turns on the file of compiled pipelines of `device` when [`enable_pipeline_cache`] asked for it
/// (`CANDLE_METAL_PIPELINE_CACHE=off` says no). Best effort: without the file the pipelines are
/// compiled as usual.
///
/// Not under Metal's validation layers (`MTL_DEBUG_LAYER=1`, `MTL_SHADER_VALIDATION=1`): the debug
/// device crashes (SIGSEGV inside `-[_MTLBinaryArchive loadFromURL:error:]`) when it loads a file
/// that a process without the layers wrote, which is the file of every normal run, and a file that
/// was written under the layers gives no hit to a process without them. A debugging session
/// compiles the pipelines as usual and leaves the file alone.
#[cfg(target_vendor = "apple")]
fn apply_pipeline_cache(device: &Device) {
    if !PIPELINE_CACHE.load(Ordering::SeqCst)
        || validation_layers_on(|name| std::env::var(name).ok())
    {
        return;
    }
    if let Ok(metal) = device.as_metal_device() {
        // an explicit directory in CANDLE_METAL_PIPELINE_CACHE wins over the default one
        let from_env = std::env::var_os("CANDLE_METAL_PIPELINE_CACHE");
        let off = from_env.as_ref().is_some_and(|v| {
            matches!(
                v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                "" | "0" | "off" | "false" | "no"
            )
        });
        if !off && from_env.is_none() {
            // (when the variable names a directory the kernels use it by themselves)
            let directory = pipeline_cache_directory(|name| std::env::var_os(name));
            let wanted = directory
                .clone()
                .map_or(CacheDirectory::Default, CacheDirectory::Path);
            // every engine that loads asks again: a directory is asked for once
            let mut asked = CACHE_ASKED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if asked.as_ref() != Some(&wanted) {
                // Reading the file takes about 2 ms per MB (40 ms for the 23 MB that all the
                // engines of a build fill it with), which the engine that is loading does not
                // wait for: it allocates and reads its weights meanwhile. A pipeline that is
                // created before the file is open waits for it, so none is compiled outside the
                // cache.
                let _span = profile::span("pipeline_cache");
                enable_pipeline_cache_quietly(metal, directory.as_deref());
                *asked = Some(wanted);
            }
        }
    }
}

/// `MetalDevice::enable_pipeline_cache_in_background` of the fork, without its line on stderr: a
/// directory for the file of compiled pipelines that cannot be used (a caches directory that is
/// read-only or sandboxed, a path that is not a directory) is not an error of the program, the
/// pipelines are compiled as usual, and the load that preceded the background read said nothing
/// about it. The reason is printed when `CANDLE_METAL_LOG_COMPILE` is set, the variable that makes
/// the kernels say what they compile.
///
/// The steps are those of the fork's function (its documentation is the contract): the thread that
/// decides says that a thread is about to enable the cache, so that no pipeline is created without
/// it meanwhile, and the thread that does it drops that note when the cache is open or failed to
/// be; when no thread can be started the cache is enabled here.
#[cfg(target_vendor = "apple")]
fn enable_pipeline_cache_quietly(
    metal: &candle_core::MetalDevice,
    directory: Option<&std::path::Path>,
) {
    let opening = metal.kernels().begin_pipeline_cache_opening();
    let device = metal.clone();
    let own = directory.map(std::path::Path::to_path_buf);
    let spawned = std::thread::Builder::new()
        .name("chime-candle-pipeline-cache".to_string())
        .spawn(move || {
            let _opening = opening;
            if let Err(e) = device.enable_pipeline_cache(own.as_deref()) {
                say_no_pipeline_cache(&e);
            }
        });
    if spawned.is_err() {
        // no thread (the closure and with it the note are gone): enable it here
        if let Err(e) = metal.enable_pipeline_cache(directory) {
            say_no_pipeline_cache(&e);
        }
    }
}

/// The reason why there is no file of compiled pipelines, when the kernels are asked to say what
/// they compile.
#[cfg(target_vendor = "apple")]
fn say_no_pipeline_cache(e: &Error) {
    if compile_log_requested() {
        eprintln!("candle-metal: no pipeline cache: {e}");
    }
}

/// Whether `CANDLE_METAL_LOG_COMPILE` asks the kernels to say what they compile (the values that
/// the fork's kernels read as true: `true`, `t`, `yes`, `y`, `1`).
#[cfg(target_vendor = "apple")]
fn compile_log_requested() -> bool {
    std::env::var("CANDLE_METAL_LOG_COMPILE")
        .is_ok_and(|v| matches!(v.as_str(), "true" | "t" | "yes" | "y" | "1"))
}

/// The directory that `CHIME_CANDLE_PIPELINE_CACHE_DIR` names for the file of compiled pipelines,
/// given the environment as `var`: `None` (the user's caches directory) when it is not set or
/// empty. Unlike `CANDLE_METAL_PIPELINE_CACHE`, which the kernels read in every process that
/// creates a pipeline, this one only chooses where [`enable_pipeline_cache`] puts the file, so the
/// rules of [`apply_pipeline_cache`] (not under the validation layers) still hold. The repository's
/// `.cargo/config.toml` sets it to a directory of the checkout's `target`, so that the tests,
/// examples and benchmarks that cargo starts do not leave their files in the user's caches.
#[cfg(target_vendor = "apple")]
fn pipeline_cache_directory(
    var: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    var("CHIME_CANDLE_PIPELINE_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

#[cfg(not(target_vendor = "apple"))]
fn apply_pipeline_cache(_device: &Device) {}

/// Keeps the compiled Metal pipelines in a file in the user's caches directory (`candle-metal`),
/// so that a process finds the GPU code of the kernels it uses there instead of having the system
/// compile them again (5 to 50 ms each, 34 of them for the Pinyin model's beam step): the second
/// run of a program, and the first run of a new build of it, start without the Metal compiler.
/// Applied when the GPU is created, at once if it exists (the pipelines created before are not in
/// the file). `CANDLE_METAL_PIPELINE_CACHE=off` turns it off again, a path chooses the directory.
/// A no-op without a GPU.
///
/// Idempotent: every engine calls it when it loads (`CandleBackend::configure`), and a directory is
/// asked for once per process. The file is read on a thread of its own (about 2 ms per MB, 40 ms
/// for the 23 MB that the engines of a build fill it with): this function returns at once, the GPU
/// is there before the file is, and a pipeline that is created meanwhile waits for it, so none
/// is compiled outside the cache (`MetalDevice::enable_pipeline_cache_in_background` in the candle
/// fork, here without its line on stderr: `enable_pipeline_cache_quietly`). The directory is the
/// user's caches directory unless `CHIME_CANDLE_PIPELINE_CACHE_DIR` names another one (the
/// repository's cargo configuration does, for the processes that cargo starts).
pub fn enable_pipeline_cache() {
    PIPELINE_CACHE.store(true, Ordering::SeqCst);
    if let Some(Some(device)) = GPU.get() {
        apply_pipeline_cache(device);
    }
}

/// Starts creating the GPU, and making the first submission to its command queue, on a thread of
/// its own (once per process; nothing when the CPU is forced, there is no GPU or the thread cannot
/// be started: the first user of the GPU then pays, as before).
///
/// Creating the device costs 11 to 18 ms (up to 50 on a busy machine), the first command buffer 15
/// to 30 ms more (the first blit, the first commit, the first wait; more while the weights are
/// being read and made resident on the same queue), whatever the model is: an engine that calls
/// this when it starts to load, before it reads its configuration and builds its tokenizer, has
/// both done by the time its weights are allocated ([`CandleBackend::configure`] does it, which
/// every engine calls first). A later [`default_device`] waits for the device if it is still being
/// created, a command buffer that is submitted meanwhile is queued behind the first one.
///
/// [`CandleBackend::configure`]: crate::CandleBackend
pub fn start_gpu() {
    if !cfg!(target_vendor = "apple") || force_cpu() || GPU_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let started = std::thread::Builder::new()
        .name("chime-candle-gpu".to_string())
        .spawn(|| {
            let _span = profile::span("gpu_start");
            if let Some(device) = gpu() {
                // the first blit of the process (8 to 10 ms for its `fillBuffer` alone, the driver
                // sets it up at the first use) and the first round trip of the queue (4 to 5 ms)
                let encode = profile::span("first_encode");
                let zeros = Tensor::zeros(1, DType::U8, device);
                drop(encode);
                let _sync = profile::span("first_sync");
                let _ = zeros.and_then(|_| device.synchronize());
            }
        });
    if started.is_err() {
        GPU_STARTED.store(false, Ordering::SeqCst);
    }
}

/// Whether the engines run a forward pass on silence when they load (`CHIME_CANDLE_WARMUP=1`; the
/// default is not to, the value is read once per process).
///
/// The passes were meant to create the Metal pipelines before the first request and to touch every
/// weight once. The pipelines of an engine are created by [`prewarm`] while its weights load, and
/// with the system's shader cache warm (the second run of a program: the GPU code of the kernels is
/// there already) the first request pays nothing for what the passes did: measured on the 0.6B
/// voice pack, the first clip (5 s or 15 s) takes the same time with or without them, and the load
/// of the pack is 47 to 74 ms shorter (the Pro pack 226 to 320 ms, the rewrite model 34 to 119 ms),
/// see `asr.rs`.
///
/// That holds in that state only. With the shader cache cold (`MTL_SHADER_CACHE_SIZE=0` and no file
/// of compiled pipelines: what the first launch after an update of the system, or after a change
/// of the set of kernels, sees) the pipelines that the prewarm threads have not finished when the
/// first request arrives are compiled by the request: the independent review of the load work
/// measured 229 ms (131 to 428) for the first voice clip against 71 ms with the passes, and about
/// 300 against 51 ms for the first token of the rewrite model (load 89 to 109, 5 rounds,
/// INDICATIVE), while `load + warm-up + first request` together are still shorter without the
/// passes (1,148 against 1,313 ms for the voice engine, 990 against 2,558 ms for the rewrite
/// model). The first dictation after such an event pays about 0.15 to 0.5 s more than the ones
/// after it; `CHIME_CANDLE_WARMUP=1` restores the passes and the cost profile of the earlier loads.
#[must_use]
pub fn forward_warmup_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        std::env::var("CHIME_CANDLE_WARMUP").is_ok_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "off" | "false" | "no"
            )
        })
    })
}

/// The result of a warm-up, see [`prewarm`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrewarmSummary {
    /// Pipelines the manifest lists for this GPU (the common part and the part for the GPU's kind,
    /// see [`manifests`]).
    pub requested: usize,
    /// Pipelines that did not exist yet and were created.
    pub created: usize,
    /// Pipelines that could not be created (the manifest is out of date with the kernels), and the
    /// lines of the manifest that cannot be read at all (they are in this count and not in
    /// `requested`, which counts the lines that can be read: the fork's contract of
    /// `MetalDevice::prewarm_kernels`).
    pub failed: usize,
    /// Pipelines that the kernels left out because this GPU or system cannot use them (a part of
    /// the manifest that is not for it; zero when the parts are chosen right).
    pub skipped: usize,
    /// Whether the part of the manifest for the neural accelerators was warmed up (and not the
    /// part for the GPUs without them), see [`manifests`].
    pub nax: bool,
    /// Wall time of the warm-up.
    pub elapsed: Duration,
}

/// A warm-up that runs on a background thread, see [`prewarm`]. Dropping it lets the thread run
/// to its end.
#[derive(Debug)]
pub struct Prewarm(Option<JoinHandle<PrewarmSummary>>);

impl Prewarm {
    /// Waits for the warm-up and returns what it did (nothing for a device without kernels to
    /// compile).
    #[must_use]
    pub fn wait(self) -> PrewarmSummary {
        self.0
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default()
    }

    /// Whether the warm-up has ended.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.0.as_ref().is_none_or(JoinHandle::is_finished)
    }
}

/// Creates the Metal compute pipelines that a [manifest](manifests) lists on background threads,
/// so that the first forward pass finds them. Call it before the weights are loaded (the file
/// read and the upload overlap with the compilation) and let the handle go. On the Pinyin model
/// the pipelines of a beam step cost 440 ms when the first step creates them one by one with a
/// cold system cache, and 90 ms when 8 threads create them at once; a pipeline that is not in the
/// manifest is created when it is first used, as before, and a kernel that no longer exists is
/// skipped. Only the parts of the manifest that this GPU can use are created: the pipelines that
/// exist only on the newest GPUs (the neural accelerators of the M5, macOS 26.2) are in a part of
/// their own, and so are the ones that those GPUs do not need ([`manifests`]). A no-op for the
/// CPU, and with `CHIME_CANDLE_PREWARM=0`.
#[must_use]
pub fn prewarm(device: &Device, manifest: &'static str) -> Prewarm {
    #[cfg(target_vendor = "apple")]
    if let Ok(metal) = device.as_metal_device()
        && std::env::var_os("CHIME_CANDLE_PREWARM").is_none_or(|v| v != "0")
    {
        let metal = metal.clone();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
        let context = crate::profile::Context::current();
        let handle = std::thread::Builder::new()
            .name("chime-candle-prewarm".to_string())
            .spawn(move || {
                let _entered = context.enter();
                let _span = crate::profile::span("prewarm");
                let nax = candle_metal_kernels::nax_supported(metal.device());
                let text = manifests::select(manifest, nax);
                let report = metal.prewarm_kernels(&text, threads);
                PrewarmSummary {
                    requested: report.requested,
                    created: report.created,
                    failed: report.failed,
                    skipped: report.skipped,
                    nax,
                    elapsed: report.elapsed,
                }
            })
            .ok();
        return Prewarm(handle);
    }
    let _ = (device, manifest);
    Prewarm(None)
}

/// The manifests of the pipelines of the engines (recorded with
/// `CANDLE_METAL_RECORD_PIPELINES`, see `warmup/README.md`), for [`prewarm`].
///
/// A manifest has up to three parts, told apart by a comment line that starts the part (the
/// fork's tools read them as comments, so the whole file still serves them): the lines before any
/// marker, which every GPU creates; `# [nax]`, the pipelines that only a GPU with the neural
/// accelerators of the newest generation (the M5 with macOS 26.2, `nax_supported` of the kernels)
/// creates: the kernels for them, and the ones that they replace on the other GPUs do not exist
/// there; and `# [legacy]`, the pipelines of the kernels that those accelerators make unnecessary,
/// which only the other GPUs create. A GPU is warmed up with the common part and the part for its
/// kind ([`select`]), so that neither does the work of the other nor does a manifest recorded on
/// an M5 count pipelines that do not exist on an M1 as failures.
pub mod manifests {
    /// The Pinyin reranker: beam steps, prefix cache, candidate scoring, `LoRA`, heads.
    pub const PINYIN_LM: &str = include_str!("../warmup/pinyin_lm.txt");
    /// The edit tagger (F32 and BF16 backbones).
    pub const EDIT_TAGGER: &str = include_str!("../warmup/edit_tagger.txt");
    /// The audio tower of the ASR engine.
    pub const AUDIO_TOWER: &str = include_str!("../warmup/audio_tower.txt");
    /// The Qwen3 rewrite decoder.
    pub const REWRITE_LM: &str = include_str!("../warmup/rewrite_lm.txt");
    /// The text decoder of the ASR engine (3, 4, 6 and 8 bit f16 formats of the 0.6B and Pro
    /// packs): what the engine creates besides the audio tower's pipelines, which are in
    /// [`AUDIO_TOWER`].
    pub const ASR_DECODER: &str = include_str!("../warmup/asr_decoder.txt");

    /// Every manifest with its name (the file name in `warmup/` without the extension).
    pub const ALL: [(&str, &str); 5] = [
        ("pinyin_lm", PINYIN_LM),
        ("edit_tagger", EDIT_TAGGER),
        ("audio_tower", AUDIO_TOWER),
        ("rewrite_lm", REWRITE_LM),
        ("asr_decoder", ASR_DECODER),
    ];

    /// The marker of the part for GPUs with the neural accelerators.
    pub const NAX_MARKER: &str = "# [nax]";
    /// The marker of the part for GPUs without them.
    pub const LEGACY_MARKER: &str = "# [legacy]";
    /// The marker of the common part (the part before any marker).
    pub const COMMON_MARKER: &str = "# [common]";

    /// Which part of a manifest a line belongs to.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Part {
        Common,
        Nax,
        Legacy,
    }

    /// The text of `manifest` that a GPU creates: the common part, and the part for GPUs with the
    /// neural accelerators when `nax` (the GPU has them and the system lets it use them), else the
    /// part for those without. Comment lines are kept, so the result is a manifest too.
    #[must_use]
    pub fn select(manifest: &str, nax: bool) -> String {
        let mut part = Part::Common;
        let mut text = String::with_capacity(manifest.len());
        for line in manifest.lines() {
            match line.trim() {
                COMMON_MARKER => part = Part::Common,
                NAX_MARKER => part = Part::Nax,
                LEGACY_MARKER => part = Part::Legacy,
                _ => {}
            }
            if match part {
                Part::Common => true,
                Part::Nax => nax,
                Part::Legacy => !nax,
            } {
                text.push_str(line);
                text.push('\n');
            }
        }
        text
    }

    /// The number of pipelines `text` lists: its lines that are neither empty nor comments.
    #[must_use]
    pub fn pipelines(text: &str) -> usize {
        text.lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .count()
    }
}

/// Caps the idle-buffer cache of the GPU allocator at `bytes` (best effort, `0` disables caching).
/// Remembered when the GPU does not exist yet and applied when it is created; applied at once
/// when it does. A no-op on builds without a GPU.
pub(crate) fn set_gpu_cache_limit(bytes: usize) {
    CACHE_LIMIT.store(bytes, Ordering::SeqCst);
    if let Some(Some(device)) = GPU.get() {
        apply_cache_limit(device);
    }
}

/// Puts a ceiling of `bytes` on the idle-buffer cache of the GPU allocator: the cache is never
/// larger than that, whatever [`CandleBackend::set_cache_limit`](crate::CandleBackend) asks for
/// before or afterwards, and the allocator's own default (one eighth of the recommended working
/// set) is lowered to it when it is larger. The ceilings add up by taking the lowest, so an engine
/// can say how much it is willing to keep idle without raising what another engine of the
/// process asked for (the GPU, and so its cache, is shared by every engine). Remembered when the
/// GPU does not exist yet and applied when it is created, at once when it does. A no-op on builds
/// without a GPU.
pub fn cap_gpu_cache(bytes: usize) {
    CACHE_CAP.fetch_min(bytes, Ordering::SeqCst);
    if let Some(Some(device)) = GPU.get() {
        apply_cache_limit(device);
    }
}

/// Returns the idle buffers of the GPU allocator to the system (waits for queued work first).
/// A no-op when no GPU was created.
pub(crate) fn clear_gpu_cache() {
    #[cfg(target_vendor = "apple")]
    if let Some(Some(device)) = GPU.get()
        && let Ok(metal) = device.as_metal_device()
    {
        metal.clear_cache();
    }
}

/// `true` when a GPU (Metal) can be used by this process, whatever [`force_cpu`] says.
///
/// Creates the GPU device on first call (tens of milliseconds); later calls are free.
#[must_use]
pub fn gpu_available() -> bool {
    gpu().is_some()
}

/// The device a model should be loaded on when the caller expresses no preference: the CPU when
/// [`force_cpu`] is set or no GPU exists, the shared Metal device otherwise. A GPU that cannot be
/// created (candle returns an error, or panics on a machine without a Metal device) is "no GPU":
/// the result is the CPU, never an abort.
///
/// Cheap after the first call (a `Device` is a reference-counted handle); every call returns the
/// same Metal device, so engines loaded one after the other share one allocator and one command
/// queue.
#[must_use]
pub fn default_device() -> Device {
    if force_cpu() {
        return Device::Cpu;
    }
    gpu().cloned().unwrap_or(Device::Cpu)
}

/// Resolves a [`ComputeDevice`] request.
///
/// * `Cpu` returns the CPU;
/// * `Gpu` returns the shared Metal device and fails when there is none, **also when [`force_cpu`]
///   is set**: an explicit GPU request is never silently downgraded (the caller decides what to do
///   with the error).
///
/// # Errors
///
/// Returns an error for [`ComputeDevice::Gpu`] when no GPU can be created.
pub fn select(device: ComputeDevice) -> Result<Device> {
    match device {
        ComputeDevice::Cpu => Ok(Device::Cpu),
        ComputeDevice::Gpu => gpu().cloned().ok_or_else(|| {
            Error::Msg(
                "no GPU device is available (Metal is not compiled in or not present)".into(),
            )
        }),
    }
}

/// Short stable name of the device kind for logs and flight-recorder provenance: `"cpu"`,
/// `"metal"` or `"cuda"`.
#[must_use]
pub fn name(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Metal(_) => "metal",
        Device::Cuda(_) => "cuda",
    }
}

/// `true` for every device except the CPU.
#[must_use]
pub fn is_gpu(device: &Device) -> bool {
    !device.is_cpu()
}

/// Waits until everything queued on `device` has completed (a no-op on the CPU).
///
/// The kit never calls this inside a model step: a step synchronizes exactly once, when the
/// engine reads its result back to the host. Use it for timing and for tests.
///
/// # Errors
///
/// Returns the device error if the wait fails.
pub fn synchronize(device: &Device) -> Result<()> {
    device.synchronize()
}

/// Converts a candle error into the backend-neutral [`NnError`] the seam uses
/// (`NnError::Backend { backend: "candle", .. }`), keeping the whole error chain in the message.
#[must_use]
#[allow(clippy::needless_pass_by_value)] // used as `.map_err(nn_error)`
pub fn nn_error(err: Error) -> NnError {
    NnError::Backend {
        backend: "candle",
        message: format!("{err}"),
    }
}

/// Whether `t` has no element (some dimension is zero): the tensors no kernel may be dispatched
/// on (see the module docs).
#[must_use]
pub(crate) fn is_empty(t: &Tensor) -> bool {
    t.elem_count() == 0
}

/// `t` converted to `dtype`: a clone when it already has that dtype, and a fresh empty tensor of
/// the same shape, **without a cast kernel**, when it has no element.
///
/// `Tensor::to_dtype` of an empty tensor panics on Metal (and poisons the device for the process),
/// see the module docs; this is the cast to use on a tensor that may be empty.
///
/// # Errors
///
/// Fails when the conversion or the allocation fails.
pub fn cast(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else if is_empty(t) {
        Tensor::zeros(t.shape(), dtype, t.device())
    } else {
        t.to_dtype(dtype)
    }
}

/// The index of the largest value along the last dimension of `logits` (`U32`, that dimension
/// removed), the lowest index among equal values: the greedy rule of the engines, and the same
/// function of the logits on every device. On Metal it is one dispatch (`argmax_row` of the fork)
/// that leaves the index in memory the host shares: nothing waits for the device, the next step
/// of a decode loop can take the index as its token without the host ever seeing it
/// (`AffineQTensor::gather_dequantize_unchecked`), and the host reads it back when it likes
/// ([`Tensor::to_vec1_async`], one step late). A NaN is never the largest value; a row without a
/// value above `-inf` gives index 0 on Metal (the CPU follows `Tensor::argmax`).
///
/// # Errors
///
/// Fails on a device error or for a tensor of no element.
pub fn argmax_last_dim(logits: &Tensor) -> Result<Tensor> {
    candle_nn::ops::argmax_last_dim(logits)
}

/// Test helpers shared by the unit tests of every module (not part of the public API).
#[cfg(test)]
#[allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)] // each unit-test module uses a subset
pub(crate) mod testing {
    use super::{ComputeDevice, DType, Device, Result, Tensor, select};

    /// The devices to test on: the CPU and, when there is one, the GPU. Setting
    /// `CHIME_TEST_DEVICES=cpu` restricts the list to the CPU.
    pub fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return v;
        }
        if let Ok(gpu) = select(ComputeDevice::Gpu) {
            v.push(gpu);
        }
        v
    }

    /// `data` as a tensor of `dtype` and `shape` on `device` (converted from f32 on the CPU).
    pub fn tensor(data: &[f32], shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
        Tensor::from_slice(data, shape, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(device)
    }

    /// The values of `t` on the host as f32, in row-major order.
    pub fn to_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    /// Deterministic pseudo-random values in `[-scale, scale]` (xorshift).
    pub fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }

    /// f64 reference attention over host f32 data: dims `(batch, n_heads, n_kv_heads, q_len,
    /// kv_len)`; `visible(b, i, j)` says whether query `i` of batch row `b` sees key `j`; a query
    /// that sees nothing outputs zeros.
    #[allow(clippy::many_single_char_names, clippy::type_complexity)]
    pub fn attention_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dims: (usize, usize, usize, usize, usize),
        scale: f32,
        visible: &dyn Fn(usize, usize, usize) -> bool,
    ) -> Vec<f32> {
        let (b, hq, hkv, tq, tk) = dims;
        let d = q.len() / (b * hq * tq);
        let g = hq / hkv;
        let mut out = vec![0f32; b * hq * tq * d];
        for bi in 0..b {
            for h in 0..hq {
                let kvh = h / g;
                for i in 0..tq {
                    let qrow = &q[((bi * hq + h) * tq + i) * d..][..d];
                    let keys: Vec<usize> = (0..tk).filter(|&j| visible(bi, i, j)).collect();
                    if keys.is_empty() {
                        continue;
                    }
                    let scores: Vec<f64> = keys
                        .iter()
                        .map(|&j| {
                            let krow = &k[((bi * hkv + kvh) * tk + j) * d..][..d];
                            f64::from(scale)
                                * qrow
                                    .iter()
                                    .zip(krow)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum::<f64>()
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f64::MIN, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    let orow = &mut out[((bi * hq + h) * tq + i) * d..][..d];
                    for (e, &j) in exps.iter().zip(&keys) {
                        let vrow = &v[((bi * hkv + kvh) * tk + j) * d..][..d];
                        for (o, x) in orow.iter_mut().zip(vrow) {
                            *o += (e / total * f64::from(*x)) as f32;
                        }
                    }
                }
            }
        }
        out
    }

    /// `max |a - b|` and `rms(a - b)` of two equally long slices.
    pub fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len(), "length mismatch");
        let mut max = 0f32;
        let mut sq = 0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y).abs();
            assert!(!d.is_nan(), "NaN in comparison ({x} vs {y})");
            max = max.max(d);
            sq += f64::from(d) * f64::from(d);
        }
        (max, (sq / a.len().max(1) as f64).sqrt() as f32)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Tests that flip the process-wide CPU switch must not run concurrently.
    static SWITCH: Mutex<()> = Mutex::new(());

    #[test]
    fn cpu_request_is_always_the_cpu() {
        assert!(matches!(select(ComputeDevice::Cpu), Ok(Device::Cpu)));
        assert_eq!(name(&Device::Cpu), "cpu");
        assert!(!is_gpu(&Device::Cpu));
    }

    #[test]
    fn force_cpu_switch_changes_the_default_device() {
        let _guard = SWITCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        set_force_cpu(true);
        assert!(force_cpu());
        assert!(default_device().is_cpu());
        // An explicit GPU request is not downgraded by the switch.
        assert_eq!(select(ComputeDevice::Gpu).is_ok(), gpu_available());
        set_force_cpu(false);
        assert!(!force_cpu());
        assert_eq!(default_device().is_cpu(), !gpu_available());
        if gpu_available() {
            assert_eq!(name(&default_device()), "metal");
            assert!(is_gpu(&default_device()));
            // One shared device for the whole process.
            assert!(default_device().same_device(&default_device()));
        }
    }

    #[test]
    fn backend_controls_follow_the_policy() {
        use chime_nn::Backend as _;

        use crate::CandleBackend;
        let _guard = SWITCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CandleBackend::set_compute_device(ComputeDevice::Cpu).unwrap();
        assert!(force_cpu());
        let gpu = CandleBackend::set_compute_device(ComputeDevice::Gpu);
        assert_eq!(gpu.is_ok(), gpu_available());
        // With a GPU the request released the switch, without one it stays forced.
        assert_eq!(force_cpu(), !gpu_available());
        set_force_cpu(false);
        // The cache controls never fail, with or without a GPU.
        CandleBackend::set_cache_limit(256 << 20);
        CandleBackend::clear_cache();
        CandleBackend::configure(std::path::Path::new("."));
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn the_validation_layers_are_recognised_by_their_environment_variables() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, v)| (*v).to_string())
            }
        };
        assert!(!validation_layers_on(env(&[])));
        for name in VALIDATION_LAYER_ENV {
            let on: &'static [(&'static str, &'static str)] = match name {
                "MTL_DEBUG_LAYER" => &[("MTL_DEBUG_LAYER", "1")],
                "METAL_DEVICE_WRAPPER_TYPE" => &[("METAL_DEVICE_WRAPPER_TYPE", "1")],
                _ => &[("MTL_SHADER_VALIDATION", "1")],
            };
            assert!(validation_layers_on(env(on)), "{name}=1 is on");
        }
        assert!(validation_layers_on(env(&[("MTL_DEBUG_LAYER", " TRUE ")])));
        for off in ["", "0", "off", "False", " no "] {
            let var = move |name: &str| (name == "MTL_DEBUG_LAYER").then(|| off.to_string());
            assert!(!validation_layers_on(var), "`{off}` is off");
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn the_pipeline_cache_directory_comes_from_its_variable() {
        use std::{ffi::OsString, path::PathBuf};
        let env = |value: Option<&'static str>| {
            move |name: &str| {
                (name == "CHIME_CANDLE_PIPELINE_CACHE_DIR")
                    .then_some(value)
                    .flatten()
                    .map(OsString::from)
            }
        };
        assert_eq!(pipeline_cache_directory(env(None)), None);
        assert_eq!(pipeline_cache_directory(env(Some(""))), None);
        assert_eq!(
            pipeline_cache_directory(env(Some("target/candle-metal"))),
            Some(PathBuf::from("target/candle-metal"))
        );
    }

    #[test]
    fn a_gpu_that_cannot_be_created_is_no_gpu_and_not_an_abort() {
        // (the two `panicked at` lines this test prints are the panics it provokes and catches)
        // an error of the constructor
        assert!(create_gpu(|| Err(Error::Msg("no GPU".into()))).is_none());
        // a panic of the constructor: candle indexes the list of Metal devices, which is empty on
        // a machine without one
        let no_devices: Vec<Device> = Vec::new();
        assert!(create_gpu(|| Ok(no_devices[0].clone())).is_none());
        assert!(create_gpu(|| panic!("no Metal device")).is_none());
        // a constructor that works gives its device
        assert!(create_gpu(|| Ok(Device::Cpu)).is_some_and(|d| d.is_cpu()));
        // the process-wide answer is stable and consistent with the default device
        assert_eq!(gpu_available(), gpu().is_some());
        let _guard = SWITCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        set_force_cpu(false);
        assert_eq!(default_device().is_cpu(), !gpu_available());
    }

    /// A ceiling on the allocator cache only ever lowers the cache, whatever order the limits come
    /// in (apple targets with a GPU).
    #[cfg(target_vendor = "apple")]
    #[test]
    fn a_cache_ceiling_never_raises_the_cache() {
        let _guard = SWITCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !gpu_available() {
            return;
        }
        let device = select(ComputeDevice::Gpu).unwrap();
        let metal = device.as_metal_device().unwrap();
        let limit = || metal.cache_limit();
        cap_gpu_cache(900 << 20);
        let first = limit();
        assert!(first <= 900 << 20, "{first}");
        // a higher ceiling changes nothing; a lower one lowers
        cap_gpu_cache(2 << 30);
        assert_eq!(limit(), first);
        cap_gpu_cache(400 << 20);
        assert!(limit() <= 400 << 20, "{}", limit());
        // an explicit limit above the ceiling does not get past it, one below it does
        set_gpu_cache_limit(3 << 30);
        assert!(limit() <= 400 << 20, "{}", limit());
        set_gpu_cache_limit(100 << 20);
        assert_eq!(limit(), 100 << 20);
        // (the ceiling stays for the rest of the process: the tests of this file need no more)
        set_gpu_cache_limit(400 << 20);
    }

    /// `start_gpu` starts the thread once, never while the CPU is forced, and leaves the device
    /// usable by the thread that asks for it next.
    #[test]
    fn the_gpu_is_started_once_and_never_while_the_cpu_is_forced() {
        let _guard = SWITCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        GPU_STARTED.store(false, Ordering::SeqCst);
        set_force_cpu(true);
        start_gpu();
        assert!(
            !GPU_STARTED.load(Ordering::SeqCst),
            "no GPU while the CPU is forced"
        );
        set_force_cpu(false);
        start_gpu();
        start_gpu();
        assert_eq!(
            GPU_STARTED.load(Ordering::SeqCst),
            cfg!(target_vendor = "apple"),
            "started on an Apple target, never elsewhere"
        );
        // whatever the thread is doing, the caller gets the same device (it waits for its creation)
        assert_eq!(default_device().is_cpu(), !gpu_available());
        if gpu_available() {
            assert!(default_device().same_device(&default_device()));
            let x = Tensor::zeros(3, DType::F32, &default_device()).unwrap();
            assert_eq!(x.to_vec1::<f32>().unwrap(), [0.0; 3]);
        }
    }

    /// A manifest is cut into the part every GPU creates and the part for its kind, and a manifest
    /// without markers is all common.
    #[test]
    fn a_manifest_is_cut_into_the_parts_of_the_gpu_that_uses_it() {
        use manifests::{pipelines, select};
        let text = "# candle-metal pipelines v1\nUnary\tcommon_a\t\t\nUnary\tcommon_b\t\t\n# \
                    [nax]\nAffineQuantizedNax\tnax_a\t\t\nGemmNax\tnax_b\t\t\n# \
                    [legacy]\nAffineQuantized\tlegacy_a\t\t\nAffineQuantized\tlegacy_b\t\t\\
                    nAffineQuantized\tlegacy_c\t\t\n";
        let on = select(text, true);
        let off = select(text, false);
        assert_eq!(
            (pipelines(text), pipelines(&on), pipelines(&off)),
            (7, 4, 5)
        );
        for name in ["common_a", "common_b", "nax_a", "nax_b"] {
            assert!(on.contains(name) && text.contains(name), "{name}");
        }
        assert!(!on.contains("legacy"), "{on}");
        for name in ["common_a", "common_b", "legacy_a", "legacy_b", "legacy_c"] {
            assert!(off.contains(name), "{name}");
        }
        assert!(!off.contains("nax_"), "{off}");
        // the result is a manifest of its own, with its comments (header, markers of the kept part)
        assert!(on.starts_with("# candle-metal pipelines v1\n") && on.contains("# [nax]"));
        assert!(!on.contains("# [legacy]") && !off.contains("# [nax]"));
        // no markers: everything is common
        let plain = "# candle-metal pipelines v1\nUnary\ta\t\t\nUnary\tb\t\t\n";
        assert_eq!(select(plain, true), plain);
        assert_eq!(select(plain, false), plain);
        // an explicit common marker returns to the common part, the parts can come in any order
        let reordered =
            "# [legacy]\nUnary\tl\t\t\n# [common]\nUnary\tc\t\t\n# [nax]\nUnary\tn\t\t\n";
        assert_eq!(pipelines(&select(reordered, true)), 2);
        assert_eq!(pipelines(&select(reordered, false)), 2);
        assert!(
            select(reordered, true).contains("\tc\t") && select(reordered, true).contains("\tn\t")
        );
        assert!(
            select(reordered, false).contains("\tc\t")
                && select(reordered, false).contains("\tl\t")
        );
        assert_eq!(pipelines(""), 0);
        assert_eq!(select("", true), "");
    }

    #[test]
    fn lists_the_test_devices() {
        // Visible with `--nocapture`: whether the Metal arms of the kit's tests really run.
        let names: Vec<_> = testing::devices().iter().map(name).collect();
        eprintln!(
            "test devices: {names:?} (gpu_available = {})",
            gpu_available()
        );
        assert_eq!(names[0], "cpu");
    }

    #[test]
    fn cast_converts_and_survives_empty_tensors_on_every_device() {
        for device in testing::devices() {
            let x = testing::tensor(&[1.5, -2.0, 3.25], &[3], DType::F32, &device).unwrap();
            assert!(!is_empty(&x));
            let h = cast(&x, DType::F16).unwrap();
            assert_eq!(h.dtype(), DType::F16);
            assert_eq!(testing::to_f32(&h).unwrap(), [1.5, -2.0, 3.25]);
            assert_eq!(cast(&x, DType::F32).unwrap().dtype(), DType::F32);
            // `Tensor::to_dtype` of an empty tensor panics on Metal: `cast` does not run a kernel
            for dims in [&[0usize, 4][..], &[2, 0, 3], &[0]] {
                let empty = testing::tensor(&[], dims, DType::F16, &device).unwrap();
                assert!(is_empty(&empty));
                for dtype in [DType::F32, DType::BF16, DType::F16, DType::U32] {
                    let c = cast(&empty, dtype).unwrap();
                    assert_eq!((c.dims(), c.dtype()), (dims, dtype));
                    assert_eq!(c.device().location(), device.location());
                }
            }
        }
    }

    #[test]
    fn nn_error_carries_the_message() {
        let e = nn_error(Error::Msg("boom".into()));
        assert!(e.to_string().contains("boom"), "{e}");
        assert!(e.to_string().contains("candle"), "{e}");
    }
}
