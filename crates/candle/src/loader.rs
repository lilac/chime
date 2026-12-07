//! Safetensors loading onto a candle device.
//!
//! Replaces `Array::load_safetensors`, `chime_mlx::take_tensor` and the sharded-index handling of
//! `MlxTransformer::load_safetensors_dir`. A file is parsed header first; its tensors are then
//! read straight into the memory of the tensors (shared memory on Metal) with positioned reads by
//! several threads, so no host copy of the file exists and nothing in this module needs `unsafe`
//! (no memory map: a file that changes under a mapping would be a crash). [`LoadOptions`] chooses
//! the number of threads, reads tensors into slices of fused tensors ([`Fusion`]) and asks for the
//! largest magnitudes of the quantization parameters ([`take_bound`]).
//! Supported element types are the ones candle can compute with: `F16`, `BF16`, `F32`, `F64`,
//! `U8`, `U32` (the packed affine weights), `I16`, `I32` and `I64`; any other dtype of the format
//! (`I8`, `U16`, `BOOL`, the 8-bit floats, the sub-byte floats, ...) is an error.
//!
//! The loaders are **bit exact**: the tensor bytes on the device equal the bytes in the file
//! (tested tensor for tensor against the `safetensors` crate on the real model packs). The crate
//! is the oracle of the tests (a dev-dependency); the loader has its own parser so that it can
//! read tensor by tensor instead of holding the file, and so that it can be stricter (see below).
//!
//! # A file is untrusted input
//!
//! A corrupt or hostile file is an `Err`, never a panic, an abort or a silently wrong tensor. The
//! whole header is validated, with checked arithmetic, **before** any tensor data is read and
//! before anything is allocated for it, and every size is tied to the real length of the file, so
//! a header cannot make the loader allocate more than the file holds. The rules are those of
//! `safetensors::SafeTensors::deserialize` (the reference, compared against it on a corpus of
//! crafted headers and on thousands of mutations of valid ones by `tests/loader_corrupt.rs`):
//!
//! * the 8-byte little-endian header length fits the file and is at most [`MAX_HEADER_BYTES`];
//! * the header is UTF-8 JSON, one object that starts with `{` and has no trailing characters;
//!   `__metadata__` is `null` or a string-to-string map; every other key is a tensor with a
//!   `dtype`, a `shape` of non-negative integers and `data_offsets` `[begin, end]`;
//! * `end - begin` is exactly `product(shape) * size_of(dtype)`, the product being overflow
//!   checked;
//! * the tensors **tile the data section**: sorted by offset, the first begins at 0, each begins
//!   where the previous one ends and the last ends at the end of the file. There is no gap, no
//!   overlap and no trailing byte (the format forbids holes: they would allow polyglot files), and
//!   a file shorter than its header says is rejected the same way.
//!
//! The loader is stricter than the crate in a few documented places. No writer produces the
//! files it rejects there, except for the dtype subset: a duplicate tensor name is an error (the
//! crate silently keeps the last one), a header that does not start with `{` is an error (the
//! format says it must), a tensor has at most 32 dimensions, a zero-size tensor must still have a
//! shape whose strides candle can represent, a tensor entry has exactly the fields `dtype`,
//! `shape` and `data_offsets`, and a dtype candle cannot hold is an error even though the file is
//! valid.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    fs::File,
    io::Read,
    path::{Component, Path, PathBuf},
};

use serde::{
    Deserialize,
    de::{Deserializer as _, Error as _, MapAccess, Visitor},
};

use crate::{
    device::{DType, Device, Error, Result, Tensor},
    profile,
};

mod parallel;

pub use parallel::{BOUND_SUFFIX, Fusion, LoadOptions, THREADS_ENV};

/// The tensors of one or several safetensors files by name (the analogue of
/// `HashMap<String, mlx_rs::Array>`). Loaders and `load` constructors take entries out of the map
/// with `remove` / [`take`], so a leftover entry means "the file has a tensor nobody asked for".
pub type RawTensors = HashMap<String, Tensor>;

/// Header information of one tensor of a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Element type.
    pub dtype: DType,
    /// Dimensions.
    pub shape: Vec<usize>,
    /// Offset of the tensor data from the start of the data section.
    pub offset: u64,
    /// Size of the tensor data in bytes.
    pub bytes: u64,
}

/// Largest header the loaders accept: the cap of the `safetensors` crate (the Chime packs have 30
/// to 160 KB). Larger length prefixes are rejected before anything is read or allocated.
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Most dimensions a tensor of a file may have (numpy's limit; Chime tensors have at most 4).
/// The format has no limit, but a header that is one long shape of `1`s would otherwise make the
/// loader allocate four times the size of the header for it.
const MAX_RANK: usize = 32;

/// Largest `model.safetensors.index.json` the loader reads (real ones have 50 to 100 KB).
const MAX_INDEX_BYTES: u64 = 16 * 1024 * 1024;

fn io_error(path: &Path, e: &std::io::Error) -> Error {
    Error::Msg(format!("{}: {e}", path.display()))
}

fn bad(path: &Path, what: impl fmt::Display) -> Error {
    Error::Msg(format!(
        "{}: malformed safetensors file: {what}",
        path.display()
    ))
}

/// `name` as it appears in a message: control characters escaped, at most 64 characters.
fn shown(name: &str) -> String {
    const LIMIT: usize = 64;
    let mut out: String = name
        .chars()
        .take(LIMIT)
        .flat_map(char::escape_debug)
        .collect();
    if name.chars().nth(LIMIT).is_some() {
        out.push_str("...");
    }
    out
}

/// Maps a safetensors dtype name to candle's.
fn parse_dtype(path: &Path, tensor: &str, name: &str) -> Result<DType> {
    Ok(match name {
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "U32" => DType::U32,
        "U8" => DType::U8,
        other => {
            return Err(Error::Msg(format!(
                "{}: unsupported safetensors dtype `{}` (tensor `{}`)",
                path.display(),
                shown(other),
                shown(tensor)
            )));
        }
    })
}

/// One tensor entry of the header as the file spells it. An entry has exactly these three fields:
/// the `safetensors` crate ignores others, but skipping a value costs the parser nothing it
/// bounds (`serde_json` skips an ignored value without a nesting limit, where the crate's buffered
/// reading stops at 128 levels), and no writer adds fields.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryJson {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// Reads the header object into its tensor entries (in file order), rejecting duplicate keys,
/// which `serde_json::Value` and the `safetensors` crate would resolve silently.
struct HeaderVisitor;

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = Vec<(String, EntryJson)>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object of tensor entries")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut entries: Vec<(String, EntryJson)> = Vec::new();
        let mut names: HashSet<String> = HashSet::new();
        let mut metadata = false;
        while let Some(key) = map.next_key::<String>()? {
            if key == "__metadata__" {
                if metadata {
                    return Err(A::Error::duplicate_field("__metadata__"));
                }
                metadata = true;
                // `null` or a string-to-string map, the only forms the format allows.
                map.next_value::<Option<HashMap<String, String>>>()?;
            } else {
                if !names.insert(key.clone()) {
                    return Err(A::Error::custom(format_args!(
                        "duplicate tensor name `{}`",
                        shown(&key)
                    )));
                }
                entries.push((key, map.next_value::<EntryJson>()?));
            }
        }
        Ok(entries)
    }
}

/// Number of elements of `shape`; `None` when the product of its non-zero dimensions overflows.
///
/// A zero dimension makes the tensor empty, but candle computes the strides of a shape from
/// products of dimensions, so a shape like `[0, 2^40, 2^40]` must be refused as well (the
/// `safetensors` crate accepts it and candle would overflow on it).
fn element_count(shape: &[usize]) -> Option<u64> {
    let mut product = 1u64;
    let mut empty = false;
    for &dim in shape {
        if dim == 0 {
            empty = true;
        } else {
            product = product.checked_mul(u64::try_from(dim).ok()?)?;
        }
    }
    Some(if empty { 0 } else { product })
}

/// Checks one header entry on its own (dtype, shape, size) and turns it into a [`TensorInfo`].
fn check_entry(path: &Path, name: String, entry: EntryJson) -> Result<TensorInfo> {
    let fail = |what: &dyn fmt::Display| bad(path, format!("`{}`: {what}", shown(&name)));
    let dtype = parse_dtype(path, &name, &entry.dtype)?;
    if entry.shape.len() > MAX_RANK {
        return Err(fail(&format_args!(
            "{} dimensions, at most {MAX_RANK} are accepted",
            entry.shape.len()
        )));
    }
    let bytes = element_count(&entry.shape)
        .and_then(|n| n.checked_mul(dtype.size_in_bytes() as u64))
        .ok_or_else(|| fail(&format_args!("the shape {:?} overflows", entry.shape)))?;
    let (begin, end) = entry.data_offsets;
    if end < begin || end - begin != bytes {
        return Err(fail(&format_args!(
            "data range {begin}..{end} does not match the {bytes} bytes of shape {:?} and dtype {}",
            entry.shape, entry.dtype
        )));
    }
    if usize::try_from(bytes).is_err() {
        return Err(fail(&format_args!(
            "{bytes} bytes do not fit in the address space"
        )));
    }
    Ok(TensorInfo {
        name,
        dtype,
        shape: entry.shape,
        offset: begin,
        bytes,
    })
}

/// Parses the JSON header and validates it against the `data_len` bytes that follow it. The
/// result is sorted by data offset (file order) and tiles `0..data_len` exactly.
fn parse_header(path: &Path, header: &[u8], data_len: u64) -> Result<Vec<TensorInfo>> {
    let text = std::str::from_utf8(header)
        .map_err(|e| bad(path, format!("the header is not UTF-8 ({e})")))?;
    if !text.starts_with('{') {
        return Err(bad(path, "the header does not start with `{`"));
    }
    let mut parser = serde_json::Deserializer::from_str(text);
    let entries = (&mut parser)
        .deserialize_map(HeaderVisitor)
        .map_err(|e| bad(path, format!("invalid header ({e})")))?;
    parser
        .end()
        .map_err(|e| bad(path, format!("invalid header ({e})")))?;
    let mut infos = entries
        .into_iter()
        .map(|(name, entry)| check_entry(path, name, entry))
        .collect::<Result<Vec<_>>>()?;
    infos.sort_by(|a, b| (a.offset, a.bytes, &a.name).cmp(&(b.offset, b.bytes, &b.name)));
    // The tensors tile the data section: no gap, no overlap, nothing before, nothing after.
    let mut cursor = 0u64;
    for info in &infos {
        if info.offset != cursor {
            return Err(bad(
                path,
                format!(
                    "`{}` starts at data offset {} but the data before it ends at {cursor}: the \
                     tensors must tile the data section without a gap or an overlap",
                    shown(&info.name),
                    info.offset
                ),
            ));
        }
        cursor = cursor
            .checked_add(info.bytes)
            .ok_or_else(|| bad(path, "the data offsets overflow"))?;
    }
    if cursor != data_len {
        return Err(bad(
            path,
            format!(
                "the tensors cover {cursor} data bytes but the file has {data_len} after its \
                 header (a truncated file or trailing bytes)"
            ),
        ));
    }
    Ok(infos)
}

/// Reads and validates the header from the start of a file of `file_len` bytes. Returns the
/// tensors in file order and the offset of the data section (where the reader is left).
fn read_header_from(
    reader: &mut impl Read,
    file_len: u64,
    path: &Path,
) -> Result<(Vec<TensorInfo>, u64)> {
    if file_len < 8 {
        return Err(bad(
            path,
            format!("{file_len} bytes are too few for the 8-byte header length"),
        ));
    }
    let mut prefix = [0u8; 8];
    reader
        .read_exact(&mut prefix)
        .map_err(|e| io_error(path, &e))?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > MAX_HEADER_BYTES {
        return Err(bad(
            path,
            format!("header length {header_len} exceeds the {MAX_HEADER_BYTES} bytes accepted"),
        ));
    }
    let data_start = header_len
        .checked_add(8)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| {
            bad(
                path,
                format!("header length {header_len} does not fit the file of {file_len} bytes"),
            )
        })?;
    // At most `MAX_HEADER_BYTES`, and the file really has these bytes.
    let n = usize::try_from(header_len).map_err(|_| bad(path, "header size"))?;
    let mut header = Vec::new();
    header
        .try_reserve_exact(n)
        .map_err(|_| bad(path, format!("cannot allocate {n} bytes for the header")))?;
    let got = Read::take(&mut *reader, header_len)
        .read_to_end(&mut header)
        .map_err(|e| io_error(path, &e))?;
    if got != n {
        return Err(bad(path, "the file ends inside the header"));
    }
    Ok((
        parse_header(path, &header, file_len - data_start)?,
        data_start,
    ))
}

/// Opens `path` and validates its header; the file is left at the data section, whose offset is
/// the last item of the result.
fn open_validated(path: &Path) -> Result<(File, Vec<TensorInfo>, u64)> {
    let _span = profile::span("header");
    let mut file = File::open(path).map_err(|e| io_error(path, &e))?;
    let file_len = file.metadata().map_err(|e| io_error(path, &e))?.len();
    let (infos, data_start) = read_header_from(&mut file, file_len, path)?;
    Ok((file, infos, data_start))
}

/// Reads the header of a safetensors file without touching the tensor data. The result is sorted
/// by data offset (file order, contiguous from 0); the `__metadata__` entry is not included.
///
/// # Errors
///
/// Fails on I/O errors, on a header that does not follow the format (see the
/// [module docs](self): length, JSON, dtype, shape, offsets, layout, duplicate names) and on a
/// dtype candle has no equivalent for.
pub fn read_header(path: &Path) -> Result<Vec<TensorInfo>> {
    Ok(open_validated(path)?.1)
}

/// A safetensors file whose header has been validated and whose tensors have not been read yet:
/// look at the tensors ([`SafetensorsFile::tensors`]) to decide what to fuse, then
/// [`SafetensorsFile::load`] them.
#[derive(Debug)]
pub struct SafetensorsFile {
    path: PathBuf,
    file: File,
    infos: Vec<TensorInfo>,
    data_start: u64,
}

impl SafetensorsFile {
    /// Opens `path` and validates its header (as [`read_header`] does).
    ///
    /// # Errors
    ///
    /// As [`read_header`].
    pub fn open(path: &Path) -> Result<Self> {
        let (file, infos, data_start) = open_validated(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            infos,
            data_start,
        })
    }

    /// The tensors of the file in file order, as [`read_header`] lists them.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// Reads the tensors onto `device` as `options` say: the tensors of the file by their names
    /// (and the fused tensors of the fusions that happened), read in parallel straight into the
    /// memory of the tensors. Bit exact: the bytes on the device are the bytes of the file.
    ///
    /// # Errors
    ///
    /// Fails on I/O errors (a file that got shorter since it was opened included), when a tensor
    /// cannot be allocated on the device and on invalid fusions (see [`Fusion`]). No tensor is
    /// returned on an error.
    pub fn load(self, device: &Device, options: &LoadOptions) -> Result<RawTensors> {
        let _span = profile::span("load_raw_tensors");
        parallel::read_all(
            &self.file,
            &self.path,
            self.data_start,
            &self.infos,
            device,
            options,
        )
    }
}

/// Loads every tensor of one safetensors file onto `device`.
///
/// The tensors are read straight into the memory of the tensors (shared memory on Metal), by
/// several threads (up to 8; [`THREADS_ENV`]), see [`LoadOptions`] to fuse tensors and to choose
/// the threads.
///
/// # Errors
///
/// Fails on I/O errors, a malformed or truncated file (as [`read_header`]), or when a tensor
/// cannot be created on the device.
pub fn load_raw_tensors(path: &Path, device: &Device) -> Result<RawTensors> {
    load_raw_tensors_with(path, device, &LoadOptions::default())
}

/// [`load_raw_tensors`] with `options`.
///
/// # Errors
///
/// As [`SafetensorsFile::load`] and [`SafetensorsFile::open`].
pub fn load_raw_tensors_with(
    path: &Path,
    device: &Device,
    options: &LoadOptions,
) -> Result<RawTensors> {
    SafetensorsFile::open(path)?.load(device, options)
}

/// The `weight_map` of a `model.safetensors.index.json`: tensor name to shard file name, in file
/// order, with duplicate tensor names rejected.
struct WeightMap(Vec<(String, String)>);

impl<'de> Deserialize<'de> for WeightMap {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = WeightMap;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object of tensor name to shard file name")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<WeightMap, A::Error> {
                let mut pairs: Vec<(String, String)> = Vec::new();
                let mut names: HashSet<String> = HashSet::new();
                while let Some((tensor, shard)) = map.next_entry::<String, String>()? {
                    if !names.insert(tensor.clone()) {
                        return Err(A::Error::custom(format_args!(
                            "duplicate tensor name `{}`",
                            shown(&tensor)
                        )));
                    }
                    pairs.push((tensor, shard));
                }
                Ok(WeightMap(pairs))
            }
        }
        d.deserialize_map(V)
    }
}

/// The part of a `model.safetensors.index.json` the loader reads.
#[derive(Deserialize)]
struct IndexJson {
    weight_map: WeightMap,
}

/// Checks that a shard name of an index is one plain file name of the model directory (no path
/// separator, no `..`, not absolute): `dir.join` of an absolute name would escape the directory.
fn check_shard_name(index_path: &Path, shard: &str) -> Result<()> {
    let mut parts = Path::new(shard).components();
    match (parts.next(), parts.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(Error::Msg(format!(
            "{}: `{}` is not a plain file name in the model directory",
            index_path.display(),
            shown(shard)
        ))),
    }
}

/// Reads and parses the index file (at most [`MAX_INDEX_BYTES`]).
fn read_index(index_path: &Path) -> Result<IndexJson> {
    let file = File::open(index_path).map_err(|e| io_error(index_path, &e))?;
    let mut bytes = Vec::new();
    file.take(MAX_INDEX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| io_error(index_path, &e))?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err(Error::Msg(format!(
            "{}: the index is larger than {MAX_INDEX_BYTES} bytes",
            index_path.display()
        )));
    }
    serde_json::from_slice(&bytes)
        .map_err(|e| Error::Msg(format!("{}: invalid index ({e})", index_path.display())))
}

/// Loads a model directory: `model.safetensors` when it exists, otherwise every shard named in
/// the `weight_map` of `model.safetensors.index.json` (shards in sorted order, each loaded and
/// validated as by [`load_raw_tensors`]).
///
/// The index is checked as well: a shard name must be a plain file name of the directory, the
/// `weight_map` must not be empty or repeat a tensor name, every tensor it lists must exist in
/// the shard it names, and a tensor must not exist in two shards (the names in the headers of the
/// shards are compared: a fusion that took the first copy into a tensor of another name does not
/// hide the second one).
///
/// # Errors
///
/// Fails when neither the file nor a readable index exists, on a malformed or inconsistent index
/// (see above), or on any error of [`load_raw_tensors`].
pub fn load_sharded(dir: &Path, device: &Device) -> Result<RawTensors> {
    load_sharded_with(dir, device, &LoadOptions::default())
}

/// [`load_sharded`] with `options` for every file that it reads (the fusions of
/// [`LoadOptions`] find their parts in one shard each: a fusion whose parts are in different
/// shards does not happen).
///
/// # Errors
///
/// As [`load_sharded`].
pub fn load_sharded_with(dir: &Path, device: &Device, options: &LoadOptions) -> Result<RawTensors> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return load_raw_tensors_with(&single, device, options);
    }
    let index_path = dir.join("model.safetensors.index.json");
    let index = read_index(&index_path)?;
    let mut by_shard: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (tensor, shard) in &index.weight_map.0 {
        check_shard_name(&index_path, shard)?;
        by_shard.entry(shard).or_default().push(tensor);
    }
    if by_shard.is_empty() {
        return Err(Error::Msg(format!(
            "{}: the weight_map lists no tensor",
            index_path.display()
        )));
    }
    let mut all = RawTensors::new();
    // The names in the HEADERS of the shards read so far. The duplicate check is made on them and
    // not only on the names of the result: a fusion replaces its parts by one tensor, and a second
    // copy of a part in another shard (`a.q.weight` twice, the first one fused into `a.qkv.weight`)
    // would not be seen there.
    let mut in_headers: HashSet<String> = HashSet::new();
    for (shard, listed) in by_shard {
        let file = SafetensorsFile::open(&dir.join(shard))?;
        // the tensors of the file (a fusion takes some of them into one tensor of the result)
        let present: HashSet<&str> = file.tensors().iter().map(|t| t.name.as_str()).collect();
        if let Some(missing) = listed.iter().find(|&&name| !present.contains(name)) {
            return Err(Error::Msg(format!(
                "{}: the index maps `{}` to `{}`, which has no such tensor",
                index_path.display(),
                shown(missing),
                shown(shard)
            )));
        }
        let in_two_shards = |name: &str| {
            Error::Msg(format!(
                "{}: tensor `{}` exists in more than one shard (`{}` is one of them)",
                index_path.display(),
                shown(name),
                shown(shard)
            ))
        };
        for tensor in file.tensors() {
            if !in_headers.insert(tensor.name.clone()) {
                return Err(in_two_shards(&tensor.name));
            }
        }
        let tensors = file.load(device, options)?;
        for (name, tensor) in tensors {
            // (a name that a fusion made up and that another shard has as a tensor of its own)
            if all.contains_key(&name) {
                return Err(in_two_shards(&name));
            }
            all.insert(name, tensor);
        }
    }
    Ok(all)
}

/// Removes and returns the tensor `key` (`chime_mlx::take_tensor`).
///
/// # Errors
///
/// Fails with the message ``missing tensor `key` `` when `raw` has no such tensor.
pub fn take(raw: &mut RawTensors, key: &str) -> Result<Tensor> {
    raw.remove(key)
        .ok_or_else(|| Error::Msg(format!("missing tensor `{key}`")))
}

/// Removes and returns the largest magnitude of the values of the tensor `name`, which a load with
/// [`LoadOptions::with_bounds`] computed (infinite when a value is not finite); `None` when the
/// load did not.
pub fn take_bound(raw: &mut RawTensors, name: &str) -> Option<f32> {
    raw.remove(&format!("{name}{BOUND_SUFFIX}"))
        .and_then(|t| t.to_scalar::<f32>().ok())
}

/// The keys of `raw` that name one of `names` inside a layer: `{layer_prefix}.{index}.{name}` with
/// the layer `index` below `layers`, in no particular order.
///
/// `layers` is the layer count of a configuration file, which a hostile pack can set to anything.
/// The walk is over the names that the FILE has, never over the numbers up to the count (a loop
/// `for index in 0..layers` that builds a key per index took minutes and gigabytes for a count of
/// 10^9, before the first error of a load that was bound to fail at the first layer the file
/// lacks): a count of 10^9 costs what the file costs, and a file with fewer layers than the count
/// has fewer keys.
#[must_use]
pub fn layer_keys(
    raw: &RawTensors,
    layer_prefix: &str,
    layers: usize,
    names: &[&str],
) -> Vec<String> {
    let under = format!("{layer_prefix}.");
    raw.keys()
        .filter(|key| {
            let Some((index, name)) = key
                .strip_prefix(under.as_str())
                .and_then(|rest| rest.split_once('.'))
            else {
                return false;
            };
            // (the index as the loops write it: no sign, no leading zeros)
            names.contains(&name)
                && index
                    .parse::<usize>()
                    .is_ok_and(|i| i < layers && i.to_string() == index)
        })
        .cloned()
        .collect()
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
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use safetensors::{Dtype, SafeTensors, tensor::TensorView};

    use super::*;
    use crate::device::testing::devices;

    /// A scratch directory removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "chime-candle-loader-{}-{}-{name}",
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

    /// `layer_keys` names the tensors of the layers that the FILE has below the count, whatever
    /// the count is, and only those the loops would ask for (`{prefix}.{index}.{name}` with the
    /// index written as a loop writes it).
    #[test]
    fn layer_keys_walks_the_names_of_the_file_and_not_the_numbers_up_to_the_count() {
        let mut raw = RawTensors::new();
        for key in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.input_layernorm.weight",
            "model.layers.1.self_attn.q_norm.weight",
            "model.layers.2.input_layernorm.weight",
            "model.layers.10.input_layernorm.weight",
            // not the ones a loop asks for: another name, a spelling of the index that a loop does
            // not write, another prefix, no name at all
            "model.layers.1.mlp.up_proj.weight",
            "model.layers.01.input_layernorm.weight",
            "model.layers.+2.input_layernorm.weight",
            "model.layers.x.input_layernorm.weight",
            "model.layers..input_layernorm.weight",
            "model.layers.1",
            "other.0.input_layernorm.weight",
            "model.norm.weight",
        ] {
            raw.insert(
                key.to_string(),
                Tensor::zeros(1, crate::device::DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let names = ["input_layernorm.weight", "self_attn.q_norm.weight"];
        let keys = |layers: usize| {
            let mut k = layer_keys(&raw, "model.layers", layers, &names);
            k.sort();
            k
        };
        assert!(keys(0).is_empty(), "no layer below a count of 0");
        assert_eq!(keys(1), ["model.layers.0.input_layernorm.weight"]);
        assert_eq!(
            keys(2),
            [
                "model.layers.0.input_layernorm.weight",
                "model.layers.1.input_layernorm.weight",
                "model.layers.1.self_attn.q_norm.weight",
            ]
        );
        // a count beyond the file, up to the largest there is: what the file has
        let all = [
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.input_layernorm.weight",
            "model.layers.1.self_attn.q_norm.weight",
            "model.layers.10.input_layernorm.weight",
            "model.layers.2.input_layernorm.weight",
        ];
        for layers in [11, 1 << 20, 1_000_000_000, usize::MAX] {
            assert_eq!(keys(layers), all, "{layers}");
        }
        // another prefix is another set of layers
        assert_eq!(
            layer_keys(&raw, "other", usize::MAX, &names),
            ["other.0.input_layernorm.weight"]
        );
    }

    /// One tensor of a test file: name, dtype, shape, bytes.
    type Written = (String, Dtype, Vec<usize>, Vec<u8>);

    /// Bytes of `n` pseudo-random elements of `elem` bytes (no NaN / Inf patterns for floats:
    /// the exponent bits are masked away by construction of small integers).
    fn pattern(n: usize, elem: usize, seed: u8) -> Vec<u8> {
        (0..n * elem)
            .map(|i| match (elem, i % elem) {
                // keep f16 / bf16 / f32 values finite: top byte of the little-endian value small
                (2 | 4 | 8, last) if last == elem - 1 => 0x3c,
                _ => u8::try_from((i * 31 + usize::from(seed) * 7) % 251).unwrap(),
            })
            .collect()
    }

    /// Writes `specs` (name, dtype, shape, bytes per element) with the `safetensors` crate.
    fn write_specs(path: &Path, specs: &[(&str, Dtype, Vec<usize>, usize)]) -> Vec<Written> {
        let tensors: Vec<Written> = specs
            .iter()
            .enumerate()
            .map(|(i, (n, d, s, e))| {
                let numel: usize = s.iter().product();
                (
                    (*n).to_string(),
                    *d,
                    s.clone(),
                    pattern(numel, *e, u8::try_from(i).unwrap()),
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

    fn write_sample(path: &Path) -> Vec<Written> {
        write_specs(
            path,
            &[
                ("w.u32", Dtype::U32, vec![3, 5], 4),
                ("w.f16", Dtype::F16, vec![2, 7], 2),
                ("w.bf16", Dtype::BF16, vec![4], 2),
                ("w.f32", Dtype::F32, vec![2, 2, 3], 4),
                ("w.i32", Dtype::I32, vec![6], 4),
                ("w.u8", Dtype::U8, vec![9], 1),
                ("w.empty", Dtype::F16, vec![0, 4], 2),
            ],
        )
    }

    /// The file's tensors, loaded on every device, equal `written` in shape, dtype and bytes
    /// (compared through candle's own writer and the `safetensors` crate's reader).
    fn assert_loads_bit_exactly(dir: &Scratch, path: &Path, written: &[Written]) {
        for device in devices() {
            let raw = load_raw_tensors(path, &device).unwrap();
            assert_eq!(raw.len(), written.len());
            let host: HashMap<String, Tensor> = raw
                .iter()
                .map(|(k, t)| {
                    assert!(t.device().same_device(&device), "{k} device");
                    (k.clone(), t.to_device(&Device::Cpu).unwrap())
                })
                .collect();
            let back = dir.join(&format!(
                "back-{}.safetensors",
                crate::device::name(&device)
            ));
            candle_core::safetensors::save(&host, &back).unwrap();
            let bytes = std::fs::read(&back).unwrap();
            let st = SafeTensors::deserialize(&bytes).unwrap();
            for (name, dtype, shape, data) in written {
                let view = st.tensor(name).unwrap();
                assert_eq!(view.dtype(), *dtype, "{name} dtype");
                assert_eq!(view.shape(), shape.as_slice(), "{name} shape");
                assert_eq!(
                    view.data(),
                    data.as_slice(),
                    "{name} bytes on {}",
                    crate::device::name(&device)
                );
            }
        }
    }

    fn view(data: &[u8; 2]) -> TensorView<'_> {
        TensorView::new(Dtype::U8, vec![2], data).unwrap()
    }

    /// A file with exactly this header text (no padding) and data.
    fn raw_file(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// The error of a file that must be rejected, asserted equal for both entry points.
    fn error_of(path: &Path) -> String {
        let a = read_header(path).unwrap_err().to_string();
        let b = load_raw_tensors(path, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert_eq!(a, b, "read_header and load_raw_tensors disagree");
        a
    }

    #[test]
    fn header_lists_every_tensor_in_file_order() {
        let dir = Scratch::new("header");
        let path = dir.join("m.safetensors");
        let written = write_sample(&path);
        let infos = read_header(&path).unwrap();
        assert_eq!(infos.len(), written.len());
        // the tensors tile the data section
        let mut cursor = 0;
        for info in &infos {
            assert_eq!(info.offset, cursor, "{}", info.name);
            cursor += info.bytes;
        }
        let u32_info = infos.iter().find(|i| i.name == "w.u32").unwrap();
        assert_eq!(
            (u32_info.dtype, u32_info.shape.clone(), u32_info.bytes),
            (DType::U32, vec![3, 5], 60)
        );
    }

    #[test]
    fn tensors_load_bit_exactly_on_every_device() {
        let dir = Scratch::new("exact");
        let path = dir.join("m.safetensors");
        let written = write_sample(&path);
        assert_loads_bit_exactly(&dir, &path, &written);
    }

    #[test]
    fn zero_size_tensors_scalars_and_odd_dtypes_load_bit_exactly() {
        let dir = Scratch::new("odd");
        let path = dir.join("m.safetensors");
        let written = write_specs(
            &path,
            &[
                ("scalar", Dtype::F32, vec![], 4),
                ("i16", Dtype::I16, vec![3], 2),
                ("i64", Dtype::I64, vec![2], 8),
                ("f64", Dtype::F64, vec![2, 1], 8),
                ("empty.a", Dtype::U32, vec![0], 4),
                ("empty.b", Dtype::F16, vec![5, 0, 3], 2),
                ("empty.c", Dtype::U8, vec![0, 0], 1),
                ("empty.d", Dtype::I64, vec![0, 7], 8),
            ],
        );
        assert_loads_bit_exactly(&dir, &path, &written);
    }

    #[test]
    fn take_reports_the_missing_key() {
        let mut raw = RawTensors::new();
        let err = take(&mut raw, "model.norm.weight").unwrap_err().to_string();
        assert!(err.contains("missing tensor `model.norm.weight`"), "{err}");
    }

    #[test]
    fn truncated_and_corrupt_files_are_errors_not_panics() {
        let dir = Scratch::new("corrupt");
        let path = dir.join("m.safetensors");
        write_sample(&path);
        let bytes = std::fs::read(&path).unwrap();
        let cut = dir.join("cut.safetensors");
        std::fs::write(&cut, &bytes[..bytes.len() - 5]).unwrap();
        assert!(
            read_header(&cut).is_err(),
            "data range beyond the file must be rejected"
        );
        let junk = dir.join("junk.safetensors");
        std::fs::write(&junk, b"not a safetensors file at all").unwrap();
        assert!(read_header(&junk).is_err());
        assert!(load_raw_tensors(&junk, &Device::Cpu).is_err());
        assert!(load_raw_tensors(&dir.join("absent.safetensors"), &Device::Cpu).is_err());
        // a directory (opening it works on Unix, reading it does not) and an empty file
        assert!(read_header(&dir.0).is_err());
        assert!(load_raw_tensors(&dir.0, &Device::Cpu).is_err());
        let empty = dir.join("empty.safetensors");
        std::fs::write(&empty, b"").unwrap();
        assert!(read_header(&empty).is_err());
    }

    /// The overflow the review found: the element count fits in a `u64` but its size in bytes does
    /// not (it used to panic in debug builds and to wrap, and so possibly to pass, in release).
    #[test]
    fn a_size_in_bytes_that_overflows_is_an_error() {
        let dir = Scratch::new("overflow");
        let path = dir.join("m.safetensors");
        // (shape, dtype, does the `safetensors` crate accept it?)
        for (shape, dtype, crate_accepts) in [
            ("[4611686018427387904]", "F32", false),
            ("[4611686018427387904]", "F64", false),
            ("[2305843009213693952]", "F64", false),
            ("[4294967296, 4294967296]", "U8", false),
            ("[4294967296, 4294967296, 0]", "U8", false),
            ("[18446744073709551615]", "U8", false),
            ("[18446744073709551616]", "U8", false),
            // the crate multiplies left to right and stops at the zero; candle would overflow
            // computing the strides of this shape, so the loader refuses it
            ("[0, 4294967296, 4294967296]", "U8", true),
        ] {
            let header =
                format!(r#"{{"t":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,0]}}}}"#);
            raw_file(&path, &header, &[]);
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(
                SafeTensors::deserialize(&bytes).is_ok(),
                crate_accepts,
                "{shape} {dtype}: the crate's verdict"
            );
            let msg = error_of(&path);
            assert!(msg.contains("malformed safetensors file"), "{shape}: {msg}");
        }
    }

    #[test]
    fn the_header_must_be_sound_before_anything_is_read() {
        let dir = Scratch::new("header-rules");
        let path = dir.join("m.safetensors");
        let t = r#""a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}"#;
        let data = [1u8, 2, 3, 4];
        let many_dims = format!(
            r#"{{"a":{{"dtype":"U8","shape":[{}4],"data_offsets":[0,4]}}}}"#,
            "1,".repeat(MAX_RANK)
        );
        let cases: Vec<(String, Vec<u8>, &str)> = vec![
            (format!("{{{t}}}"), data.to_vec(), ""),
            (format!("{{{t}}}"), vec![1, 2, 3], "cover 4 data bytes"),
            (format!("{{{t}}}"), vec![1, 2, 3, 4, 5], "trailing bytes"),
            (
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[1,5]}}"#.to_string(),
                vec![0, 1, 2, 3, 4],
                "starts at data offset 1",
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[4,0]}}"#.to_string(),
                data.to_vec(),
                "data range 4..0",
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,3]}}"#.to_string(),
                data.to_vec(),
                "data range 0..3",
            ),
            (
                format!("{{{t},{t}}}"),
                data.to_vec(),
                "duplicate tensor name",
            ),
            (
                format!(r#"{{{t},"__metadata__":{{"a":1}}}}"#),
                data.to_vec(),
                "invalid header",
            ),
            (
                format!(r#"{{{t},"__metadata__":{{}},"__metadata__":null}}"#),
                data.to_vec(),
                "duplicate field",
            ),
            (format!(" {{{t}}}"), data.to_vec(), "does not start with"),
            (format!("{{{t}}} x"), data.to_vec(), "invalid header"),
            (
                r#"{"a":{"dtype":"I8","shape":[4],"data_offsets":[0,4]}}"#.to_string(),
                data.to_vec(),
                "unsupported safetensors dtype `I8`",
            ),
            (many_dims, data.to_vec(), "33 dimensions"),
            (
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":1}}"#.to_string(),
                data.to_vec(),
                "unknown field `x`",
            ),
        ];
        for (header, body, expect) in &cases {
            raw_file(&path, header, body);
            if expect.is_empty() {
                let raw = load_raw_tensors(&path, &Device::Cpu).unwrap();
                assert_eq!(raw["a"].to_vec1::<u8>().unwrap(), data);
            } else {
                let msg = error_of(&path);
                assert!(msg.contains(expect), "`{header}`: {msg}");
            }
        }
        // a header length that does not fit the file, the cap, a file shorter than the prefix
        std::fs::write(&path, 1000u64.to_le_bytes()).unwrap();
        assert!(error_of(&path).contains("does not fit the file"));
        std::fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
        assert!(error_of(&path).contains("exceeds the 100000000 bytes"));
        std::fs::write(&path, [1u8, 2, 3]).unwrap();
        assert!(error_of(&path).contains("too few"));
        std::fs::write(&path, b"").unwrap();
        assert!(error_of(&path).contains("too few"));
        // the empty header is a valid file without tensors, and any data after it is not
        raw_file(&path, "{}", &[]);
        assert!(load_raw_tensors(&path, &Device::Cpu).unwrap().is_empty());
        raw_file(&path, "{}", &[0]);
        assert!(error_of(&path).contains("trailing bytes"));
    }

    #[test]
    fn sharded_index_merges_the_shards() {
        let dir = Scratch::new("sharded");
        let a = [1u8, 2, 3, 4];
        let b = [5u8, 6, 7, 8, 9, 10, 11, 12];
        let va = [(
            "a".to_string(),
            TensorView::new(Dtype::U8, vec![4], &a).unwrap(),
        )];
        let vb = [(
            "b".to_string(),
            TensorView::new(Dtype::U8, vec![8], &b).unwrap(),
        )];
        safetensors::serialize_to_file(va, None, &dir.join("model-00001-of-00002.safetensors"))
            .unwrap();
        safetensors::serialize_to_file(vb, None, &dir.join("model-00002-of-00002.safetensors"))
            .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let raw = load_sharded(&dir.0, &Device::Cpu).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw["b"].to_vec1::<u8>().unwrap(), b);
        // A single file wins over an index.
        let single = [[1u8, 1]; 1].concat();
        let v = [(
            "only".to_string(),
            TensorView::new(Dtype::U8, vec![2], &single).unwrap(),
        )];
        safetensors::serialize_to_file(v, None, &dir.join("model.safetensors")).unwrap();
        let raw = load_sharded(&dir.0, &Device::Cpu).unwrap();
        assert_eq!(raw.keys().collect::<Vec<_>>(), vec!["only"]);
        assert!(load_sharded(&Scratch::new("empty").0, &Device::Cpu).is_err());
    }

    #[test]
    fn a_sharded_load_fuses_inside_a_shard_and_checks_the_index_against_the_files() {
        fn tensor(data: &[u8], n: usize) -> TensorView<'_> {
            TensorView::new(Dtype::U8, vec![n, 4], data).unwrap()
        }
        let dir = Scratch::new("sharded-fuse");
        let rows = |seed: u8, n: usize| -> Vec<u8> {
            (0..n * 4).map(|i| seed.wrapping_add(i as u8)).collect()
        };
        let (q, k, v, o) = (rows(1, 8), rows(2, 4), rows(3, 4), rows(4, 2));
        safetensors::serialize_to_file(
            [
                ("a.q.weight".to_string(), tensor(&q, 8)),
                ("a.k.weight".to_string(), tensor(&k, 4)),
                ("a.v.weight".to_string(), tensor(&v, 4)),
            ],
            None,
            &dir.join("one.safetensors"),
        )
        .unwrap();
        safetensors::serialize_to_file(
            [("b.o.weight".to_string(), tensor(&o, 2))],
            None,
            &dir.join("two.safetensors"),
        )
        .unwrap();
        let index = |map: &str| {
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                format!(r#"{{"weight_map":{{{map}}}}}"#),
            )
            .unwrap();
        };
        index(
            r#""a.q.weight":"one.safetensors","a.k.weight":"one.safetensors","a.v.weight":"one.safetensors","b.o.weight":"two.safetensors""#,
        );
        let fuse = LoadOptions::new().fuse([Fusion::new(
            "a.qkv.weight",
            ["a.q.weight", "a.k.weight", "a.v.weight"],
        )]);
        let raw = load_sharded_with(&dir.0, &Device::Cpu, &fuse).unwrap();
        let mut names: Vec<_> = raw.keys().cloned().collect();
        names.sort();
        assert_eq!(names, ["a.qkv.weight", "b.o.weight"]);
        let want: Vec<u8> = [q.clone(), k.clone(), v.clone()].concat();
        assert_eq!(
            raw["a.qkv.weight"]
                .flatten_all()
                .unwrap()
                .to_vec1::<u8>()
                .unwrap(),
            want
        );
        // the index is still checked against the tensors of the files, not of the result
        index(r#""a.q.weight":"one.safetensors","zzz":"one.safetensors""#);
        let e = load_sharded_with(&dir.0, &Device::Cpu, &fuse)
            .unwrap_err()
            .to_string();
        assert!(e.contains("which has no such tensor"), "{e}");
        // a fusion whose parts are in different shards does not happen
        index(
            r#""a.q.weight":"one.safetensors","a.k.weight":"one.safetensors","a.v.weight":"one.safetensors","b.o.weight":"two.safetensors""#,
        );
        let across =
            LoadOptions::new().fuse([Fusion::new("x.weight", ["a.q.weight", "b.o.weight"])]);
        let raw = load_sharded_with(&dir.0, &Device::Cpu, &across).unwrap();
        assert_eq!(raw.len(), 4);
    }

    /// A tensor that two shards hold is an error also when a fusion took the first copy: the first
    /// shard's `a.q.weight` is read into `a.qkv.weight`, the result has no tensor of that name any
    /// more, and a check on the names of the result alone let a stray second `a.q.weight` of
    /// another shard through (the load went on with the fused copy and ignored the other one).
    #[test]
    fn a_tensor_that_two_shards_hold_is_an_error_also_when_a_fusion_took_the_first_copy() {
        fn tensor(data: &[u8], n: usize) -> TensorView<'_> {
            TensorView::new(Dtype::U8, vec![n, 4], data).unwrap()
        }
        let dir = Scratch::new("sharded-duplicate");
        let rows = |seed: u8, n: usize| -> Vec<u8> {
            (0..n * 4).map(|i| seed.wrapping_add(i as u8)).collect()
        };
        let (q, k, v, o, stray) = (rows(1, 8), rows(2, 4), rows(3, 4), rows(4, 2), rows(9, 8));
        safetensors::serialize_to_file(
            [
                ("a.q.weight".to_string(), tensor(&q, 8)),
                ("a.k.weight".to_string(), tensor(&k, 4)),
                ("a.v.weight".to_string(), tensor(&v, 4)),
            ],
            None,
            &dir.join("one.safetensors"),
        )
        .unwrap();
        // the second shard holds `b.o.weight` and, unlisted by the index, a second `a.q.weight`
        safetensors::serialize_to_file(
            [
                ("a.q.weight".to_string(), tensor(&stray, 8)),
                ("b.o.weight".to_string(), tensor(&o, 2)),
            ],
            None,
            &dir.join("two.safetensors"),
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a.q.weight":"one.safetensors","a.k.weight":"one.safetensors","a.v.weight":"one.safetensors","b.o.weight":"two.safetensors"}}"#,
        )
        .unwrap();
        let fuse = LoadOptions::new().fuse([Fusion::new(
            "a.qkv.weight",
            ["a.q.weight", "a.k.weight", "a.v.weight"],
        )]);
        for (what, result) in [
            ("no options", load_sharded(&dir.0, &Device::Cpu)),
            (
                "with the fusion",
                load_sharded_with(&dir.0, &Device::Cpu, &fuse),
            ),
        ] {
            let e = result.expect_err(what).to_string();
            assert!(
                e.contains("a.q.weight") && e.contains("more than one shard"),
                "{what}: {e}"
            );
        }
        // a second shard without the stray copy loads, fused or not
        safetensors::serialize_to_file(
            [("b.o.weight".to_string(), tensor(&o, 2))],
            None,
            &dir.join("two.safetensors"),
        )
        .unwrap();
        assert_eq!(load_sharded(&dir.0, &Device::Cpu).unwrap().len(), 4);
        assert_eq!(
            load_sharded_with(&dir.0, &Device::Cpu, &fuse)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn a_hostile_or_inconsistent_index_is_an_error() {
        let dir = Scratch::new("index");
        let (a, b) = ([1u8, 2], [3u8, 4]);
        let write = |file: &str, tensors: Vec<(String, TensorView<'_>)>| {
            safetensors::serialize_to_file(tensors, None, &dir.join(file)).unwrap();
        };
        write("one.safetensors", vec![("a".to_string(), view(&a))]);
        write("two.safetensors", vec![("b".to_string(), view(&b))]);
        // `clash` holds a second copy of `a`
        write(
            "clash.safetensors",
            vec![("a".to_string(), view(&b)), ("c".to_string(), view(&b))],
        );
        let load = |index: &str| {
            std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
            load_sharded(&dir.0, &Device::Cpu)
        };
        let ok = load(r#"{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}"#).unwrap();
        assert_eq!(ok.len(), 2);
        for (index, expect) in [
            (r#"{"weight_map":{}}"#, "lists no tensor"),
            (r"{}", "missing field `weight_map`"),
            (r#"{"weight_map":[]}"#, "invalid index"),
            (r#"{"weight_map":{"a":5}}"#, "invalid index"),
            (
                r#"{"weight_map":{"a":"one.safetensors","a":"two.safetensors"}}"#,
                "duplicate tensor",
            ),
            (
                r#"{"weight_map":{"a":"../one.safetensors"}}"#,
                "not a plain file name",
            ),
            (
                r#"{"weight_map":{"a":"/etc/hosts"}}"#,
                "not a plain file name",
            ),
            (
                r#"{"weight_map":{"a":"sub/one.safetensors"}}"#,
                "not a plain file name",
            ),
            (r#"{"weight_map":{"a":""}}"#, "not a plain file name"),
            (r#"{"weight_map":{"a":".."}}"#, "not a plain file name"),
            (
                r#"{"weight_map":{"zzz":"one.safetensors"}}"#,
                "which has no such tensor",
            ),
            (
                r#"{"weight_map":{"a":"absent.safetensors"}}"#,
                "absent.safetensors",
            ),
            (
                r#"{"weight_map":{"a":"one.safetensors","c":"clash.safetensors"}}"#,
                "more than one shard",
            ),
            ("not json", "invalid index"),
        ] {
            let msg = load(index).unwrap_err().to_string();
            assert!(msg.contains(expect), "{index}: {msg}");
        }
        // an index with a value nested a million levels deep in a field the loader ignores is
        // parsed (or refused) without exhausting the stack
        let nested = format!(
            r#"{{"weight_map":{{"a":"one.safetensors"}},"x":{}{}}}"#,
            "[".repeat(1_000_000),
            "]".repeat(1_000_000)
        );
        let _ = load(&nested);
        // an index above the size cap is refused without parsing it
        let big = format!(
            r#"{{"weight_map":{{"a":"one.safetensors"}},"pad":"{}"}}"#,
            " ".repeat(usize::try_from(MAX_INDEX_BYTES).unwrap())
        );
        assert!(load(&big).unwrap_err().to_string().contains("larger than"));
    }
}
