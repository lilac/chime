//! Tensor/JSON plumbing shared by the group dumpers.

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Display,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::{Map, Value};

/// `Result<T, impl Display>` -> `anyhow::Result<T>` (mlx-rs / chime errors are not
/// `std::error::Error` friendly).
pub trait X<T> {
    fn x(self) -> Result<T>;
}
impl<T, E: Display> X<T> for std::result::Result<T, E> {
    fn x(self) -> Result<T> {
        self.map_err(|e| anyhow!("{e}"))
    }
}

pub enum Data {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

/// One golden group's real-engine output: `<name>.safetensors` + `<name>.json`.
pub struct GroupOut {
    pub name: String,
    pub tensors: BTreeMap<String, Tensor>,
    pub json: Map<String, Value>,
}

impl GroupOut {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            tensors: BTreeMap::new(),
            json: Map::new(),
        }
    }

    /// Any float MLX array -> f32 tensor with the array's own shape.
    pub fn put(&mut self, key: &str, a: &Array) -> Result<()> {
        let (shape, v) = to_f32(a)?;
        self.put_f32(key, shape, v);
        Ok(())
    }

    /// Reshape first (e.g. drop the batch axis), then store as f32.
    pub fn put_as(&mut self, key: &str, a: &Array, shape: &[i32]) -> Result<()> {
        let r = a.reshape(shape).x()?;
        self.put(key, &r)
    }

    pub fn put_f32(&mut self, key: &str, shape: Vec<usize>, v: Vec<f32>) {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{key}");
        let prev = self.tensors.insert(
            key.to_string(),
            Tensor {
                shape,
                data: Data::F32(v),
            },
        );
        assert!(prev.is_none(), "duplicate tensor {key}");
    }

    pub fn put_i32(&mut self, key: &str, shape: Vec<usize>, v: Vec<i32>) {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{key}");
        let prev = self.tensors.insert(
            key.to_string(),
            Tensor {
                shape,
                data: Data::I32(v),
            },
        );
        assert!(prev.is_none(), "duplicate tensor {key}");
    }

    pub fn set(&mut self, key: &str, v: Value) {
        self.json.insert(key.to_string(), v);
    }

    /// Writes the files; returns `(n_tensors, bytes_of_safetensors)`.
    pub fn save(&self, dir: &Path) -> Result<(usize, u64)> {
        fs::create_dir_all(dir)?;
        let mut bytes = 0;
        if !self.tensors.is_empty() {
            let bufs: Vec<(&String, StDtype, &Vec<usize>, Vec<u8>)> = self
                .tensors
                .iter()
                .map(|(k, t)| match &t.data {
                    Data::F32(v) => (
                        k,
                        StDtype::F32,
                        &t.shape,
                        v.iter().flat_map(|f| f.to_le_bytes()).collect(),
                    ),
                    Data::I32(v) => (
                        k,
                        StDtype::I32,
                        &t.shape,
                        v.iter().flat_map(|f| f.to_le_bytes()).collect(),
                    ),
                })
                .collect();
            let mut views = Vec::with_capacity(bufs.len());
            for (k, dt, shape, b) in &bufs {
                views.push((
                    k.as_str(),
                    TensorView::new(*dt, (*shape).clone(), b).map_err(|e| anyhow!("{k}: {e}"))?,
                ));
            }
            let path = dir.join(format!("{}.safetensors", self.name));
            safetensors::serialize_to_file(views, None, &path).map_err(|e| anyhow!("{e}"))?;
            bytes = fs::metadata(&path)?.len();
        }
        let mut doc = Map::new();
        doc.insert("group".into(), Value::String(self.name.clone()));
        doc.insert(
            "engine".into(),
            Value::String("real Rust-MLX engine (oracle tree, see manifest.json)".into()),
        );
        let tensors: Map<String, Value> = self
            .tensors
            .iter()
            .map(|(k, t)| {
                (
                    k.clone(),
                    serde_json::json!({"shape": t.shape, "stored_dtype": match t.data { Data::F32(_) => "float32", Data::I32(_) => "int32" }}),
                )
            })
            .collect();
        doc.insert("tensors".into(), Value::Object(tensors));
        for (k, v) in &self.json {
            doc.insert(k.clone(), v.clone());
        }
        fs::write(
            dir.join(format!("{}.json", self.name)),
            serde_json::to_vec_pretty(&Value::Object(doc))?,
        )?;
        Ok((self.tensors.len(), bytes))
    }
}

/// Any float/int MLX array -> `(shape, f32 values)` (f16 -> f32 is exact).
pub fn to_f32(a: &Array) -> Result<(Vec<usize>, Vec<f32>)> {
    let c = a.as_dtype(Dtype::Float32).x()?.contiguous().x()?;
    c.eval().x()?;
    let shape: Vec<usize> = c.shape().iter().map(|&d| d as usize).collect();
    Ok((shape, c.as_slice::<f32>().to_vec()))
}

pub fn to_f32_vec(a: &Array) -> Result<Vec<f32>> {
    Ok(to_f32(a)?.1)
}

/// Bit patterns of the f32 conversion (for bitwise-equality checks between two arrays).
pub fn bits_equal(a: &Array, b: &Array) -> Result<bool> {
    let (sa, va) = to_f32(a)?;
    let (sb, vb) = to_f32(b)?;
    Ok(sa == sb
        && va.len() == vb.len()
        && va.iter().zip(&vb).all(|(x, y)| x.to_bits() == y.to_bits()))
}

pub fn to_i32_vec(a: &Array) -> Result<Vec<i32>> {
    let c = a.as_dtype(Dtype::Int32).x()?.contiguous().x()?;
    c.eval().x()?;
    Ok(c.as_slice::<i32>().to_vec())
}

/// Top-k by value descending, ties by lower index first (the goldens' documented tie rule).
pub fn topk_sorted(lp: &[f32], k: usize) -> (Vec<i32>, Vec<f32>) {
    let mut idx: Vec<usize> = (0..lp.len()).collect();
    idx.sort_by(|&a, &b| {
        lp[b]
            .partial_cmp(&lp[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    (
        idx.iter().map(|&i| i as i32).collect(),
        idx.iter().map(|&i| lp[i]).collect(),
    )
}

pub fn fl(x: f32) -> Value {
    serde_json::Number::from_f64(f64::from(x)).map_or(Value::Null, Value::Number)
}

// ------------------------------------------------------------------------------------------ golden
// inputs
pub struct Golden {
    pub dir: PathBuf,
}

impl Golden {
    pub fn json(&self, group: &str) -> Result<Value> {
        let p = self.dir.join(format!("{group}.json"));
        serde_json::from_slice(&fs::read(&p).with_context(|| p.display().to_string())?)
            .with_context(|| p.display().to_string())
    }

    /// All tensors of `<group>.safetensors` as MLX arrays (dtype preserved: f32 / i32 / f16).
    pub fn tensors(&self, group: &str) -> Result<HashMap<String, Array>> {
        let p = self.dir.join(format!("{group}.safetensors"));
        Array::load_safetensors(&p).map_err(|e| anyhow!("{}: {e}", p.display()))
    }
}

pub fn get<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key)
        .ok_or_else(|| anyhow!("missing JSON key `{key}`"))
}

pub fn as_u32s(v: &Value) -> Result<Vec<u32>> {
    v.as_array()
        .ok_or_else(|| anyhow!("expected array"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| anyhow!("expected u32, got {x}"))
        })
        .collect()
}

pub fn as_f32s(v: &Value) -> Result<Vec<f32>> {
    v.as_array()
        .ok_or_else(|| anyhow!("expected array"))?
        .iter()
        .map(|x| {
            // the goldens store f32-exact doubles; the cast back is exact
            x.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| anyhow!("expected number, got {x}"))
        })
        .collect()
}

pub fn as_strs(v: &Value) -> Result<Vec<String>> {
    v.as_array()
        .ok_or_else(|| anyhow!("expected array"))?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .ok_or_else(|| anyhow!("expected string, got {x}"))
        })
        .collect()
}

pub fn as_usize(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| anyhow!("expected usize, got {v}"))
}

pub fn ids_i32(ids: &[u32]) -> Vec<i32> {
    ids.iter().map(|&i| i as i32).collect()
}
