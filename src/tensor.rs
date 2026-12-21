//! Pure-Rust N-dimensional `f32` tensor with PyTorch-compatible semantics.

use std::fmt;

/// Deterministic xorshift64* PRNG with Box-Muller Gaussian sampling.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform float in `(0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Row-major contiguous N-dimensional `f32` tensor.
#[derive(Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, len={})", self.shape, self.data.len())
    }
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    let ndim = a.len().max(b.len());
    let mut out = vec![1; ndim];
    for i in 0..ndim {
        let da = if i < ndim - a.len() {
            1
        } else {
            a[i - (ndim - a.len())]
        };
        let db = if i < ndim - b.len() {
            1
        } else {
            b[i - (ndim - b.len())]
        };
        assert!(
            da == db || da == 1 || db == 1,
            "Cannot broadcast shapes {a:?} and {b:?}"
        );
        out[i] = if da == 1 { db } else { da };
    }
    out
}

fn broadcast_strides(shape: &[usize], target_ndim: usize) -> Vec<usize> {
    let raw = compute_strides(shape);
    let pad = target_ndim - shape.len();
    let mut out = vec![0; target_ndim];
    for i in 0..shape.len() {
        out[pad + i] = if shape[i] == 1 { 0 } else { raw[i] };
    }
    out
}

fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

impl Tensor {
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected,
            "Data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            expected
        );
        Self { data, shape }
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![0.0; n],
            shape: shape.to_vec(),
        }
    }

    pub fn ones(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![1.0; n],
            shape: shape.to_vec(),
        }
    }

    pub fn full(shape: &[usize], value: f32) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![value; n],
            shape: shape.to_vec(),
        }
    }

    pub fn randn(shape: &[usize], rng: &mut Rng) -> Self {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| rng.next_normal()).collect();
        Self {
            data,
            shape: shape.to_vec(),
        }
    }

    pub fn randn_scaled(shape: &[usize], std: f32, rng: &mut Rng) -> Self {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| rng.next_normal() * std).collect();
        Self {
            data,
            shape: shape.to_vec(),
        }
    }

    pub fn linspace(start: f32, end: f32, steps: usize) -> Self {
        assert!(steps >= 1, "linspace requires steps >= 1");
        if steps == 1 {
            return Self::from_vec(vec![start], vec![1]);
        }
        let step = (end - start) / (steps - 1) as f32;
        let mut data = Vec::with_capacity(steps);
        for i in 0..steps {
            if i == steps - 1 {
                data.push(end);
            } else {
                data.push(start + i as f32 * step);
            }
        }
        Self::from_vec(data, vec![steps])
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Self {
        let expected: usize = new_shape.iter().product();
        assert_eq!(
            self.data.len(),
            expected,
            "Cannot reshape {:?} into {:?}",
            self.shape,
            new_shape
        );
        Self {
            data: self.data.clone(),
            shape: new_shape.to_vec(),
        }
    }

    pub fn unsqueeze(&self, dim: usize) -> Self {
        assert!(dim <= self.shape.len(), "unsqueeze dim out of bounds");
        let mut shape = self.shape.clone();
        shape.insert(dim, 1);
        Self {
            data: self.data.clone(),
            shape,
        }
    }

    pub fn permute(&self, order: &[usize]) -> Self {
        assert_eq!(order.len(), self.shape.len(), "permute rank mismatch");
        let mut axes = order.to_vec();
        axes.sort_unstable();
        assert!(axes.into_iter().eq(0..order.len()), "invalid permutation");
        let new_shape: Vec<usize> = order.iter().map(|&d| self.shape[d]).collect();
        let old_strides = compute_strides(&self.shape);
        let new_strides = compute_strides(&new_shape);
        let total = self.data.len();
        let mut out = vec![0.0; total];
        let ndim = new_shape.len();

        for (out_idx, val) in out.iter_mut().enumerate() {
            let mut rem = out_idx;
            let mut in_idx = 0;
            for d in 0..ndim {
                let coord = rem / new_strides[d];
                rem %= new_strides[d];
                in_idx += coord * old_strides[order[d]];
            }
            *val = self.data[in_idx];
        }
        Self {
            data: out,
            shape: new_shape,
        }
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        let mut order: Vec<usize> = (0..self.shape.len()).collect();
        order.swap(dim0, dim1);
        self.permute(&order)
    }

    /// Broadcast this tensor to `target_shape`.
    pub fn expand(&self, target_shape: &[usize]) -> Self {
        assert!(
            target_shape.len() >= self.shape.len(),
            "expand target rank < tensor rank"
        );
        let out_shape = broadcast_shapes(&self.shape, target_shape);
        assert_eq!(
            out_shape, target_shape,
            "Cannot expand {:?} to {:?}",
            self.shape, target_shape
        );
        let strides = broadcast_strides(&self.shape, target_shape.len());
        let out_strides = compute_strides(target_shape);
        let total: usize = target_shape.iter().product();
        let mut out = vec![0.0; total];
        for (idx, v) in out.iter_mut().enumerate() {
            let mut rem = idx;
            let mut src = 0;
            for d in 0..target_shape.len() {
                let c = rem / out_strides[d];
                rem %= out_strides[d];
                src += c * strides[d];
            }
            *v = self.data[src];
        }
        Self {
            data: out,
            shape: target_shape.to_vec(),
        }
    }

    /// Slice along axis `dim` for range `start..end`.
    pub fn slice_axis(&self, dim: usize, start: usize, end: usize) -> Self {
        assert!(dim < self.shape.len(), "slice dim out of bounds");
        assert!(
            start <= end && end <= self.shape[dim],
            "Invalid slice {start}..{end} for dim {} of shape {:?}",
            dim,
            self.shape
        );
        let outer: usize = self.shape[..dim].iter().product();
        let inner: usize = self.shape[dim + 1..].iter().product();
        let old_axis = self.shape[dim];
        let new_axis = end - start;
        let mut new_shape = self.shape.clone();
        new_shape[dim] = new_axis;
        let mut out = Vec::with_capacity(outer * new_axis * inner);
        for o in 0..outer {
            let base = o * old_axis * inner;
            let s = base + start * inner;
            let e = base + end * inner;
            out.extend_from_slice(&self.data[s..e]);
        }
        Self {
            data: out,
            shape: new_shape,
        }
    }

    /// Index a single position along `dim`, removing that dimension.
    pub fn select(&self, dim: usize, index: usize) -> Self {
        let sliced = self.slice_axis(dim, index, index + 1);
        let mut shape = sliced.shape;
        shape.remove(dim);
        Self {
            data: sliced.data,
            shape,
        }
    }

    /// Split tensor evenly into `chunks` along `dim`.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Vec<Self> {
        assert!(
            chunks > 0 && self.shape[dim].is_multiple_of(chunks),
            "Axis {} (len {}) not divisible by {}",
            dim,
            self.shape[dim],
            chunks
        );
        let step = self.shape[dim] / chunks;
        (0..chunks)
            .map(|i| self.slice_axis(dim, i * step, (i + 1) * step))
            .collect()
    }

    /// Concatenate tensors along `dim`.
    pub fn cat(tensors: &[&Self], dim: usize) -> Self {
        assert!(!tensors.is_empty(), "cat requires at least one tensor");
        let first = tensors[0];
        let ndim = first.shape.len();
        assert!(dim < ndim, "cat dim out of bounds");
        let mut total_axis = 0;
        for t in tensors {
            assert_eq!(t.shape.len(), ndim, "cat rank mismatch");
            for d in 0..ndim {
                if d != dim {
                    assert_eq!(t.shape[d], first.shape[d], "cat shape mismatch at dim {d}");
                }
            }
            total_axis += t.shape[dim];
        }
        let outer: usize = first.shape[..dim].iter().product();
        let inner: usize = first.shape[dim + 1..].iter().product();
        let mut new_shape = first.shape.clone();
        new_shape[dim] = total_axis;
        let mut out = Vec::with_capacity(outer * total_axis * inner);
        for o in 0..outer {
            for t in tensors {
                let axis = t.shape[dim];
                let start = o * axis * inner;
                let end = start + axis * inner;
                out.extend_from_slice(&t.data[start..end]);
            }
        }
        Self {
            data: out,
            shape: new_shape,
        }
    }

    fn binary_op(&self, other: &Self, op: impl Fn(f32, f32) -> f32) -> Self {
        if self.shape == other.shape {
            let data = self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(&a, &b)| op(a, b))
                .collect();
            return Self {
                data,
                shape: self.shape.clone(),
            };
        }
        let out_shape = broadcast_shapes(&self.shape, &other.shape);
        let ndim = out_shape.len();
        let sa = broadcast_strides(&self.shape, ndim);
        let sb = broadcast_strides(&other.shape, ndim);
        let out_strides = compute_strides(&out_shape);
        let total: usize = out_shape.iter().product();
        let mut out = vec![0.0; total];
        for (idx, val) in out.iter_mut().enumerate() {
            let mut rem = idx;
            let mut ia = 0;
            let mut ib = 0;
            for d in 0..ndim {
                let c = rem / out_strides[d];
                rem %= out_strides[d];
                ia += c * sa[d];
                ib += c * sb[d];
            }
            *val = op(self.data[ia], other.data[ib]);
        }
        Self {
            data: out,
            shape: out_shape,
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        self.binary_op(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.binary_op(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Self) -> Self {
        self.binary_op(other, |a, b| a * b)
    }

    pub fn div(&self, other: &Self) -> Self {
        self.binary_op(other, |a, b| a / b)
    }

    pub fn scale(&self, s: f32) -> Self {
        Self {
            data: self.data.iter().map(|&v| v * s).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn add_scalar(&self, s: f32) -> Self {
        Self {
            data: self.data.iter().map(|&v| v + s).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            data: self.data.iter().map(|&v| f(v)).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn pow2(&self) -> Self {
        self.map(|v| v * v)
    }

    pub fn sqrt(&self) -> Self {
        self.map(f32::sqrt)
    }

    pub fn exp(&self) -> Self {
        self.map(f32::exp)
    }

    pub fn cos(&self) -> Self {
        self.map(f32::cos)
    }

    pub fn sin(&self) -> Self {
        self.map(f32::sin)
    }

    /// Approximation to PyTorch `nn.GELU()` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
    pub fn gelu(&self) -> Self {
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        self.map(|x| {
            let xd = x as f64;
            (0.5 * xd * (1.0 + erf_f64(xd * inv_sqrt2))) as f32
        })
    }

    /// Exact PyTorch `nn.SiLU()` (`x / (1 + exp(-x))`).
    pub fn silu(&self) -> Self {
        self.map(|x| x / (1.0 + (-x).exp()))
    }

    /// Numerically stable softmax along the last dimension.
    pub fn softmax_last_dim(&self) -> Self {
        let last = *self.shape.last().expect("softmax requires non-empty shape");
        let outer = self.data.len() / last;
        let mut out = vec![0.0; self.data.len()];
        for o in 0..outer {
            let row = &self.data[o * last..(o + 1) * last];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let dst = &mut out[o * last..(o + 1) * last];
            for (d, &v) in dst.iter_mut().zip(row.iter()) {
                let e = (v - max_v).exp();
                *d = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in dst.iter_mut() {
                *d *= inv;
            }
        }
        Self {
            data: out,
            shape: self.shape.clone(),
        }
    }

    /// Matrix multiplication supporting 2D and batched N-D tensors with batch broadcasting.
    ///
    /// Also supports `(..., M, K) @ (K,)` -> `(..., M)` matching PyTorch `@`.
    pub fn matmul(&self, other: &Self) -> Self {
        if other.ndim() == 1 {
            let k = other.shape[0];
            assert_eq!(*self.shape.last().unwrap(), k, "matmul inner dim mismatch");
            let outer = self.data.len() / k;
            let mut out = vec![0.0f32; outer];
            for o in 0..outer {
                let row = &self.data[o * k..(o + 1) * k];
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += row[i] as f64 * other.data[i] as f64;
                }
                out[o] = acc as f32;
            }
            let mut out_shape = self.shape[..self.ndim() - 1].to_vec();
            if out_shape.is_empty() {
                out_shape.push(1);
            }
            return Self {
                data: out,
                shape: out_shape,
            };
        }

        assert!(
            self.ndim() >= 2 && other.ndim() >= 2,
            "matmul requires >= 2D operands (got {:?} and {:?})",
            self.shape,
            other.shape
        );
        let m = self.shape[self.ndim() - 2];
        let k = self.shape[self.ndim() - 1];
        let k2 = other.shape[other.ndim() - 2];
        let n = other.shape[other.ndim() - 1];
        assert_eq!(
            k, k2,
            "matmul inner dim mismatch: {:?} @ {:?}",
            self.shape, other.shape
        );

        let a_batch = &self.shape[..self.ndim() - 2];
        let b_batch = &other.shape[..other.ndim() - 2];
        let out_batch = broadcast_shapes(a_batch, b_batch);
        let batch_ndim = out_batch.len();
        let num_batches: usize = out_batch.iter().product();

        let a_b_strides = broadcast_strides(a_batch, batch_ndim);
        let b_b_strides = broadcast_strides(b_batch, batch_ndim);
        let out_b_strides = compute_strides(&out_batch);

        let a_mat = m * k;
        let b_mat = k * n;
        let out_mat = m * n;
        let mut out = vec![0.0f32; num_batches * out_mat];

        for bi in 0..num_batches {
            let mut rem = bi;
            let mut a_bi = 0;
            let mut b_bi = 0;
            for d in 0..batch_ndim {
                let c = rem / out_b_strides[d];
                rem %= out_b_strides[d];
                a_bi += c * a_b_strides[d];
                b_bi += c * b_b_strides[d];
            }
            let a_slice = &self.data[a_bi * a_mat..(a_bi + 1) * a_mat];
            let b_slice = &other.data[b_bi * b_mat..(b_bi + 1) * b_mat];
            let c_slice = &mut out[bi * out_mat..(bi + 1) * out_mat];

            // Cache-friendly i-k-j loop
            for i in 0..m {
                let a_row = &a_slice[i * k..(i + 1) * k];
                let c_row = &mut c_slice[i * n..(i + 1) * n];
                for p in 0..k {
                    let a_ip = a_row[p];
                    let b_row = &b_slice[p * n..(p + 1) * n];
                    for j in 0..n {
                        c_row[j] += a_ip * b_row[j];
                    }
                }
            }
        }

        let mut out_shape = out_batch;
        out_shape.push(m);
        out_shape.push(n);
        Self {
            data: out,
            shape: out_shape,
        }
    }

    pub fn sum_all(&self) -> f32 {
        self.data.iter().map(|&v| v as f64).sum::<f64>() as f32
    }

    pub fn mean_all(&self) -> f32 {
        (self.data.iter().map(|&v| v as f64).sum::<f64>() / self.data.len() as f64) as f32
    }

    pub fn sum_dim(&self, dim: usize, keepdim: bool) -> Self {
        assert!(dim < self.ndim(), "sum_dim out of bounds");
        let outer: usize = self.shape[..dim].iter().product();
        let axis = self.shape[dim];
        let inner: usize = self.shape[dim + 1..].iter().product();
        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for a in 0..axis {
                let src_base = (o * axis + a) * inner;
                let dst_base = o * inner;
                for i in 0..inner {
                    out[dst_base + i] += self.data[src_base + i];
                }
            }
        }
        let mut new_shape = self.shape.clone();
        if keepdim {
            new_shape[dim] = 1;
        } else {
            new_shape.remove(dim);
            if new_shape.is_empty() {
                new_shape.push(1);
            }
        }
        Self {
            data: out,
            shape: new_shape,
        }
    }

    pub fn mean_dim(&self, dim: usize, keepdim: bool) -> Self {
        let axis = self.shape[dim] as f32;
        self.sum_dim(dim, keepdim).scale(1.0 / axis)
    }

    /// Normalize each column of a 2D tensor to unit L2 norm (matches `A.div_(A.norm(p=2, dim=0))`).
    pub fn normalize_columns_l2(&self) -> Self {
        assert_eq!(self.ndim(), 2, "normalize_columns_l2 requires 2D tensor");
        let rows = self.shape[0];
        let cols = self.shape[1];
        let mut out = self.data.clone();
        for c in 0..cols {
            let mut sq = 0.0f64;
            for r in 0..rows {
                let v = self.data[r * cols + c] as f64;
                sq += v * v;
            }
            let norm = sq.sqrt().max(1e-12) as f32;
            for r in 0..rows {
                out[r * cols + c] /= norm;
            }
        }
        Self {
            data: out,
            shape: self.shape.clone(),
        }
    }

    /// Maximum absolute elementwise difference between two tensors of the same shape.
    pub fn max_abs_diff(&self, other: &Self) -> f32 {
        assert_eq!(
            self.shape, other.shape,
            "Shape mismatch in max_abs_diff: {:?} vs {:?}",
            self.shape, other.shape
        );
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| {
                if a.is_finite() && b.is_finite() {
                    (a - b).abs()
                } else {
                    f32::INFINITY
                }
            })
            .fold(0.0f32, f32::max)
    }

    /// Replace NaN values with `val` (matches `torch.nan_to_num(x, val)`).
    pub fn nan_to_num(&self, val: f32) -> Self {
        self.map(|v| if v.is_nan() { val } else { v })
    }
}
