//! Core neural network layers matching PyTorch `torch.nn` forward math.

use crate::tensor::{Rng, Tensor};

/// `torch.nn.Linear(in_features, out_features, bias=...)`.
///
/// `weight` has shape `[out_features, in_features]`, `bias` has shape `[out_features]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        assert_eq!(weight.ndim(), 2, "Linear weight must be 2D");
        if let Some(ref b) = bias {
            assert_eq!(
                b.shape(),
                &[weight.shape()[0]],
                "Linear bias shape mismatch"
            );
        }
        Self { weight, bias }
    }

    pub fn randn(in_features: usize, out_features: usize, has_bias: bool, rng: &mut Rng) -> Self {
        let std = (1.0 / in_features as f32).sqrt();
        let weight = Tensor::randn_scaled(&[out_features, in_features], std, rng);
        let bias = if has_bias {
            Some(Tensor::zeros(&[out_features]))
        } else {
            None
        };
        Self { weight, bias }
    }

    pub fn zeros(in_features: usize, out_features: usize, has_bias: bool) -> Self {
        let weight = Tensor::zeros(&[out_features, in_features]);
        let bias = if has_bias {
            Some(Tensor::zeros(&[out_features]))
        } else {
            None
        };
        Self { weight, bias }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let in_f = self.weight.shape()[1];
        let out_f = self.weight.shape()[0];
        assert_eq!(
            *x.shape().last().unwrap(),
            in_f,
            "Linear input dim mismatch: x={:?}, weight={:?}",
            x.shape(),
            self.weight.shape()
        );

        let batch = x.numel() / in_f;
        let mut out = vec![0.0f32; batch * out_f];
        let bias_slice = self.bias.as_ref().map(|b| b.data.as_slice());

        for b in 0..batch {
            let x_row = &x.data[b * in_f..(b + 1) * in_f];
            let y_row = &mut out[b * out_f..(b + 1) * out_f];
            for o in 0..out_f {
                let w_row = &self.weight.data[o * in_f..(o + 1) * in_f];
                let mut acc = 0.0f32;
                for i in 0..in_f {
                    acc += x_row[i] * w_row[i];
                }
                if let Some(bias) = bias_slice {
                    acc += bias[o];
                }
                y_row[o] = acc;
            }
        }

        let mut out_shape = x.shape().to_vec();
        *out_shape.last_mut().unwrap() = out_f;
        Tensor::from_vec(out, out_shape)
    }

    pub fn num_params(&self) -> usize {
        self.weight.numel() + self.bias.as_ref().map_or(0, Tensor::numel)
    }
}

/// `torch.nn.LayerNorm(normalized_shape, eps=..., elementwise_affine=...)`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub normalized_shape: usize,
    pub eps: f32,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
}

impl LayerNorm {
    pub fn new(normalized_shape: usize, eps: f32, elementwise_affine: bool) -> Self {
        let (weight, bias) = if elementwise_affine {
            (
                Some(Tensor::ones(&[normalized_shape])),
                Some(Tensor::zeros(&[normalized_shape])),
            )
        } else {
            (None, None)
        };
        Self {
            normalized_shape,
            eps,
            weight,
            bias,
        }
    }

    pub fn with_params(weight: Tensor, bias: Tensor, eps: f32) -> Self {
        let d = weight.shape()[0];
        assert_eq!(bias.shape(), &[d]);
        Self {
            normalized_shape: d,
            eps,
            weight: Some(weight),
            bias: Some(bias),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let d = self.normalized_shape;
        assert_eq!(
            *x.shape().last().unwrap(),
            d,
            "LayerNorm dim mismatch: x={:?}, expected last dim {d}",
            x.shape()
        );
        let outer = x.numel() / d;
        let mut out = vec![0.0f32; x.numel()];
        let w = self.weight.as_ref().map(|t| t.data.as_slice());
        let b = self.bias.as_ref().map(|t| t.data.as_slice());

        for o in 0..outer {
            let row = &x.data[o * d..(o + 1) * d];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row
                .iter()
                .map(|&v| {
                    let diff = v as f64 - mean;
                    diff * diff
                })
                .sum::<f64>()
                / d as f64;
            let inv_std = 1.0 / (var + self.eps as f64).sqrt();
            let dst = &mut out[o * d..(o + 1) * d];
            for i in 0..d {
                let mut v = ((row[i] as f64 - mean) * inv_std) as f32;
                if let Some(ws) = w {
                    v *= ws[i];
                }
                if let Some(bs) = b {
                    v += bs[i];
                }
                dst[i] = v;
            }
        }

        Tensor::from_vec(out, x.shape().to_vec())
    }

    pub fn num_params(&self) -> usize {
        self.weight.as_ref().map_or(0, Tensor::numel) + self.bias.as_ref().map_or(0, Tensor::numel)
    }
}

/// `torch.nn.BatchNorm1d(num_features, eps=1e-5)` for `(N, C)` inputs.
///
/// Supports both eval mode (using `running_mean` / `running_var`) and
/// train mode (using batch statistics with population variance, matching PyTorch).
#[derive(Debug, Clone)]
pub struct BatchNorm1d {
    pub num_features: usize,
    pub eps: f32,
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub training: bool,
}

impl BatchNorm1d {
    pub fn new(num_features: usize, eps: f32) -> Self {
        Self {
            num_features,
            eps,
            weight: Tensor::ones(&[num_features]),
            bias: Tensor::zeros(&[num_features]),
            running_mean: Tensor::zeros(&[num_features]),
            running_var: Tensor::ones(&[num_features]),
            training: false,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.ndim(), 2, "BatchNorm1d expects 2D (N, C) tensor");
        let n = x.shape()[0];
        let c = x.shape()[1];
        assert_eq!(c, self.num_features, "BatchNorm1d feature count mismatch");

        let (means, vars): (Vec<f64>, Vec<f64>) = if self.training {
            let mut m = vec![0.0f64; c];
            for row in 0..n {
                for f in 0..c {
                    m[f] += x.data[row * c + f] as f64;
                }
            }
            for val in &mut m {
                *val /= n as f64;
            }
            let mut v = vec![0.0f64; c];
            for row in 0..n {
                for f in 0..c {
                    let diff = x.data[row * c + f] as f64 - m[f];
                    v[f] += diff * diff;
                }
            }
            for val in &mut v {
                *val /= n as f64;
            }
            (m, v)
        } else {
            (
                self.running_mean.data.iter().map(|&v| v as f64).collect(),
                self.running_var.data.iter().map(|&v| v as f64).collect(),
            )
        };

        let mut out = vec![0.0f32; n * c];
        for row in 0..n {
            for f in 0..c {
                let norm =
                    (x.data[row * c + f] as f64 - means[f]) / (vars[f] + self.eps as f64).sqrt();
                out[row * c + f] = norm as f32 * self.weight.data[f] + self.bias.data[f];
            }
        }
        Tensor::from_vec(out, x.shape().to_vec())
    }

    pub fn num_params(&self) -> usize {
        self.weight.numel() + self.bias.numel()
    }
}

/// `torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride)`.
///
/// `weight` has shape `[out_channels, in_channels, kernel_size]`, `bias` has shape `[out_channels]`.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
}

impl Conv1d {
    pub fn new(weight: Tensor, bias: Option<Tensor>, stride: usize) -> Self {
        assert_eq!(weight.ndim(), 3, "Conv1d weight must be 3D");
        Self {
            weight,
            bias,
            stride,
        }
    }

    pub fn randn(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        rng: &mut Rng,
    ) -> Self {
        let std = (1.0 / (in_channels * kernel_size) as f32).sqrt();
        Self {
            weight: Tensor::randn_scaled(&[out_channels, in_channels, kernel_size], std, rng),
            bias: Some(Tensor::zeros(&[out_channels])),
            stride,
        }
    }

    /// Forward on `(B, C_in, L)` -> `(B, C_out, L_out)`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.ndim(), 3, "Conv1d input must be 3D (B, C_in, L)");
        let b = x.shape()[0];
        let c_in = x.shape()[1];
        let l_in = x.shape()[2];
        let c_out = self.weight.shape()[0];
        let k = self.weight.shape()[2];
        assert_eq!(c_in, self.weight.shape()[1], "Conv1d in_channels mismatch");
        assert!(l_in >= k, "Conv1d input length < kernel_size");
        let l_out = (l_in - k) / self.stride + 1;

        let mut out = vec![0.0f32; b * c_out * l_out];
        for bi in 0..b {
            for co in 0..c_out {
                let bias_v = self.bias.as_ref().map_or(0.0, |bs| bs.data[co]);
                for lo in 0..l_out {
                    let mut acc = bias_v;
                    let start = lo * self.stride;
                    for ci in 0..c_in {
                        let w_base = (co * c_in + ci) * k;
                        let x_base = (bi * c_in + ci) * l_in + start;
                        for ki in 0..k {
                            acc += x.data[x_base + ki] * self.weight.data[w_base + ki];
                        }
                    }
                    out[(bi * c_out + co) * l_out + lo] = acc;
                }
            }
        }
        Tensor::from_vec(out, vec![b, c_out, l_out])
    }

    pub fn num_params(&self) -> usize {
        self.weight.numel() + self.bias.as_ref().map_or(0, Tensor::numel)
    }
}

/// `torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride)` (no padding, for ViT patch embed).
///
/// `weight` has shape `[out_channels, in_channels, kH, kW]`, `bias` has shape `[out_channels]`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride_h: usize,
    pub stride_w: usize,
}

impl Conv2d {
    pub fn new(weight: Tensor, bias: Option<Tensor>, stride: usize) -> Self {
        assert_eq!(weight.ndim(), 4, "Conv2d weight must be 4D");
        Self {
            weight,
            bias,
            stride_h: stride,
            stride_w: stride,
        }
    }

    pub fn randn(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        rng: &mut Rng,
    ) -> Self {
        let std = (1.0 / (in_channels * kernel_size * kernel_size) as f32).sqrt();
        Self {
            weight: Tensor::randn_scaled(
                &[out_channels, in_channels, kernel_size, kernel_size],
                std,
                rng,
            ),
            bias: Some(Tensor::zeros(&[out_channels])),
            stride_h: stride,
            stride_w: stride,
        }
    }

    /// Forward on `(B, C_in, H, W)` -> `(B, C_out, H_out, W_out)`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.ndim(), 4, "Conv2d input must be 4D (B, C, H, W)");
        let b = x.shape()[0];
        let c_in = x.shape()[1];
        let h_in = x.shape()[2];
        let w_in = x.shape()[3];
        let c_out = self.weight.shape()[0];
        let kh = self.weight.shape()[2];
        let kw = self.weight.shape()[3];
        assert_eq!(c_in, self.weight.shape()[1], "Conv2d in_channels mismatch");

        let h_out = (h_in - kh) / self.stride_h + 1;
        let w_out = (w_in - kw) / self.stride_w + 1;

        let mut out = vec![0.0f32; b * c_out * h_out * w_out];
        for bi in 0..b {
            for co in 0..c_out {
                let bias_v = self.bias.as_ref().map_or(0.0, |bs| bs.data[co]);
                for ho in 0..h_out {
                    let hs = ho * self.stride_h;
                    for wo in 0..w_out {
                        let ws = wo * self.stride_w;
                        let mut acc = bias_v;
                        for ci in 0..c_in {
                            let x_c = (bi * c_in + ci) * h_in * w_in;
                            let w_c = (co * c_in + ci) * kh * kw;
                            for r in 0..kh {
                                let x_row = x_c + (hs + r) * w_in + ws;
                                let w_row = w_c + r * kw;
                                for c in 0..kw {
                                    acc += x.data[x_row + c] * self.weight.data[w_row + c];
                                }
                            }
                        }
                        out[((bi * c_out + co) * h_out + ho) * w_out + wo] = acc;
                    }
                }
            }
        }
        Tensor::from_vec(out, vec![b, c_out, h_out, w_out])
    }

    pub fn num_params(&self) -> usize {
        self.weight.numel() + self.bias.as_ref().map_or(0, Tensor::numel)
    }
}
