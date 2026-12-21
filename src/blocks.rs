//! LeWorldModel neural building blocks matching `lucas-maes/le-wm/module.py` in evaluation mode.
//!
//! Includes:
//! - [`modulate`] (AdaLN-zero modulation)
//! - [`FeedForward`]
//! - [`Attention`] (causal scaled dot-product attention)
//! - [`ConditionalBlock`] (Transformer block with AdaLN-zero conditioning)
//! - [`Block`] (standard Transformer block)
//! - [`ConditionalTransformer`]
//! - [`ARPredictor`] (autoregressive action-conditioned latent predictor)
//! - [`Embedder`] (action encoder)
//! - [`MlpProjector`] (encoder & predictor MLP projector with BatchNorm1d / LayerNorm)

use crate::io::StateDict;
use crate::nn::{BatchNorm1d, Conv1d, LayerNorm, Linear};
use crate::tensor::{Rng, Tensor};

/// AdaLN-zero modulation: `x * (1 + scale) + shift`.
pub fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Tensor {
    x.mul(&scale.add_scalar(1.0)).add(shift)
}

/// Pre-LN GELU feedforward block (`FeedForward` in `module.py`).
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl FeedForward {
    pub fn randn(dim: usize, hidden_dim: usize, rng: &mut Rng) -> Self {
        Self {
            norm: LayerNorm::new(dim, 1e-5, true),
            fc1: Linear::randn(dim, hidden_dim, true, rng),
            fc2: Linear::randn(hidden_dim, dim, true, rng),
        }
    }

    pub fn from_state_dict(sd: &StateDict, prefix: &str) -> Self {
        Self {
            norm: LayerNorm::with_params(
                sd.get(&format!("{prefix}.net.0.weight")).clone(),
                sd.get(&format!("{prefix}.net.0.bias")).clone(),
                1e-5,
            ),
            fc1: Linear::new(
                sd.get(&format!("{prefix}.net.1.weight")).clone(),
                Some(sd.get(&format!("{prefix}.net.1.bias")).clone()),
            ),
            fc2: Linear::new(
                sd.get(&format!("{prefix}.net.4.weight")).clone(),
                Some(sd.get(&format!("{prefix}.net.4.bias")).clone()),
            ),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.norm.forward(x);
        let h = self.fc1.forward(&h).gelu();
        self.fc2.forward(&h)
    }

    pub fn num_params(&self) -> usize {
        self.norm.num_params() + self.fc1.num_params() + self.fc2.num_params()
    }
}

/// Scaled dot-product multi-head attention with causal masking (`Attention` in `module.py`).
#[derive(Debug, Clone)]
pub struct Attention {
    pub heads: usize,
    pub dim_head: usize,
    pub scale: f32,
    pub norm: LayerNorm,
    pub to_qkv: Linear,
    pub to_out: Option<Linear>,
}

impl Attention {
    pub fn randn(dim: usize, heads: usize, dim_head: usize, rng: &mut Rng) -> Self {
        let inner_dim = dim_head * heads;
        let project_out = !(heads == 1 && dim_head == dim);
        Self {
            heads,
            dim_head,
            scale: (dim_head as f32).powf(-0.5),
            norm: LayerNorm::new(dim, 1e-5, true),
            to_qkv: Linear::randn(dim, inner_dim * 3, false, rng),
            to_out: if project_out {
                Some(Linear::randn(inner_dim, dim, true, rng))
            } else {
                None
            },
        }
    }

    pub fn from_state_dict(
        sd: &StateDict,
        prefix: &str,
        dim: usize,
        heads: usize,
        dim_head: usize,
    ) -> Self {
        let project_out = !(heads == 1 && dim_head == dim);
        let norm = LayerNorm::with_params(
            sd.get(&format!("{prefix}.norm.weight")).clone(),
            sd.get(&format!("{prefix}.norm.bias")).clone(),
            1e-5,
        );
        let to_qkv = Linear::new(sd.get(&format!("{prefix}.to_qkv.weight")).clone(), None);
        let to_out = if project_out {
            Some(Linear::new(
                sd.get(&format!("{prefix}.to_out.0.weight")).clone(),
                Some(sd.get(&format!("{prefix}.to_out.0.bias")).clone()),
            ))
        } else {
            None
        };
        Self {
            heads,
            dim_head,
            scale: (dim_head as f32).powf(-0.5),
            norm,
            to_qkv,
            to_out,
        }
    }

    /// Forward on `x: (B, T, D)` with optional causal mask (default `true` in LeWM).
    pub fn forward(&self, x: &Tensor, causal: bool) -> Tensor {
        assert_eq!(x.ndim(), 3, "Attention expects (B, T, D)");
        let b = x.shape()[0];
        let t = x.shape()[1];
        let h = self.heads;
        let dh = self.dim_head;

        let x_norm = self.norm.forward(x);
        let qkv = self.to_qkv.forward(&x_norm).chunk(3, 2);
        let q = qkv[0].reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]);
        let k = qkv[1].reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]);
        let v = qkv[2].reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]);

        let mut scores = q.matmul(&k.transpose(2, 3)).scale(self.scale);
        if causal {
            // Mask strictly upper triangle (j > i) with -inf
            for bi in 0..b {
                for hi in 0..h {
                    let base = (bi * h + hi) * t * t;
                    for i in 0..t {
                        for j in (i + 1)..t {
                            scores.data[base + i * t + j] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
        let attn = scores.softmax_last_dim();
        let out = attn
            .matmul(&v)
            .permute(&[0, 2, 1, 3])
            .reshape(&[b, t, h * dh]);
        match &self.to_out {
            Some(proj) => proj.forward(&out),
            None => out,
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm.num_params()
            + self.to_qkv.num_params()
            + self.to_out.as_ref().map_or(0, Linear::num_params)
    }
}

/// Transformer block with AdaLN-zero action conditioning (`ConditionalBlock` in `module.py`).
#[derive(Debug, Clone)]
pub struct ConditionalBlock {
    pub attn: Attention,
    pub mlp: FeedForward,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub adaln_linear: Linear,
}

impl ConditionalBlock {
    pub fn randn(dim: usize, heads: usize, dim_head: usize, mlp_dim: usize, rng: &mut Rng) -> Self {
        Self {
            attn: Attention::randn(dim, heads, dim_head, rng),
            mlp: FeedForward::randn(dim, mlp_dim, rng),
            norm1: LayerNorm::new(dim, 1e-6, false),
            norm2: LayerNorm::new(dim, 1e-6, false),
            // Zero-initialized per AdaLN-Zero (DiT / LeWM)
            adaln_linear: Linear::zeros(dim, 6 * dim, true),
        }
    }

    pub fn from_state_dict(
        sd: &StateDict,
        prefix: &str,
        dim: usize,
        heads: usize,
        dim_head: usize,
    ) -> Self {
        Self {
            attn: Attention::from_state_dict(sd, &format!("{prefix}.attn"), dim, heads, dim_head),
            mlp: FeedForward::from_state_dict(sd, &format!("{prefix}.mlp")),
            norm1: LayerNorm::new(dim, 1e-6, false),
            norm2: LayerNorm::new(dim, 1e-6, false),
            adaln_linear: Linear::new(
                sd.get(&format!("{prefix}.adaLN_modulation.1.weight"))
                    .clone(),
                Some(sd.get(&format!("{prefix}.adaLN_modulation.1.bias")).clone()),
            ),
        }
    }

    pub fn forward(&self, x: &Tensor, c: &Tensor) -> Tensor {
        let mod_params = self.adaln_linear.forward(&c.silu()).chunk(6, 2);
        let shift_msa = &mod_params[0];
        let scale_msa = &mod_params[1];
        let gate_msa = &mod_params[2];
        let shift_mlp = &mod_params[3];
        let scale_mlp = &mod_params[4];
        let gate_mlp = &mod_params[5];

        let h_attn = self.attn.forward(
            &modulate(&self.norm1.forward(x), shift_msa, scale_msa),
            true,
        );
        let x = x.add(&gate_msa.mul(&h_attn));

        let h_mlp = self
            .mlp
            .forward(&modulate(&self.norm2.forward(&x), shift_mlp, scale_mlp));
        x.add(&gate_mlp.mul(&h_mlp))
    }

    pub fn num_params(&self) -> usize {
        self.attn.num_params() + self.mlp.num_params() + self.adaln_linear.num_params()
    }
}

/// Standard unconditioned Transformer block (`Block` in `module.py`).
#[derive(Debug, Clone)]
pub struct Block {
    pub attn: Attention,
    pub mlp: FeedForward,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
}

impl Block {
    pub fn randn(dim: usize, heads: usize, dim_head: usize, mlp_dim: usize, rng: &mut Rng) -> Self {
        Self {
            attn: Attention::randn(dim, heads, dim_head, rng),
            mlp: FeedForward::randn(dim, mlp_dim, rng),
            norm1: LayerNorm::new(dim, 1e-6, false),
            norm2: LayerNorm::new(dim, 1e-6, false),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x = x.add(&self.attn.forward(&self.norm1.forward(x), true));
        x.add(&self.mlp.forward(&self.norm2.forward(&x)))
    }

    pub fn num_params(&self) -> usize {
        self.attn.num_params() + self.mlp.num_params()
    }
}

/// Conditional Transformer stack (`Transformer` with `ConditionalBlock` in `module.py`).
#[derive(Debug, Clone)]
pub struct ConditionalTransformer {
    pub input_proj: Option<Linear>,
    pub cond_proj: Option<Linear>,
    pub layers: Vec<ConditionalBlock>,
    pub norm: LayerNorm,
    pub output_proj: Option<Linear>,
}

impl ConditionalTransformer {
    #[allow(clippy::too_many_arguments)]
    pub fn randn(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        depth: usize,
        heads: usize,
        dim_head: usize,
        mlp_dim: usize,
        rng: &mut Rng,
    ) -> Self {
        let input_proj = if input_dim != hidden_dim {
            Some(Linear::randn(input_dim, hidden_dim, true, rng))
        } else {
            None
        };
        let cond_proj = if input_dim != hidden_dim {
            Some(Linear::randn(input_dim, hidden_dim, true, rng))
        } else {
            None
        };
        let output_proj = if hidden_dim != output_dim {
            Some(Linear::randn(hidden_dim, output_dim, true, rng))
        } else {
            None
        };
        let layers = (0..depth)
            .map(|_| ConditionalBlock::randn(hidden_dim, heads, dim_head, mlp_dim, rng))
            .collect();
        Self {
            input_proj,
            cond_proj,
            layers,
            norm: LayerNorm::new(hidden_dim, 1e-5, true),
            output_proj,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_state_dict(
        sd: &StateDict,
        prefix: &str,
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        depth: usize,
        heads: usize,
        dim_head: usize,
    ) -> Self {
        let input_proj = if input_dim != hidden_dim {
            Some(Linear::new(
                sd.get(&format!("{prefix}.input_proj.weight")).clone(),
                Some(sd.get(&format!("{prefix}.input_proj.bias")).clone()),
            ))
        } else {
            None
        };
        let cond_proj = if input_dim != hidden_dim {
            Some(Linear::new(
                sd.get(&format!("{prefix}.cond_proj.weight")).clone(),
                Some(sd.get(&format!("{prefix}.cond_proj.bias")).clone()),
            ))
        } else {
            None
        };
        let output_proj = if hidden_dim != output_dim {
            Some(Linear::new(
                sd.get(&format!("{prefix}.output_proj.weight")).clone(),
                Some(sd.get(&format!("{prefix}.output_proj.bias")).clone()),
            ))
        } else {
            None
        };
        let layers = (0..depth)
            .map(|i| {
                ConditionalBlock::from_state_dict(
                    sd,
                    &format!("{prefix}.layers.{i}"),
                    hidden_dim,
                    heads,
                    dim_head,
                )
            })
            .collect();
        let norm = LayerNorm::with_params(
            sd.get(&format!("{prefix}.norm.weight")).clone(),
            sd.get(&format!("{prefix}.norm.bias")).clone(),
            1e-5,
        );
        Self {
            input_proj,
            cond_proj,
            layers,
            norm,
            output_proj,
        }
    }

    pub fn forward(&self, x: &Tensor, c: &Tensor) -> Tensor {
        let mut x = match &self.input_proj {
            Some(proj) => proj.forward(x),
            None => x.clone(),
        };
        let c = match &self.cond_proj {
            Some(proj) => proj.forward(c),
            None => c.clone(),
        };
        for block in &self.layers {
            x = block.forward(&x, &c);
        }
        x = self.norm.forward(&x);
        match &self.output_proj {
            Some(proj) => proj.forward(&x),
            None => x,
        }
    }

    pub fn num_params(&self) -> usize {
        self.input_proj.as_ref().map_or(0, Linear::num_params)
            + self.cond_proj.as_ref().map_or(0, Linear::num_params)
            + self
                .layers
                .iter()
                .map(ConditionalBlock::num_params)
                .sum::<usize>()
            + self.norm.num_params()
            + self.output_proj.as_ref().map_or(0, Linear::num_params)
    }
}

/// Configuration for [`ARPredictor`].
#[derive(Debug, Clone)]
pub struct ARPredictorConfig {
    pub num_frames: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp_dim: usize,
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    pub dim_head: usize,
}

impl ARPredictorConfig {
    /// Exact LeWorldModel default predictor (`config/train/model/lewm.yaml`).
    pub fn lewm_default() -> Self {
        Self {
            num_frames: 3,
            depth: 6,
            heads: 16,
            mlp_dim: 2048,
            input_dim: 192,
            hidden_dim: 192,
            output_dim: 192,
            dim_head: 64,
        }
    }

    pub fn micro() -> Self {
        Self {
            num_frames: 3,
            depth: 2,
            heads: 4,
            mlp_dim: 64,
            input_dim: 32,
            hidden_dim: 32,
            output_dim: 32,
            dim_head: 16,
        }
    }
}

/// Autoregressive action-conditioned predictor (`ARPredictor` in `module.py`).
#[derive(Debug, Clone)]
pub struct ARPredictor {
    pub pos_embedding: Tensor, // (1, num_frames, input_dim)
    pub transformer: ConditionalTransformer,
}

impl ARPredictor {
    pub fn randn(cfg: &ARPredictorConfig, rng: &mut Rng) -> Self {
        Self {
            pos_embedding: Tensor::randn(&[1, cfg.num_frames, cfg.input_dim], rng),
            transformer: ConditionalTransformer::randn(
                cfg.input_dim,
                cfg.hidden_dim,
                cfg.output_dim,
                cfg.depth,
                cfg.heads,
                cfg.dim_head,
                cfg.mlp_dim,
                rng,
            ),
        }
    }

    pub fn from_state_dict(sd: &StateDict, prefix: &str, cfg: &ARPredictorConfig) -> Self {
        let pos_embedding = sd.get(&format!("{prefix}.pos_embedding")).clone();
        let transformer = ConditionalTransformer::from_state_dict(
            sd,
            &format!("{prefix}.transformer"),
            cfg.input_dim,
            cfg.hidden_dim,
            cfg.output_dim,
            cfg.depth,
            cfg.heads,
            cfg.dim_head,
        );
        Self {
            pos_embedding,
            transformer,
        }
    }

    /// Forward on `x: (B, T, D)` and action conditioning `c: (B, T, D)`.
    pub fn forward(&self, x: &Tensor, c: &Tensor) -> Tensor {
        let t = x.shape()[1];
        let pos = self.pos_embedding.slice_axis(1, 0, t);
        let x = x.add(&pos);
        self.transformer.forward(&x, c)
    }

    pub fn num_params(&self) -> usize {
        self.pos_embedding.numel() + self.transformer.num_params()
    }
}

/// Action encoder (`Embedder` in `module.py`): `Conv1d(k=1) -> Linear -> SiLU -> Linear`.
#[derive(Debug, Clone)]
pub struct Embedder {
    pub patch_embed: Conv1d,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl Embedder {
    pub fn randn(
        input_dim: usize,
        smoothed_dim: usize,
        emb_dim: usize,
        mlp_scale: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            patch_embed: Conv1d::randn(input_dim, smoothed_dim, 1, 1, rng),
            fc1: Linear::randn(smoothed_dim, mlp_scale * emb_dim, true, rng),
            fc2: Linear::randn(mlp_scale * emb_dim, emb_dim, true, rng),
        }
    }

    pub fn from_state_dict(sd: &StateDict, prefix: &str) -> Self {
        Self {
            patch_embed: Conv1d::new(
                sd.get(&format!("{prefix}.patch_embed.weight")).clone(),
                Some(sd.get(&format!("{prefix}.patch_embed.bias")).clone()),
                1,
            ),
            fc1: Linear::new(
                sd.get(&format!("{prefix}.embed.0.weight")).clone(),
                Some(sd.get(&format!("{prefix}.embed.0.bias")).clone()),
            ),
            fc2: Linear::new(
                sd.get(&format!("{prefix}.embed.2.weight")).clone(),
                Some(sd.get(&format!("{prefix}.embed.2.bias")).clone()),
            ),
        }
    }

    /// Forward on `x: (B, T, input_dim)` -> `(B, T, emb_dim)`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.ndim(), 3, "Embedder expects (B, T, D)");
        let h = x.permute(&[0, 2, 1]);
        let h = self.patch_embed.forward(&h);
        let h = h.permute(&[0, 2, 1]);
        let h = self.fc1.forward(&h).silu();
        self.fc2.forward(&h)
    }

    pub fn num_params(&self) -> usize {
        self.patch_embed.num_params() + self.fc1.num_params() + self.fc2.num_params()
    }
}

/// Normalization choice inside [`MlpProjector`].
#[derive(Debug, Clone)]
pub enum MlpNorm {
    BatchNorm(BatchNorm1d),
    LayerNorm(LayerNorm),
    Identity,
}

impl MlpNorm {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            MlpNorm::BatchNorm(bn) => bn.forward(x),
            MlpNorm::LayerNorm(ln) => ln.forward(x),
            MlpNorm::Identity => x.clone(),
        }
    }

    pub fn num_params(&self) -> usize {
        match self {
            MlpNorm::BatchNorm(bn) => bn.num_params(),
            MlpNorm::LayerNorm(ln) => ln.num_params(),
            MlpNorm::Identity => 0,
        }
    }
}

/// 2-layer MLP projector with BatchNorm1d (default in LeWM) or LayerNorm (`MLP` in `module.py`).
///
/// In LeWorldModel, using `BatchNorm1d` instead of `LayerNorm` on the projector after the
/// ViT `[CLS]` token is essential so LayerNorm does not fight the isotropic Gaussian SIGReg objective.
#[derive(Debug, Clone)]
pub struct MlpProjector {
    pub fc1: Linear,
    pub norm: MlpNorm,
    pub fc2: Linear,
}

impl MlpProjector {
    pub fn randn_batchnorm(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            fc1: Linear::randn(input_dim, hidden_dim, true, rng),
            norm: MlpNorm::BatchNorm(BatchNorm1d::new(hidden_dim, 1e-5)),
            fc2: Linear::randn(hidden_dim, output_dim, true, rng),
        }
    }

    pub fn from_state_dict_batchnorm(sd: &StateDict, prefix: &str, training: bool) -> Self {
        let fc1 = Linear::new(
            sd.get(&format!("{prefix}.net.0.weight")).clone(),
            Some(sd.get(&format!("{prefix}.net.0.bias")).clone()),
        );
        let weight = sd.get(&format!("{prefix}.net.1.weight")).clone();
        let num_features = weight.shape()[0];
        let bn = BatchNorm1d {
            num_features,
            eps: 1e-5,
            weight,
            bias: sd.get(&format!("{prefix}.net.1.bias")).clone(),
            running_mean: sd.get(&format!("{prefix}.net.1.running_mean")).clone(),
            running_var: sd.get(&format!("{prefix}.net.1.running_var")).clone(),
            training,
        };
        let fc2 = Linear::new(
            sd.get(&format!("{prefix}.net.3.weight")).clone(),
            Some(sd.get(&format!("{prefix}.net.3.bias")).clone()),
        );
        Self {
            fc1,
            norm: MlpNorm::BatchNorm(bn),
            fc2,
        }
    }

    /// Forward on `(N, input_dim)` -> `(N, output_dim)`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.fc1.forward(x);
        let h = self.norm.forward(&h).gelu();
        self.fc2.forward(&h)
    }

    pub fn num_params(&self) -> usize {
        self.fc1.num_params() + self.norm.num_params() + self.fc2.num_params()
    }
}
