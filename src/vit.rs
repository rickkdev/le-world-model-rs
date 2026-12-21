//! Vision Transformer (ViT) encoder matching HuggingFace `ViTModel` (`vit_hf` in `lucas-maes/le-wm`).

use crate::io::StateDict;
use crate::nn::{Conv2d, LayerNorm, Linear};
use crate::tensor::{Rng, Tensor};

/// Configuration for the Vision Transformer encoder.
#[derive(Debug, Clone)]
pub struct ViTConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub layer_norm_eps: f32,
}

impl ViTConfig {
    /// Exact LeWorldModel default encoder (`vit_hf(size="tiny", patch_size=14, image_size=224)`).
    pub fn lewm_tiny() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            num_channels: 3,
            hidden_size: 192,
            num_hidden_layers: 12,
            num_attention_heads: 3,
            intermediate_size: 768,
            layer_norm_eps: 1e-12,
        }
    }

    /// Small ViT configuration for fast local demos and PyTorch parity tests.
    pub fn micro() -> Self {
        Self {
            image_size: 16,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 64,
            layer_norm_eps: 1e-12,
        }
    }

    pub fn num_patches(&self) -> usize {
        assert_eq!(
            self.image_size % self.patch_size,
            0,
            "image_size must be divisible by patch_size"
        );
        let grid = self.image_size / self.patch_size;
        grid * grid
    }
}

/// Multi-head self-attention block matching HuggingFace `ViTAttention`.
#[derive(Debug, Clone)]
pub struct ViTAttention {
    pub num_heads: usize,
    pub head_dim: usize,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub out_proj: Linear,
}

impl ViTAttention {
    pub fn randn(hidden_size: usize, num_heads: usize, rng: &mut Rng) -> Self {
        assert_eq!(hidden_size % num_heads, 0);
        Self {
            num_heads,
            head_dim: hidden_size / num_heads,
            query: Linear::randn(hidden_size, hidden_size, true, rng),
            key: Linear::randn(hidden_size, hidden_size, true, rng),
            value: Linear::randn(hidden_size, hidden_size, true, rng),
            out_proj: Linear::randn(hidden_size, hidden_size, true, rng),
        }
    }

    pub fn from_state_dict(
        sd: &StateDict,
        prefix: &str,
        hidden_size: usize,
        num_heads: usize,
    ) -> Self {
        let load_lin = |sub: &str| {
            let w = sd.get(&format!("{prefix}.{sub}.weight")).clone();
            let b = sd.get(&format!("{prefix}.{sub}.bias")).clone();
            Linear::new(w, Some(b))
        };
        Self {
            num_heads,
            head_dim: hidden_size / num_heads,
            query: load_lin("attention.query"),
            key: load_lin("attention.key"),
            value: load_lin("attention.value"),
            out_proj: load_lin("output.dense"),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let b = x.shape()[0];
        let n = x.shape()[1];
        let d = x.shape()[2];
        let h = self.num_heads;
        let dh = self.head_dim;

        let q = self
            .query
            .forward(x)
            .reshape(&[b, n, h, dh])
            .permute(&[0, 2, 1, 3]);
        let k = self
            .key
            .forward(x)
            .reshape(&[b, n, h, dh])
            .permute(&[0, 2, 1, 3]);
        let v = self
            .value
            .forward(x)
            .reshape(&[b, n, h, dh])
            .permute(&[0, 2, 1, 3]);

        let scale = 1.0 / (dh as f32).sqrt();
        let scores = q.matmul(&k.transpose(2, 3)).scale(scale);
        let probs = scores.softmax_last_dim();
        let ctx = probs.matmul(&v).permute(&[0, 2, 1, 3]).reshape(&[b, n, d]);
        self.out_proj.forward(&ctx)
    }

    pub fn num_params(&self) -> usize {
        self.query.num_params()
            + self.key.num_params()
            + self.value.num_params()
            + self.out_proj.num_params()
    }
}

/// Pre-LN transformer layer matching HuggingFace `ViTLayer`.
#[derive(Debug, Clone)]
pub struct ViTLayer {
    pub layernorm_before: LayerNorm,
    pub attention: ViTAttention,
    pub layernorm_after: LayerNorm,
    pub intermediate_dense: Linear,
    pub output_dense: Linear,
}

impl ViTLayer {
    pub fn randn(cfg: &ViTConfig, rng: &mut Rng) -> Self {
        Self {
            layernorm_before: LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, true),
            attention: ViTAttention::randn(cfg.hidden_size, cfg.num_attention_heads, rng),
            layernorm_after: LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, true),
            intermediate_dense: Linear::randn(cfg.hidden_size, cfg.intermediate_size, true, rng),
            output_dense: Linear::randn(cfg.intermediate_size, cfg.hidden_size, true, rng),
        }
    }

    pub fn from_state_dict(sd: &StateDict, prefix: &str, cfg: &ViTConfig) -> Self {
        let ln_before = LayerNorm::with_params(
            sd.get(&format!("{prefix}.layernorm_before.weight")).clone(),
            sd.get(&format!("{prefix}.layernorm_before.bias")).clone(),
            cfg.layer_norm_eps,
        );
        let ln_after = LayerNorm::with_params(
            sd.get(&format!("{prefix}.layernorm_after.weight")).clone(),
            sd.get(&format!("{prefix}.layernorm_after.bias")).clone(),
            cfg.layer_norm_eps,
        );
        let attn = ViTAttention::from_state_dict(
            sd,
            &format!("{prefix}.attention"),
            cfg.hidden_size,
            cfg.num_attention_heads,
        );
        let inter = Linear::new(
            sd.get(&format!("{prefix}.intermediate.dense.weight"))
                .clone(),
            Some(sd.get(&format!("{prefix}.intermediate.dense.bias")).clone()),
        );
        let out = Linear::new(
            sd.get(&format!("{prefix}.output.dense.weight")).clone(),
            Some(sd.get(&format!("{prefix}.output.dense.bias")).clone()),
        );
        Self {
            layernorm_before: ln_before,
            attention: attn,
            layernorm_after: ln_after,
            intermediate_dense: inter,
            output_dense: out,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.attention.forward(&self.layernorm_before.forward(x));
        let x = x.add(&h);
        let mlp = self.output_dense.forward(
            &self
                .intermediate_dense
                .forward(&self.layernorm_after.forward(&x))
                .gelu(),
        );
        x.add(&mlp)
    }

    pub fn num_params(&self) -> usize {
        self.layernorm_before.num_params()
            + self.attention.num_params()
            + self.layernorm_after.num_params()
            + self.intermediate_dense.num_params()
            + self.output_dense.num_params()
    }
}

/// Vision Transformer encoder returning the final `[CLS]` token embedding.
#[derive(Debug, Clone)]
pub struct ViTEncoder {
    pub config: ViTConfig,
    pub cls_token: Tensor,           // (1, 1, D)
    pub position_embeddings: Tensor, // (1, 1 + num_patches, D)
    pub patch_projection: Conv2d,    // Conv2d(C, D, patch_size, patch_size)
    pub layers: Vec<ViTLayer>,
    pub layernorm: LayerNorm,
}

impl ViTEncoder {
    pub fn randn(config: ViTConfig, rng: &mut Rng) -> Self {
        let num_patches = config.num_patches();
        let cls_token = Tensor::randn_scaled(&[1, 1, config.hidden_size], 0.02, rng);
        let position_embeddings =
            Tensor::randn_scaled(&[1, 1 + num_patches, config.hidden_size], 0.02, rng);
        let patch_projection = Conv2d::randn(
            config.num_channels,
            config.hidden_size,
            config.patch_size,
            config.patch_size,
            rng,
        );
        let layers = (0..config.num_hidden_layers)
            .map(|_| ViTLayer::randn(&config, rng))
            .collect();
        let layernorm = LayerNorm::new(config.hidden_size, config.layer_norm_eps, true);
        Self {
            config,
            cls_token,
            position_embeddings,
            patch_projection,
            layers,
            layernorm,
        }
    }

    pub fn from_state_dict(sd: &StateDict, prefix: &str, config: ViTConfig) -> Self {
        let cls_token = sd.get(&format!("{prefix}.embeddings.cls_token")).clone();
        let position_embeddings = sd
            .get(&format!("{prefix}.embeddings.position_embeddings"))
            .clone();
        let patch_projection = Conv2d::new(
            sd.get(&format!(
                "{prefix}.embeddings.patch_embeddings.projection.weight"
            ))
            .clone(),
            Some(
                sd.get(&format!(
                    "{prefix}.embeddings.patch_embeddings.projection.bias"
                ))
                .clone(),
            ),
            config.patch_size,
        );
        let layers = (0..config.num_hidden_layers)
            .map(|i| ViTLayer::from_state_dict(sd, &format!("{prefix}.encoder.layer.{i}"), &config))
            .collect();
        let layernorm = LayerNorm::with_params(
            sd.get(&format!("{prefix}.layernorm.weight")).clone(),
            sd.get(&format!("{prefix}.layernorm.bias")).clone(),
            config.layer_norm_eps,
        );
        Self {
            config,
            cls_token,
            position_embeddings,
            patch_projection,
            layers,
            layernorm,
        }
    }

    /// Encode `(N, C, H, W)` images into `(N, 1 + num_patches, D)` sequence hidden states.
    pub fn forward_sequence(&self, pixels: &Tensor) -> Tensor {
        assert_eq!(pixels.ndim(), 4, "ViTEncoder expects (N, C, H, W)");
        assert_eq!(&pixels.shape()[2..], &[self.config.image_size; 2]);
        let b = pixels.shape()[0];
        let d = self.config.hidden_size;

        // Patchify: (N, D, H/P, W/P) -> (N, num_patches, D)
        let patches = self.patch_projection.forward(pixels);
        let num_patches = patches.shape()[2] * patches.shape()[3];
        let patches = patches.reshape(&[b, d, num_patches]).transpose(1, 2);

        // Prepend [CLS] token: (N, 1, D) cat (N, num_patches, D) -> (N, 1 + num_patches, D)
        let cls = self.cls_token.expand(&[b, 1, d]);
        let mut x = Tensor::cat(&[&cls, &patches], 1);
        x = x.add(&self.position_embeddings);

        for layer in &self.layers {
            x = layer.forward(&x);
        }
        self.layernorm.forward(&x)
    }

    /// Encode `(N, C, H, W)` images and return the `[CLS]` token `(N, D)`.
    pub fn forward_cls(&self, pixels: &Tensor) -> Tensor {
        self.forward_sequence(pixels).select(1, 0)
    }

    pub fn num_params(&self) -> usize {
        self.cls_token.numel()
            + self.position_embeddings.numel()
            + self.patch_projection.num_params()
            + self.layers.iter().map(ViTLayer::num_params).sum::<usize>()
            + self.layernorm.num_params()
    }
}
