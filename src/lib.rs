//! # `le-world-model`
//!
//! Pure-Rust implementation of **LeWorldModel (LeWM)** — *Stable End-to-End Joint-Embedding
//! Predictive Architecture from Pixels* (Maes et al., 2026) — tested against a small PyTorch
//! reference based on `lucas-maes/le-wm` numerically to `< 1e-4` with zero external crate dependencies.
//!
//! ## Building Blocks
//! - [`tensor::Tensor`]: N-dimensional `f32` tensor with broadcasting, batched matmul, GELU, SiLU, Softmax.
//! - [`nn`]: `Linear`, `LayerNorm`, `BatchNorm1d`, `Conv1d`, `Conv2d`.
//! - [`vit::ViTEncoder`]: Vision Transformer encoder extracting `[CLS]` embeddings from raw pixels.
//! - [`blocks`]: AdaLN-zero [`blocks::ConditionalBlock`], causal [`blocks::Attention`],
//!   [`blocks::ARPredictor`], [`blocks::Embedder`], and BatchNorm [`blocks::MlpProjector`].
//! - [`sigreg::SIGReg`]: Sketch Isotropic Gaussian Regularizer (Epps-Pulley test statistic).
//! - [`jepa::LeWorldModel`]: Full JEPA `encode`, `predict`, two-term `compute_loss`, autoregressive
//!   `rollout`, and goal-conditioned `get_cost`.
//! - [`planner::plan_cem`]: Latent-space Cross-Entropy Method (CEM) planner.

pub mod blocks;
pub mod io;
pub mod jepa;
pub mod nn;
pub mod planner;
pub mod sigreg;
pub mod tensor;
pub mod vit;

pub use blocks::{
    modulate, ARPredictor, ARPredictorConfig, Attention, Block, ConditionalBlock,
    ConditionalTransformer, Embedder, FeedForward, MlpNorm, MlpProjector,
};
pub use io::StateDict;
pub use jepa::{LeWmLoss, LeWorldModel, LeWorldModelConfig};
pub use planner::{plan_cem, CemConfig, CemPlan};
pub use sigreg::SIGReg;
pub use tensor::{Rng, Tensor};
pub use vit::{ViTConfig, ViTEncoder};
