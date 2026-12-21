//! Cross-Entropy Method (CEM) latent-space planner over [`LeWorldModel`].

use crate::jepa::LeWorldModel;
use crate::tensor::{Rng, Tensor};

/// Configuration for the CEM latent-space planner.
#[derive(Debug, Clone)]
pub struct CemConfig {
    pub horizon: usize,
    pub action_dim: usize,
    pub num_samples: usize,
    pub num_elites: usize,
    pub num_iters: usize,
    pub init_std: f32,
    pub min_std: f32,
    pub action_clip: f32,
}

impl Default for CemConfig {
    fn default() -> Self {
        Self {
            horizon: 4,
            action_dim: 2,
            num_samples: 32,
            num_elites: 6,
            num_iters: 5,
            init_std: 1.0,
            min_std: 0.05,
            action_clip: 2.0,
        }
    }
}

/// Result of a CEM planning run.
#[derive(Debug, Clone)]
pub struct CemPlan {
    /// Planned action sequence `(horizon, action_dim)`.
    pub actions: Tensor,
    /// Lowest squared distance seen through each iteration, including earlier samples.
    pub best_cost_per_iter: Vec<f32>,
}

/// Plan an action sequence in latent space to reach `goal_pixels` from `init_pixels`.
///
/// - `init_pixels`: `(1, 1, 1, C, H_img, W_img)`
/// - `goal_pixels`: `(1, 1, 1, C, H_img, W_img)`
pub fn plan_cem(
    model: &LeWorldModel,
    init_pixels: &Tensor,
    goal_pixels: &Tensor,
    cfg: &CemConfig,
    rng: &mut Rng,
) -> CemPlan {
    assert!(cfg.num_iters > 0 && cfg.horizon > 0);
    assert_eq!(cfg.action_dim, model.config.action_dim);
    assert_eq!(
        init_pixels.shape()[2],
        1,
        "CEM plans from one observed frame; earlier actions must not be optimized"
    );
    assert!(cfg.num_elites >= 1 && cfg.num_elites <= cfg.num_samples);
    let h = cfg.horizon;
    let a = cfg.action_dim;
    let s = cfg.num_samples;

    let mut mean = vec![0.0f32; h * a];
    let mut std = vec![cfg.init_std; h * a];
    let mut best_cost_per_iter = Vec::with_capacity(cfg.num_iters);
    let mut best_actions = None;
    let mut best_cost = f32::INFINITY;

    let goal_emb = model.encode_pixels(&goal_pixels.select(1, 0));

    for _ in 0..cfg.num_iters {
        // Sample (1, S, H, A) candidate action sequences
        let mut cand_data = Vec::with_capacity(s * h * a);
        for _ in 0..s {
            for idx in 0..(h * a) {
                let sample = (mean[idx] + std[idx] * rng.next_normal())
                    .clamp(-cfg.action_clip, cfg.action_clip);
                cand_data.push(sample);
            }
        }
        let candidates = Tensor::from_vec(cand_data.clone(), vec![1, s, h, a]);

        let pred_emb = model.rollout(init_pixels, &candidates, model.config.history_size);
        let costs = model.criterion(&pred_emb, &goal_emb); // (1, S)

        let mut indexed: Vec<(usize, f32)> = costs.data.iter().copied().enumerate().collect();
        indexed.sort_by(|x, y| x.1.total_cmp(&y.1));
        let (winner, cost) = indexed[0];
        assert!(cost.is_finite(), "non-finite planning cost");
        if cost < best_cost {
            best_cost = cost;
            best_actions = Some(candidates.select(0, 0).select(0, winner));
        }
        best_cost_per_iter.push(best_cost);

        // Refit Gaussian to top-k elites
        let k = cfg.num_elites;
        let mut new_mean = vec![0.0f32; h * a];
        for &(si, _) in &indexed[..k] {
            let base = si * h * a;
            for idx in 0..(h * a) {
                new_mean[idx] += cand_data[base + idx];
            }
        }
        for v in &mut new_mean {
            *v /= k as f32;
        }

        let mut new_std = vec![0.0f32; h * a];
        for &(si, _) in &indexed[..k] {
            let base = si * h * a;
            for idx in 0..(h * a) {
                let diff = cand_data[base + idx] - new_mean[idx];
                new_std[idx] += diff * diff;
            }
        }
        for v in &mut new_std {
            *v = (*v / k as f32).sqrt().max(cfg.min_std);
        }

        mean = new_mean;
        std = new_std;
    }

    CemPlan {
        actions: best_actions.expect("at least one candidate"),
        best_cost_per_iter,
    }
}
