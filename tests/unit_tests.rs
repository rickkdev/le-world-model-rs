//! Unit tests for pure-Rust tensor math, SIGReg anti-collapse behavior, model size, and CEM planner.

use le_world_model::{plan_cem, CemConfig, LeWorldModel, LeWorldModelConfig, Rng, SIGReg, Tensor};

#[test]
fn sigreg_penalizes_collapsed_embeddings_far_more_than_isotropic_gaussian() {
    let mut rng = Rng::new(1234);
    let sigreg = SIGReg::new(17, 256);

    // Well-spread N(0, I) latent embeddings: (T=4, B=64, D=16)
    let gaussian = Tensor::randn(&[4, 64, 16], &mut rng);
    let loss_gaussian = sigreg.forward(&gaussian, &mut rng);

    // Collapsed embeddings (all near a constant point): representation collapse!
    let collapsed = Tensor::full(&[4, 64, 16], 0.5);
    let loss_collapsed = sigreg.forward(&collapsed, &mut rng);

    assert!(
        loss_collapsed > loss_gaussian * 10.0,
        "Expected collapsed SIGReg ({loss_collapsed:.4}) >> Gaussian SIGReg ({loss_gaussian:.4})"
    );
}

#[test]
fn lewm_default_parameter_count_matches_paper_scale() {
    let mut rng = Rng::new(7);
    // Paper reports ~15M parameters for LeWM (ViT-Tiny ~5.5M + ARPredictor ~9-10M + Projectors)
    let cfg = LeWorldModelConfig::lewm_default(2);
    let model = LeWorldModel::randn(cfg, &mut rng);
    let total = model.num_params();
    assert!(
        total > 12_000_000 && total < 22_000_000,
        "Expected ~15M params for default LeWM, got {total}"
    );
}

#[test]
fn cem_returns_best_evaluated_sequence() {
    let mut rng = Rng::new(99);
    let mut model = LeWorldModel::randn(LeWorldModelConfig::micro(2), &mut rng);
    // Non-zero AdaLN gates (at init AdaLN-zero gates are 0 so actions have no effect yet)
    for layer in &mut model.predictor.transformer.layers {
        layer.adaln_linear = le_world_model::nn::Linear::randn(32, 6 * 32, true, &mut rng);
    }

    let init_pixels = Tensor::randn(&[1, 1, 1, 3, 16, 16], &mut rng);
    let goal_pixels = Tensor::randn(&[1, 1, 1, 3, 16, 16], &mut rng);

    let plan = plan_cem(
        &model,
        &init_pixels,
        &goal_pixels,
        &CemConfig {
            horizon: 4,
            action_dim: 2,
            num_samples: 16,
            num_elites: 4,
            num_iters: 4,
            ..Default::default()
        },
        &mut rng,
    );

    assert_eq!(plan.actions.shape(), &[4, 2]);
    assert_eq!(plan.best_cost_per_iter.len(), 4);
    assert!(plan.best_cost_per_iter.windows(2).all(|w| w[1] <= w[0]));
    let replay = model.get_cost(
        &init_pixels,
        &goal_pixels,
        &plan.actions.reshape(&[1, 1, 4, 2]),
        3,
    );
    assert!((replay.data[0] - plan.best_cost_per_iter[3]).abs() < 1e-4);
}

#[test]
fn non_finite_outputs_cannot_pass_parity() {
    let bad = Tensor::from_vec(vec![0., f32::NAN], vec![2]);
    assert!(bad.max_abs_diff(&Tensor::zeros(&[2])).is_infinite());
}

#[test]
fn nan_actions_are_sanitized_to_zero() {
    let mut rng = Rng::new(5);
    let model = LeWorldModel::randn(LeWorldModelConfig::micro(2), &mut rng);
    let actions = Tensor::from_vec(vec![1.0, f32::NAN, -0.5, 0.25], vec![1, 2, 2]);
    let out = model.encode_actions(&actions);
    assert!(out.data.iter().all(|v| v.is_finite()));
}
