//! Runnable local demo of LeWorldModel JEPA building blocks in pure Rust.
//!
//! Run with:
//!     cargo run --release --example demo

use std::time::Instant;

use le_world_model::{plan_cem, CemConfig, LeWorldModel, LeWorldModelConfig, Rng, SIGReg, Tensor};

fn main() {
    println!("=== LeWorldModel (JEPA) in Pure Rust ===\n");
    let mut rng = Rng::new(2026);

    // 1. Show paper-scale parameter count (~15M)
    let full_cfg = LeWorldModelConfig::lewm_default(2);
    let full_model = LeWorldModel::randn(full_cfg, &mut rng);
    println!("1. Paper-default LeWM architecture (ViT-Tiny + 6L AdaLN ARPredictor):");
    println!(
        "   - ViT Encoder:     {:>10} params",
        full_model.encoder.num_params()
    );
    println!(
        "   - Projector (BN):  {:>10} params",
        full_model.projector.num_params()
    );
    println!(
        "   - Action Embedder: {:>10} params",
        full_model.action_encoder.num_params()
    );
    println!(
        "   - ARPredictor:     {:>10} params",
        full_model.predictor.num_params()
    );
    println!(
        "   - Pred Proj (BN):  {:>10} params",
        full_model.pred_proj.num_params()
    );
    println!(
        "   - Total:           {:>10} params\n",
        full_model.num_params()
    );

    // 2. Two-term LeWM loss on raw pixel trajectories (micro config for instant CPU run)
    let model = LeWorldModel::randn(LeWorldModelConfig::micro(2), &mut rng);
    let pixels = Tensor::randn(&[2, 4, 3, 16, 16], &mut rng);
    let actions = Tensor::randn(&[2, 4, 2], &mut rng);

    let t0 = Instant::now();
    let loss = model.compute_loss(&pixels, &actions, None, Some(&mut rng));
    println!(
        "2. Two-term LeWM forward pass (B=2, T=4, 16x16 RGB) in {:.2?}:",
        t0.elapsed()
    );
    println!("   - pred_loss:   {:.6}", loss.pred_loss);
    println!("   - sigreg_loss: {:.6}", loss.sigreg_loss);
    println!(
        "   - total_loss:  {:.6}  (pred + 0.09 * sigreg)\n",
        loss.total_loss
    );

    // 3. SIGReg anti-collapse demonstration
    let sigreg = SIGReg::new(17, 256);
    let gaussian = Tensor::randn(&[4, 64, 32], &mut rng);
    let collapsed = Tensor::full(&[4, 64, 32], 0.25);
    let g_val = sigreg.forward(&gaussian, &mut rng);
    let c_val = sigreg.forward(&collapsed, &mut rng);
    println!("3. SIGReg anti-collapse check (Epps-Pulley statistic):");
    println!("   - Isotropic N(0, I) latents: {g_val:.4}");
    println!(
        "   - Collapsed constant latent: {c_val:.4} ({:.1}x higher penalty)\n",
        c_val / g_val
    );

    // 4. Latent-space CEM planning loop (use non-zero AdaLN gates to simulate a trained predictor)
    let mut gates_enabled = model.clone();
    for layer in &mut gates_enabled.predictor.transformer.layers {
        layer.adaln_linear = le_world_model::nn::Linear::randn(32, 6 * 32, true, &mut rng);
    }
    let init_pixels = Tensor::randn(&[1, 1, 1, 3, 16, 16], &mut rng);
    let goal_pixels = Tensor::randn(&[1, 1, 1, 3, 16, 16], &mut rng);
    let t1 = Instant::now();
    let plan = plan_cem(
        &gates_enabled,
        &init_pixels,
        &goal_pixels,
        &CemConfig {
            horizon: 4,
            action_dim: 2,
            num_samples: 24,
            num_elites: 6,
            num_iters: 5,
            ..Default::default()
        },
        &mut rng,
    );
    println!(
        "4. Latent-space CEM planning (horizon=4, 24 samples x 5 iters) in {:.2?}:",
        t1.elapsed()
    );
    for (i, cost) in plan.best_cost_per_iter.iter().enumerate() {
        println!(
            "   - iter {}: best goal squared distance = {cost:.6}",
            i + 1
        );
    }
}
