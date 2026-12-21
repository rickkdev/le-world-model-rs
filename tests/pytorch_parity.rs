//! PyTorch numerical parity test suite (`max_abs_diff < 1e-4` for every LeWorldModel block).

use std::path::PathBuf;

use le_world_model::{LeWorldModel, LeWorldModelConfig, StateDict};

const TOL: f32 = 1e-4;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("lewm_pytorch_golden.bin")
}

#[test]
fn pytorch_parity_all_blocks_and_end_to_end() {
    let sd = StateDict::load_from_file(fixture_path())
        .expect("Failed to load tests/fixtures/lewm_pytorch_golden.bin");
    let cfg = LeWorldModelConfig::micro(2);
    let model = LeWorldModel::from_state_dict(&sd, cfg, false);

    let pixels = sd.get("input.pixels");
    let actions = sd.get("input.actions");
    let proj_a = sd.get("input.proj_a");

    // 1. ViT Encoder ([CLS] token)
    let flat_pix = pixels.reshape(&[8, 3, 16, 16]);
    let vit_cls = model.encoder.forward_cls(&flat_pix);
    let diff_vit = vit_cls.max_abs_diff(sd.get("ref.vit_cls"));

    // 2. MLP Projector with BatchNorm1d
    let proj_out = model.projector.forward(&vit_cls);
    let diff_proj = proj_out.max_abs_diff(sd.get("ref.proj_out"));

    // 3. Full encode_pixels
    let emb = model.encode_pixels(pixels);
    let diff_emb = emb.max_abs_diff(sd.get("ref.emb"));

    // 4. Action Embedder (Conv1d + SiLU MLP)
    let act_emb = model.encode_actions(actions);
    let diff_act = act_emb.max_abs_diff(sd.get("ref.act_emb"));

    let ctx_emb = emb.slice_axis(1, 0, 3);
    let ctx_act = act_emb.slice_axis(1, 0, 3);

    // 5. Causal Attention
    let attn_out = model.predictor.transformer.layers[0]
        .attn
        .forward(&ctx_emb, true);
    let diff_attn = attn_out.max_abs_diff(sd.get("ref.attn_out"));

    // 6. AdaLN-Zero ConditionalBlock
    let cond_block_out = model.predictor.transformer.layers[0].forward(&ctx_emb, &ctx_act);
    let diff_cond = cond_block_out.max_abs_diff(sd.get("ref.cond_block_out"));

    // 7. ARPredictor
    let ar_pred_raw = model.predictor.forward(&ctx_emb, &ctx_act);
    let diff_ar = ar_pred_raw.max_abs_diff(sd.get("ref.ar_pred_raw"));

    // 8. JEPA predict (ARPredictor + pred_proj)
    let pred_emb = model.predict(&ctx_emb, &ctx_act);
    let diff_pred = pred_emb.max_abs_diff(sd.get("ref.pred_emb"));

    // 9. Two-term LeWM loss (pred_loss + 0.09 * SIGReg)
    let losses = model.compute_loss(pixels, actions, Some(proj_a), None);
    let ref_losses = &sd.get("ref.losses").data;
    let diff_pred_loss = (losses.pred_loss - ref_losses[0]).abs();
    let diff_sigreg_loss = (losses.sigreg_loss - ref_losses[1]).abs();
    let diff_total_loss = (losses.total_loss - ref_losses[2]).abs();

    // 10. Autoregressive rollout & goal-conditioned cost
    let init_pixels = sd.get("input.init_pixels");
    let goal_pixels = sd.get("input.goal_pixels");
    let action_seq = sd.get("input.action_seq");
    let rollout_emb = model.rollout(init_pixels, action_seq, 3);
    let diff_rollout = rollout_emb.max_abs_diff(sd.get("ref.rollout_emb"));

    let cost = model.get_cost(init_pixels, goal_pixels, action_seq, 3);
    let diff_cost = cost.max_abs_diff(sd.get("ref.cost"));

    let checks = [
        ("ViTEncoder ([CLS])", diff_vit),
        ("MlpProjector (BN1d)", diff_proj),
        ("JEPA::encode_pixels", diff_emb),
        ("Embedder (Action)", diff_act),
        ("Attention (Causal)", diff_attn),
        ("ConditionalBlock (AdaLN)", diff_cond),
        ("ARPredictor", diff_ar),
        ("JEPA::predict", diff_pred),
        ("Loss: pred_loss", diff_pred_loss),
        ("Loss: SIGReg", diff_sigreg_loss),
        ("Loss: total_loss", diff_total_loss),
        ("JEPA::rollout", diff_rollout),
        ("JEPA::get_cost", diff_cost),
    ];

    println!("\n{:<28} {:>14} {:>10}", "Block", "max_abs_diff", "status");
    println!("{}", "-".repeat(54));
    for (name, diff) in checks {
        println!(
            "{:<28} {:>14.3e} {:>10}",
            name,
            diff,
            if diff < TOL { "PASS" } else { "FAIL" }
        );
        assert!(
            diff < TOL,
            "{name} exceeded PyTorch parity tolerance {TOL:.1e}: got {diff:.3e}"
        );
    }
}
