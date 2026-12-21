//! LeWorldModel (`JEPA` in `lucas-maes/le-wm/jepa.py` and `lejepa_forward` in `train.py`).

use crate::blocks::{ARPredictor, ARPredictorConfig, Embedder, MlpProjector};
use crate::io::StateDict;
use crate::sigreg::SIGReg;
use crate::tensor::{Rng, Tensor};
use crate::vit::{ViTConfig, ViTEncoder};

/// Full configuration for [`LeWorldModel`].
#[derive(Debug, Clone)]
pub struct LeWorldModelConfig {
    pub vit: ViTConfig,
    pub predictor: ARPredictorConfig,
    pub action_dim: usize,
    pub action_smoothed_dim: usize,
    pub action_mlp_scale: usize,
    pub projector_hidden_dim: usize,
    pub sigreg_knots: usize,
    pub sigreg_num_proj: usize,
    pub sigreg_weight: f32,
    pub history_size: usize,
    pub num_preds: usize,
}

impl LeWorldModelConfig {
    /// Paper default (~15M parameters, PushT / 2D & 3D control, `embed_dim=192`).
    pub fn lewm_default(action_dim: usize) -> Self {
        Self {
            vit: ViTConfig::lewm_tiny(),
            predictor: ARPredictorConfig::lewm_default(),
            action_dim,
            action_smoothed_dim: 10,
            action_mlp_scale: 4,
            projector_hidden_dim: 2048,
            sigreg_knots: 17,
            sigreg_num_proj: 1024,
            sigreg_weight: 0.09,
            history_size: 3,
            num_preds: 1,
        }
    }

    /// Compact configuration for fast local CPU demos and PyTorch parity verification.
    pub fn micro(action_dim: usize) -> Self {
        Self {
            vit: ViTConfig::micro(),
            predictor: ARPredictorConfig::micro(),
            action_dim,
            action_smoothed_dim: action_dim,
            action_mlp_scale: 4,
            projector_hidden_dim: 64,
            sigreg_knots: 17,
            sigreg_num_proj: 64,
            sigreg_weight: 0.09,
            history_size: 3,
            num_preds: 1,
        }
    }
}

/// Output of the LeWorldModel training objective (`lejepa_forward` in `train.py`).
#[derive(Debug, Clone, Copy)]
pub struct LeWmLoss {
    pub pred_loss: f32,
    pub sigreg_loss: f32,
    pub total_loss: f32,
}

/// Complete LeWorldModel JEPA: ViT encoder + BN MLP projector + action embedder + ARPredictor + SIGReg.
#[derive(Debug, Clone)]
pub struct LeWorldModel {
    pub config: LeWorldModelConfig,
    pub encoder: ViTEncoder,
    pub projector: MlpProjector,
    pub action_encoder: Embedder,
    pub predictor: ARPredictor,
    pub pred_proj: MlpProjector,
    pub sigreg: SIGReg,
}

impl LeWorldModel {
    pub fn randn(config: LeWorldModelConfig, rng: &mut Rng) -> Self {
        let d = config.vit.hidden_size;
        let encoder = ViTEncoder::randn(config.vit.clone(), rng);
        let projector = MlpProjector::randn_batchnorm(d, config.projector_hidden_dim, d, rng);
        let action_encoder = Embedder::randn(
            config.action_dim,
            config.action_smoothed_dim,
            d,
            config.action_mlp_scale,
            rng,
        );
        let predictor = ARPredictor::randn(&config.predictor, rng);
        let pred_proj = MlpProjector::randn_batchnorm(d, config.projector_hidden_dim, d, rng);
        let sigreg = SIGReg::new(config.sigreg_knots, config.sigreg_num_proj);

        Self {
            config,
            encoder,
            projector,
            action_encoder,
            predictor,
            pred_proj,
            sigreg,
        }
    }

    pub fn from_state_dict(sd: &StateDict, config: LeWorldModelConfig, bn_training: bool) -> Self {
        let encoder = ViTEncoder::from_state_dict(sd, "encoder", config.vit.clone());
        let projector = MlpProjector::from_state_dict_batchnorm(sd, "projector", bn_training);
        let action_encoder = Embedder::from_state_dict(sd, "action_encoder");
        let predictor = ARPredictor::from_state_dict(sd, "predictor", &config.predictor);
        let pred_proj = MlpProjector::from_state_dict_batchnorm(sd, "pred_proj", bn_training);
        let sigreg = SIGReg::new(config.sigreg_knots, config.sigreg_num_proj);

        Self {
            config,
            encoder,
            projector,
            action_encoder,
            predictor,
            pred_proj,
            sigreg,
        }
    }

    /// Encode observation sequences `(B, T, C, H, W)` -> latent embeddings `(B, T, D)`.
    pub fn encode_pixels(&self, pixels: &Tensor) -> Tensor {
        assert_eq!(pixels.ndim(), 5, "pixels must be (B, T, C, H, W)");
        let b = pixels.shape()[0];
        let t = pixels.shape()[1];
        let c = pixels.shape()[2];
        let h = pixels.shape()[3];
        let w = pixels.shape()[4];

        let flat = pixels.reshape(&[b * t, c, h, w]);
        let cls = self.encoder.forward_cls(&flat);
        let emb = self.projector.forward(&cls);
        let d = emb.shape()[1];
        emb.reshape(&[b, t, d])
    }

    /// Encode action sequences `(B, T, action_dim)` -> `(B, T, D)`.
    pub fn encode_actions(&self, actions: &Tensor) -> Tensor {
        let clean = actions.nan_to_num(0.0);
        self.action_encoder.forward(&clean)
    }

    /// Predict next-step latent embeddings from `(emb: (B, T, D), act_emb: (B, T, D))`.
    pub fn predict(&self, emb: &Tensor, act_emb: &Tensor) -> Tensor {
        let b = emb.shape()[0];
        let t = emb.shape()[1];
        let preds = self.predictor.forward(emb, act_emb);
        let d = preds.shape()[2];
        let flat = preds.reshape(&[b * t, d]);
        self.pred_proj.forward(&flat).reshape(&[b, t, d])
    }

    /// Compute the two-term LeWorldModel loss (`pred_loss + lambda * sigreg_loss`).
    ///
    /// Matches `lejepa_forward` in `lucas-maes/le-wm/train.py`. Pass `proj_matrix: Some(&A)`
    /// for deterministic parity checks, or `None` with an `Rng` to sample fresh projections.
    pub fn compute_loss(
        &self,
        pixels: &Tensor,
        actions: &Tensor,
        proj_matrix: Option<&Tensor>,
        rng: Option<&mut Rng>,
    ) -> LeWmLoss {
        let emb = self.encode_pixels(pixels);
        let act_emb = self.encode_actions(actions);

        assert_eq!(actions.shape()[0], pixels.shape()[0]);
        let ctx_len = self.config.history_size;
        let n_preds = self.config.num_preds;
        let total_t = emb.shape()[1];
        assert!(
            total_t >= ctx_len + n_preds,
            "Sequence length {total_t} must be >= history_size + num_preds"
        );

        let ctx_emb = emb.slice_axis(1, 0, ctx_len);
        let ctx_act = act_emb.slice_axis(1, 0, ctx_len);
        let tgt_emb = emb.slice_axis(1, n_preds, n_preds + ctx_len);

        let pred_emb = self.predict(&ctx_emb, &ctx_act);
        let pred_loss = pred_emb.sub(&tgt_emb).pow2().mean_all();

        let emb_tbd = emb.transpose(0, 1);
        let sigreg_loss = match proj_matrix {
            Some(a) => self.sigreg.forward_with_projections(&emb_tbd, a),
            None => self
                .sigreg
                .forward(&emb_tbd, rng.expect("Need proj_matrix or rng")),
        };

        LeWmLoss {
            pred_loss,
            sigreg_loss,
            total_loss: pred_loss + self.config.sigreg_weight * sigreg_loss,
        }
    }

    /// Autoregressive latent rollout matching `JEPA.rollout` in `lucas-maes/le-wm/jepa.py`.
    ///
    /// - `init_pixels`: `(B, S, H, C, H_img, W_img)` (only `[:, 0]` is encoded, matching PyTorch)
    /// - `action_sequence`: `(B, S, T, action_dim)` where `T >= H`
    /// - Returns `predicted_emb`: `(B, S, T + 1, D)`
    pub fn rollout(
        &self,
        init_pixels: &Tensor,
        action_sequence: &Tensor,
        history_size: usize,
    ) -> Tensor {
        assert_eq!(
            init_pixels.ndim(),
            6,
            "init_pixels must be (B, S, H, C, H_img, W_img)"
        );
        assert_eq!(
            action_sequence.ndim(),
            4,
            "action_sequence must be (B, S, T, A)"
        );

        let b = action_sequence.shape()[0];
        let s = action_sequence.shape()[1];
        let t_total = action_sequence.shape()[2];
        let a_dim = action_sequence.shape()[3];
        let h_init = init_pixels.shape()[2];
        assert!(
            t_total >= h_init,
            "action horizon T must be >= initial history H"
        );
        assert!(h_init > 0 && history_size > 0 && history_size <= self.config.predictor.num_frames);
        assert_eq!(init_pixels.shape()[0], b);
        assert_eq!(a_dim, self.config.action_dim);

        // Encode initial pixels from sample 0: (B, H, C, H_img, W_img) -> (B, H, D)
        let init_pix_0 = init_pixels.select(1, 0);
        let init_emb = self.encode_pixels(&init_pix_0);
        let d = init_emb.shape()[2];

        // Expand across S candidates and flatten (B*S, H, D)
        let mut emb = init_emb
            .unsqueeze(1)
            .expand(&[b, s, h_init, d])
            .reshape(&[b * s, h_init, d]);

        let actions = action_sequence.reshape(&[b * s, t_total, a_dim]);
        let encoded = self.encode_actions(&actions);
        for end in h_init..=t_total {
            let start = end.saturating_sub(history_size);
            let preds = self.predict(
                &emb.slice_axis(1, start, end),
                &encoded.slice_axis(1, start, end),
            );
            let next = preds.slice_axis(1, end - start - 1, end - start);
            emb = Tensor::cat(&[&emb, &next], 1);
        }
        let final_t = emb.shape()[1];
        emb.reshape(&[b, s, final_t, d])
    }

    /// Last-step squared-error planning cost (`JEPA.criterion` in `jepa.py`).
    ///
    /// - `predicted_emb`: `(B, S, T_pred, D)`
    /// - `goal_emb`: `(B, T_goal, D)` (uses the last time step)
    /// - Returns cost of shape `(B, S)`.
    pub fn criterion(&self, predicted_emb: &Tensor, goal_emb: &Tensor) -> Tensor {
        assert_eq!(
            predicted_emb.ndim(),
            4,
            "predicted_emb must be (B, S, T, D)"
        );
        assert_eq!(goal_emb.ndim(), 3, "goal_emb must be (B, T_goal, D)");
        let b = predicted_emb.shape()[0];
        let s = predicted_emb.shape()[1];
        let t_pred = predicted_emb.shape()[2];
        let d = predicted_emb.shape()[3];
        let t_goal = goal_emb.shape()[1];

        let pred_last = predicted_emb.slice_axis(2, t_pred - 1, t_pred); // (B, S, 1, D)
        let goal_last = goal_emb
            .slice_axis(1, t_goal - 1, t_goal) // (B, 1, D)
            .unsqueeze(1) // (B, 1, 1, D)
            .expand(&[b, s, 1, d]);

        let sq_err = pred_last.sub(&goal_last).pow2();
        // Sum over dims 2 and 3 -> (B, S)
        sq_err.sum_dim(3, false).sum_dim(2, false)
    }

    /// End-to-end goal-conditioned planning cost (`JEPA.get_cost` in `jepa.py`).
    ///
    /// - `init_pixels`: `(B, S, H, C, H_img, W_img)`
    /// - `goal_pixels`: `(B, S, T_goal, C, H_img, W_img)`
    /// - `action_candidates`: `(B, S, T, action_dim)`
    /// - Returns cost `(B, S)`.
    pub fn get_cost(
        &self,
        init_pixels: &Tensor,
        goal_pixels: &Tensor,
        action_candidates: &Tensor,
        history_size: usize,
    ) -> Tensor {
        let goal_pix_0 = goal_pixels.select(1, 0); // (B, T_goal, C, H, W)
        let goal_emb = self.encode_pixels(&goal_pix_0);
        let pred_emb = self.rollout(init_pixels, action_candidates, history_size);
        self.criterion(&pred_emb, &goal_emb)
    }

    pub fn num_params(&self) -> usize {
        self.encoder.num_params()
            + self.projector.num_params()
            + self.action_encoder.num_params()
            + self.predictor.num_params()
            + self.pred_proj.num_params()
    }
}
