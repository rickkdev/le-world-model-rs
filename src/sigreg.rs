//! SIGReg — Sketch Isotropic Gaussian Regularizer (`SIGReg` in `lucas-maes/le-wm/module.py`).
//!
//! Prevents representation collapse in LeWorldModel without EMA target encoders, stop-gradients,
//! or multi-term VICReg heuristics. Projects latent embeddings onto random unit directions and
//! measures non-Gaussianity via the 1D Epps-Pulley characteristic-function test statistic.

use crate::tensor::{Rng, Tensor};

/// Sketch Isotropic Gaussian Regularizer (Epps-Pulley test over random 1D slices).
#[derive(Debug, Clone)]
pub struct SIGReg {
    pub knots: usize,
    pub num_proj: usize,
    /// Quadrature knots `t = linspace(0, 3, knots)`, shape `(knots,)`.
    pub t: Tensor,
    /// Standard normal characteristic function `phi(t) = exp(-t^2 / 2)`, shape `(knots,)`.
    pub phi: Tensor,
    /// Trapezoidal quadrature weights multiplied by `phi(t)`, shape `(knots,)`.
    pub weights: Tensor,
}

impl SIGReg {
    /// Construct SIGReg with `knots` quadrature points (default 17) and `num_proj` random slices (default 1024).
    pub fn new(knots: usize, num_proj: usize) -> Self {
        assert!(knots >= 2, "SIGReg requires knots >= 2");
        let t = Tensor::linspace(0.0, 3.0, knots);
        let dt = 3.0 / (knots - 1) as f32;
        let mut w_data = vec![2.0 * dt; knots];
        w_data[0] = dt;
        w_data[knots - 1] = dt;
        let raw_w = Tensor::from_vec(w_data, vec![knots]);
        let phi = t.pow2().scale(-0.5).exp();
        let weights = raw_w.mul(&phi);

        Self {
            knots,
            num_proj,
            t,
            phi,
            weights,
        }
    }

    pub fn default_lewm() -> Self {
        Self::new(17, 1024)
    }

    /// Compute the SIGReg loss using an explicit unit-column projection matrix `a: (D, num_proj)`.
    ///
    /// `proj` has shape `(T, B, D)` (time-major, matching `emb.transpose(0, 1)` in `train.py`).
    pub fn forward_with_projections(&self, proj: &Tensor, a: &Tensor) -> f32 {
        assert_eq!(proj.ndim(), 3, "SIGReg expects (T, B, D)");
        assert_eq!(a.ndim(), 2, "Projection matrix A must be 2D (D, num_proj)");
        let b = proj.shape()[1] as f32;
        let d = proj.shape()[2];
        assert_eq!(a.shape()[0], d, "Projection matrix row dim mismatch");

        // (T, B, D) @ (D, num_proj) -> (T, B, num_proj)
        let projected = proj.matmul(a);
        // (T, B, num_proj, 1) * (knots,) -> (T, B, num_proj, knots)
        let x_t = projected.unsqueeze(3).mul(&self.t);

        // Mean over batch dimension (dim 1 = -3) -> (T, num_proj, knots)
        let cos_mean = x_t.cos().mean_dim(1, false);
        let sin_mean = x_t.sin().mean_dim(1, false);

        // err = (cos_mean - phi)^2 + sin_mean^2, shape (T, num_proj, knots)
        let err = cos_mean.sub(&self.phi).pow2().add(&sin_mean.pow2());

        // Quadrature integral: (err @ weights) * B -> (T, num_proj)
        let statistic = err.matmul(&self.weights).scale(b);
        statistic.mean_all()
    }

    /// Compute the SIGReg loss by sampling `num_proj` random unit vectors from `rng`.
    pub fn forward(&self, proj: &Tensor, rng: &mut Rng) -> f32 {
        let d = proj.shape()[2];
        let a = Tensor::randn(&[d, self.num_proj], rng).normalize_columns_l2();
        self.forward_with_projections(proj, &a)
    }
}
