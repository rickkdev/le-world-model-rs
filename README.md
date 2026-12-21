# le-world-model-rs

Learn how [LeWorldModel](https://github.com/lucas-maes/le-wm) predicts the next observation **without drawing the next frame**. This CPU-only Rust implementation has no crate dependencies. It evaluates the forward pass and loss, not backpropagation or training. No pretrained weights are included.

The micro model matches our [PyTorch reference](scripts/generate_pytorch_fixtures.py) within **1e-4 absolute error** on 13 checks. Both use the same inputs, weights, BatchNorm running statistics and SIGReg directions. This is not a full-size checkpoint comparison.

Try changing an action in the [demo](examples/demo.rs). At initialization the AdaLN gates are zero, so actions cannot affect predictions. The planning example randomizes those gates to show how actions influence the cost. A lower cost here means a closer final embedding, not successful control of a real robot.

## Architecture

```
Pixels o_t (B, T, C, H, W) ──► ViTEncoder ([CLS]) ──► MlpProjector (BatchNorm1d) ──► z_t (B, T, D)
                                                                                         │
Actions a_t (B, T, A)      ──► Embedder (Conv1d + SiLU MLP) ──────────────────────► c_t  │
                                                                                     │   │
                                                                                     ▼   ▼
                                                  ARPredictor (Causal Attn + AdaLN-Zero) ──► pred_proj ──► ẑ_{t+1}

Loss = MSE(ẑ_{t+1}, z_{t+1}) + λ · SIGReg(z)      (λ = 0.09, Epps-Pulley Gaussian regularizer)
```

### Building Blocks (`src/`)

| Module | Contents |
| --- | --- |
| `src/tensor.rs` | Pure-Rust N-D `f32` `Tensor`, broadcasting, batched `matmul`, approximate `erf`-based `GELU`, `SiLU`, `Softmax`, deterministic `Rng` |
| `src/nn.rs` | `Linear`, `LayerNorm`, `BatchNorm1d` (train & eval), `Conv1d`, `Conv2d` |
| `src/vit.rs` | `ViTEncoder` matching HuggingFace `ViTModel` (`ViTConfig::lewm_tiny()` and `micro()`) |
| `src/blocks.rs` | `modulate`, `FeedForward`, causal `Attention`, AdaLN-Zero `ConditionalBlock`, `ConditionalTransformer`, `ARPredictor`, `Embedder`, `MlpProjector` |
| `src/sigreg.rs` | `SIGReg` — Sketch Isotropic Gaussian Regularizer (Epps-Pulley characteristic-function test) |
| `src/jepa.rs` | `LeWorldModel` (`encode_pixels`, `encode_actions`, `predict`, `compute_loss`, `rollout`, `criterion`, `get_cost`) |
| `src/planner.rs` | `plan_cem` — Cross-Entropy Method (CEM) latent-space planner |
| `src/io.rs` | Zero-dependency `LEWM0001` binary `StateDict` archive for loading PyTorch weights |

## Quickstart

Requires only a Rust 1.88+ toolchain (`cargo`):

```bash
# Run unit tests + PyTorch numerical parity suite (< 1e-4)
cargo test -- --nocapture

# Run the local demo (model parameter breakdown, two-term loss, SIGReg anti-collapse, CEM planner)
cargo run --release --example demo
```

### Re-generating PyTorch Golden Fixtures (optional)

The repo ships with `tests/fixtures/lewm_pytorch_golden.bin` so `cargo test` verifies PyTorch parity out of the box without Python. To regenerate and re-verify against your own PyTorch installation:

```bash
python3 -m pip install torch numpy
python3 scripts/generate_pytorch_fixtures.py
cargo test --test pytorch_parity -- --nocapture
```

## PyTorch Parity Results

Measured against `torch==2.14.1+cpu` with `tests/fixtures/lewm_pytorch_golden.bin` (tolerance `1e-4`):

| Block | `max_abs_diff` | Status |
| --- | ---: | --- |
| `ViTEncoder ([CLS])` | `9.537e-7` | PASS |
| `MlpProjector (BN1d)` | `2.533e-7` | PASS |
| `JEPA::encode_pixels` | `2.533e-7` | PASS |
| `Embedder (Action)` | `8.941e-8` | PASS |
| `Attention (Causal)` | `4.768e-7` | PASS |
| `ConditionalBlock (AdaLN)` | `2.682e-7` | PASS |
| `ARPredictor` | `3.576e-7` | PASS |
| `JEPA::predict` | `1.639e-7` | PASS |
| `Loss: pred_loss` | `7.451e-9` | PASS |
| `Loss: SIGReg` | `0.000e0` | PASS |
| `Loss: total_loss` | `1.490e-8` | PASS |
| `JEPA::rollout` | `2.980e-7` | PASS |
| `JEPA::get_cost` | `1.907e-6` | PASS |

## License

MIT — see [LICENSE](LICENSE).
