# Latent Flow Matching

## 1. Overview

This repository is an independent PyTorch implementation of unconditional latent-space Flow Matching for 256×256 image generation on AFHQv2 and FFHQ. It trains a 347.8M-parameter U-Net in the latent space of a frozen Stable Diffusion VAE and supports Euler, Heun, and RK4 sampling at inference. With 100-step Euler sampling, the models reach an FID-50k of 4.88 on AFHQv2 and 5.52 on FFHQ; in solver ablations, RK4 gets close to the same quality in just 5 steps (20 forward passes).

An earlier CIFAR-10 pixel-space implementation (`models/pixel_unet.py`) is also kept in the repo, though this README focuses on the latent models.

| AFHQv2 (100k checkpoint) | FFHQ (300k checkpoint) |
| :---: | :---: |
| ![AFHQv2 generation](assets/afhqv2_generation.gif) | ![FFHQ generation](assets/ffhq_generation.gif) |

*100-step generation from Gaussian noise to 256×256 images.*

## 2. Experimental Results

### 2.1 Quantitative Results

| Dataset | Checkpoint | Resolution | FID ↓ | KID (×1000) ↓ | Precision ↑ | Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AFHQv2** | 100k | 256×256 | 4.88 | 1.37 ± 0.24 | 0.659 | 0.493 |
| **FFHQ** | 300k | 256×256 | 5.52 | 2.45 ± 0.40 | 0.707 | 0.497 |

All metrics were computed from 50,000 generated images using EMA weights and 100-step Euler sampling. FID is measured against each dataset's own reference statistics (evaluated against Clean-FID's external reference statistics, FFHQ scores 6.16).

### 2.2 Qualitative Samples

**AFHQv2 (Curated 4×4)**
![AFHQv2 curated samples](assets/afhqv2_curated.png)

*16 curated samples selected from a pool of 256 (100k checkpoint).*

**AFHQv2 (Uncurated 8×8)**
![AFHQv2 uncurated samples](assets/afhqv2_uncurated.png)

*64 consecutive uncurated seeds (0–63), 100k EMA checkpoint, 100-step Euler.*

**FFHQ (Uncurated 8×8)**
![FFHQ uncurated samples](assets/ffhq_uncurated.png)

*64 consecutive uncurated seeds (0–63), 300k EMA checkpoint, 100-step Euler.*

### 2.3 Checkpoint Convergence and Matched-NFE Solver Ablation

| AFHQv2 Convergence | FFHQ Convergence |
| :---: | :---: |
| ![AFHQv2 convergence](assets/afhqv2_convergence.png) | ![FFHQ convergence](assets/ffhq_convergence.png) |

*Full table: [`assets/table_checkpoint_fid.csv`](assets/table_checkpoint_fid.csv)*

Both plots track FID-5k across training. AFHQv2 reaches its lowest FID at 100k steps (6.64) and worsens afterward, so 100k is the selected release checkpoint. FFHQ keeps improving through 350k, but the gain from 300k (8.76) to 350k (8.74) is negligible, so 300k was used for full evaluation and release.

| AFHQv2 Solver Ablation | FFHQ Solver Ablation |
| :---: | :---: |
| ![AFHQv2 solver ablation](assets/afhqv2_solver_ablation.png) | ![FFHQ solver ablation](assets/ffhq_solver_ablation.png) |

*Full table: [`assets/table_solver_ablation.csv`](assets/table_solver_ablation.csv)*

To compare solvers fairly, both plots match **NFE** (number of forward passes through the U-Net) on 5,000 generated samples: Euler takes 1 pass per step, Heun takes 2, and RK4 takes 4. In just 5 steps (20 NFE), RK4 lands within ~3% of 100-step Euler while using 80% fewer network passes. Higher-order solvers are not strictly better, as on AFHQv2, Heun has its worst FID at 12 NFE and Euler slightly outperforms both Heun and RK4 at 100 NFE.

<details>
<summary><strong>2.4 Supplementary Diagnostics (VAE Reconstruction, Matched Precision/Recall, Nearest-Neighbor Check)</strong></summary>

| Diagnostic | AFHQv2 (100k) | FFHQ (300k) |
| :--- | :---: | :---: |
| **VAE Reconstruction FID** *(det. / stoch.)* | 0.84 / 0.84 | 0.49 / 0.49 *(1.19 Clean-FID)* |
| **Matched Precision** *(10k vs. 10k, 3 trials)* | 0.692 ± 0.004 | 0.738 ± 0.009 |
| **Matched Recall** *(10k vs. 10k, 3 trials)* | 0.555 ± 0.001 | 0.532 ± 0.001 |
| **Nearest-Neighbor Ratio < 0.65** *(L2 / Cosine, n=1,000)* | 0.000 / 0.002 | 0.000 / 0.000 |

VAE reconstruction FID shows how much image quality the frozen VAE preserves on its own. Matched precision and recall compare equal 10k real and generated pools, since the main table uses different real-dataset sizes. The nearest-neighbor check reports the fraction of the first 1,000 samples flagged with a distance ratio below 0.65, acting as a quick check for copying, but not being proof against memorization.

</details>

## 3. Architecture and Formulation

### 3.1 Flow Matching Objective and Latent Representation

Both training and inference run in the latent space of a frozen `stabilityai/sd-vae-ft-ema` encoder/decoder, which maps `[B, 3, 256, 256]` RGB images to `[B, 4, 32, 32]` latents. Before entering the U-Net, latents are scaled by a factor of $0.18215$, and prior to decoding, they are divided by $0.18215$.

Given source noise $x_0 \sim \mathcal{N}(0, I)$ and a scaled data latent $x_1$, the linear probability path and target velocity for $t \in [0, 1]$ are:

$$x_t = (1 - t)x_0 + t x_1, \qquad u_t = x_1 - x_0$$

The velocity network $v_\theta(x_t, t)$ is trained by MSE regression:

$$\mathcal{L}(\theta) = \mathbb{E}_{t, x_0, x_1} \left[ \lVert v_\theta(x_t, t) - (x_1 - x_0) \rVert_2^2 \right]$$

Inference randomly samples Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ and integrates the learned ODE

$$\frac{dx}{dt} = v_\theta(x, t)$$

from $t = 0$ to $t = 1$. The final output $x_1$ is then divided by $0.18215$ and decoded into RGB.

### 3.2 Latent U-Net Velocity Network

| Stage | Resolution | Blocks | Channels | Attention Heads (64-dim/head) |
| :--- | :---: | :--- | :---: | :---: |
| **Encoder 0** | 32×32 | ResBlock ×2 → AvgPool | 256 | None |
| **Encoder 1** | 16×16 | (ResBlock → Attn) ×2 → AvgPool | 512 | 8 |
| **Encoder 2** | 8×8 | (ResBlock → Attn) ×2 → AvgPool | 768 | 12 |
| **Encoder 3** | 4×4 | (ResBlock → Attn) ×2 | 1024 | 16 |
| **Bottleneck** | 4×4 | ResBlock → Attn → ResBlock | 1024 | 16 |
| **Decoder 0** | 4×4 | (ResBlock → Attn) ×3 → Upsample | 1024 | 16 |
| **Decoder 1** | 8×8 | (ResBlock → Attn) ×3 → Upsample | 768 | 12 |
| **Decoder 2** | 16×16 | (ResBlock → Attn) ×3 → Upsample | 512 | 8 |
| **Decoder 3** | 32×32 | ResBlock ×3 | 256 | None |

*Total parameters: **347.8M** across `[B, 4, 32, 32]` inputs/outputs (16 self-attention blocks total; none at 32×32).*

Spatial self-attention uses 64-dim attention heads (scaled by $1/\sqrt{64}$), a fused `1x1` QKV projection, and zero-initialized `1x1` output projections so each attention block begins as an identity map.

Normalization and sampling consist of GroupNorm with 8 groups inside the ResBlocks and 32 groups before attention and the final convolution layer. `2x2` average pooling is applied to downsample, and `2x` nearest-neighbor interpolation is used for upsampling. Dropout is set to 0.

Timestep conditioning is obtained via a 256-dimensional sinusoidal embedding of $t \cdot 1000$ passed through a 2-layer `Linear -> SiLU -> Linear` MLP with a hidden dimension of 1024. Afterwards, it is injected into each ResBlock after its second GroupNorm through a scale-and-shift operation, $h \cdot (1 + \gamma) + \beta$.

### 3.3 Numerical ODE Solvers

With step size $h = \frac{1}{N}$:

- **Euler:** $x_{t+h} = x_t + h v_\theta(x_t, t)$
- **Heun:** $k_1 = v_\theta(x_t, t), \quad k_2 = v_\theta(x_t + h k_1, t + h), \quad x_{t+h} = x_t + \frac{h}{2}(k_1 + k_2)$
- **RK4:** $k_1 = v_\theta(x_t, t), \quad k_2 = v_\theta(x_t + \frac{h}{2}k_1, t + \frac{h}{2}), \quad k_3 = v_\theta(x_t + \frac{h}{2}k_2, t + \frac{h}{2}), \quad k_4 = v_\theta(x_t + h k_3, t + h), \quad x_{t+h} = x_t + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)$

| Solver | NFE / Step | Theoretical Order | Verified FP64 Order |
| :--- | :---: | :---: | :---: |
| **Euler** | 1 | 1 | 0.96 |
| **Heun** | 2 | 2 | 1.97 |
| **RK4** | 4 | 4 | 3.96 |

Because RK4 reduces integration error at $O(h^4)$ instead of Euler's $O(h)$, 5 RK4 steps (20 NFE) nearly match 100-step Euler in Section 2.3. At 100 NFE, integration error is already small relative to the learned model's own error, so all three solvers converge to similar FID.

## 4. Training and Evaluation Methodology

### 4.1 Datasets and Stochastic Posterior Caching

The datasets used for training were AFHQv2 (15,803 images) and FFHQ (70,000 images) at 256×256 with no held-out split. Horizontal-flip augmentation was applied to images and both original and flipped images were pre-encoded into unscaled FP16 `(mean, std)` CPU caches so the VAE encoder did not have to be run every training step. On every training step, either the original or flipped cached posterior is picked at random and a fresh latent is sampled in FP32 with the scaling factor applied once in order for the model to train on the full VAE posterior rather than deterministic means:

$$x_1 = 0.18215 \cdot (\mu + \sigma \odot \epsilon), \qquad \epsilon \sim \mathcal{N}(0, I)$$

### 4.2 Optimization and Adaptive EMA

| Setting | Value |
| :--- | :--- |
| **Batch size** | 64 |
| **Optimizer** | AdamW ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$) |
| **Learning rate** | `5e-5` (5,000-step warmup) |
| **Weight decay / Grad clip** | `0.0` / `1.0` |
| **Precision** | `bfloat16` autocast (CUDA) |
| **EMA decay** | `0.9999` (adaptive warmup) |
| **Training seed** | `1` |
| **Selected checkpoints** | AFHQv2: 100k steps; FFHQ: 300k steps |

Rather than holding EMA decay fixed from step 1, it climbs toward `0.9999` early in training so initial random weights do not heavily bias the moving average. All reported evaluations and generated samples use EMA weights instead of raw training weights.

### 4.3 Evaluation Protocol and Methodological Notes

A total of 50,000 generated samples using EMA weights and the 100-step Euler ODE solver were used to compute the FID, KID, Precision, and Recall metrics. Checkpoint sweeps and matched-NFE solver ablations were evaluated on 5,000 samples. Note that matching seeds won't yield identical images across the two studies, as the checkpoint sweeps use the global PyTorch RNG while solver ablations reuse the same starting noise across solvers via a separate RNG.

## 5. Installation, Repository Structure, and Usage

### 5.1 Repository Structure

```text
FlowMatching/
├── models/
│   ├── __init__.py
│   ├── unet.py            # 347.8M-parameter latent U-Net
│   ├── vae.py             # Frozen Stable Diffusion VAE wrapper
│   └── pixel_unet.py      # Historical 86.2M CIFAR-10 pixel-space U-Net
├── config.py              # Training and inference configuration dataclasses
├── flow_matching.py       # Linear probability path and target velocity
├── prepare_latents.py     # Python API for building FP16 VAE posterior caches
├── data.py                # Dataset loading and stochastic posterior resampling
├── train_latent.py        # Latent-space Flow Matching training CLI
├── latent_sample.py       # Latent inference CLI (Euler, Heun, RK4)
├── train.py               # Historical pixel-space training script (CIFAR-10)
├── sample.py              # Historical pixel-space sampling script (CIFAR-10)
├── evaluation.py          # Historical pixel-space evaluation script (CIFAR-10)
├── overfit.py             # Historical pixel-space overfitting script (CIFAR-10)
├── tests/                 # 25 unit and integration tests across 8 files
├── assets/                # Figures, sample grids, GIFs, and result CSVs
├── requirements.txt       # Runtime dependencies
├── requirements-dev.txt   # Runtime + test dependencies
└── LICENSE                # MIT License
```

The pixel-space CIFAR-10 files (`models/pixel_unet.py`, `train.py`, `sample.py`, `evaluation.py`, `overfit.py`) are kept from earlier work, though this README covers only the latent-space pipeline.

### 5.2 Installation and Checkpoints

Clone the repository and install PyTorch (matching your CUDA, Apple Silicon MPS, or CPU setup from [pytorch.org](https://pytorch.org/get-started/locally/)) along with the project dependencies:

```bash
git clone https://github.com/alexandergigliottipetruska/FlowMatching.git
cd FlowMatching
pip install -r requirements.txt
```

Requires Python 3.10+. To run the test suite, install the dev dependencies instead (`pip install -r requirements-dev.txt`). Experiments were trained and evaluated with Python 3.12, PyTorch 2.7.1 (`cu126`), `diffusers` 0.43.0, and `safetensors` 0.8.0.

The frozen VAE (`stabilityai/sd-vae-ft-ema`) downloads automatically from Hugging Face on first use.

**Release Checkpoints**

Inference-only FP32 EMA weights are hosted on Hugging Face at [`MiracleInvoker3331/FlowMatching`](https://huggingface.co/MiracleInvoker3331/FlowMatching):

| Dataset | Checkpoint | Size | Download | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
| **AFHQv2** | 100k EMA | 1.39 GB | [`afhqv2_100k_ema_fp32.pt`](https://huggingface.co/MiracleInvoker3331/FlowMatching/resolve/main/afhqv2/afhqv2_100k_ema_fp32.pt) | `140b7963126b11340583731fd603cc3d8022f757303925b59bcfd179eae95293` |
| **FFHQ** | 300k EMA | 1.39 GB | [`ffhq_300k_ema_fp32.pt`](https://huggingface.co/MiracleInvoker3331/FlowMatching/resolve/main/FFHQ/ffhq_300k_ema_fp32.pt) | `7550e0202842de56534104ad3c021c1ce7d1f7cf3b4a040a23e225bfbe4f04cd` |

Checkpoints are for non-commercial research use only, following the AFHQv2 and FFHQ dataset licenses.

### 5.3 Image Generation

Generate a sample grid using `latent_sample.py`. Outputs are saved as `imagegeneration.png` inside `--output-dir`.

**100-step Euler (matches main evaluation settings):**
```bash
python latent_sample.py \
  --checkpoint-path path/to/afhqv2_100k_ema_fp32.pt \
  --device cuda \
  --solver euler \
  --num-steps 100 \
  --batch-size 16 \
  --seed 1 \
  --output-dir outputs/afhqv2_samples
```

**Fast 5-step RK4 (20 forward passes):**
```bash
python latent_sample.py \
  --checkpoint-path path/to/ffhq_300k_ema_fp32.pt \
  --device cuda \
  --solver rk4 \
  --num-steps 5 \
  --batch-size 16 \
  --seed 1 \
  --output-dir outputs/ffhq_samples
```

* `--device` accepts `cuda`, `mps`, or `cpu`.
* `--solver` accepts `euler`, `heun`, or `rk4`.
* `--num-steps` sets integration steps, not forward passes (NFE). Total forward passes per batch are `1 × num_steps` for Euler, `2 × num_steps` for Heun, and `4 × num_steps` for RK4.

### 5.4 Preparing Latents and Training

Before training, pre-encode the dataset (images and horizontal flips) into an FP16 posterior cache. `prepare_latents.py` exposes a Python API rather than a standalone CLI:

```python
from torch.utils.data import DataLoader
from data import ImageDataset
from models.vae import VAE
from prepare_latents import build_posterior_cache

dataset = ImageDataset("path/to/images")  # recursively loads *.png, yields [3, 256, 256] tensors in [-1, 1]
vae = VAE()

# DataLoader must use drop_last=False to encode every image
dataloader = DataLoader(dataset, batch_size=64, shuffle=False, drop_last=False)
build_posterior_cache(dataloader, vae=vae, device="cuda", save_path="latents_cache.pt")
```

Then run latent training with `train_latent.py` (which loads the cache via `load_posterior_cache` in `data.py` and applies stochastic posterior resampling during training):

```bash
python train_latent.py \
  --cache-path latents_cache.pt \
  --max-steps 100000 \
  --batch-size 64 \
  --learning-rate 5e-5 \
  --warmup-steps 5000 \
  --ema-decay 0.9999 \
  --grad-clip 1.0 \
  --checkpoint-interval 25000 \
  --device cuda \
  --output-dir outputs/latent_checkpoints
```

Training uses AdamW and automatically enables `bfloat16` autocast on CUDA. Checkpoints are written every `--checkpoint-interval` steps, and interrupted runs can be resumed by passing `--resume-from path/to/checkpoint.pt`.

## 6. Testing and Verification

The repository includes 25 tests across 8 files in `tests/` (`25 passed, 0 failed, 0 skipped`). Run the suite from the repository root with:

```bash
python -m pytest
```

The published test suite covers:
- **Flow Matching & Sampling (5 tests):** probability path construction, velocity targets, and Euler sampling (`test_flow_matching.py`, `test_inference.py`).
- **Model Components (15 tests):** residual blocks, spatial self-attention, output shapes, and gradient flow (`test_resnet_block.py`, `test_spatial_attention_block.py`, `test_unet.py`, `test_scaled_unet.py`).
- **Training & VAE (5 tests):** optimization, checkpoint persistence, overfitting sanity checks, and pretrained VAE posterior extraction (`test_training_loop.py`, `test_vae.py`).

*Note: `test_vae.py` downloads `stabilityai/sd-vae-ft-ema` from Hugging Face on first run (and requires `pytest` from the dev dependencies).*

**Additional Offline Verification**

Separate from the published `pytest` suite, the latent pipeline was also verified offline prior to release across posterior-cache creation and resampling, full latent training steps, EMA updates, analytical solver convergence (Euler, Heun, and RK4), and end-to-end checkpoint inference on CPU and MPS. These standalone validation harnesses are not part of the public repository.

## 7. Scope and Limitations

- **Unconditional scope:** Generation is strictly unconditional (no class or text conditioning) and fixed at 256×256 resolution across two narrow domains (AFHQv2 and FFHQ).
- **Frozen VAE:** Image quality and fine detail are bounded by the pretrained Stable Diffusion VAE, which was never fine-tuned on these datasets.
- **No held-out split:** Both models were trained on the full datasets without a separate test split, and the 1,000-sample nearest-neighbor check only screens for obvious copying rather than proving the absence of memorization.
- **Evaluation sensitivity:** FID depends on the reference statistics used (e.g., 5.52 local vs. 6.16 Clean-FID on FFHQ). Checkpoint sweeps and solver ablations also drew initial Gaussian noise from different RNG setups (global PyTorch RNG vs. an isolated generator), so matching seeds do not produce identical image sets across the two studies.
- **Solver trade-offs:** While RK4 performs strongly at low evaluation budgets, higher-order solvers do not win everywhere, and fewer forward passes do not guarantee a proportional wall-clock speedup.
- **Public evaluation scope:** The cluster scripts used for the 50k evaluations are not part of this repository; `evaluation.py` is from the older CIFAR-10 pixel-space code.

## 8. References and Licensing

### References

**Methods and Architecture**
- **Flow Matching:** Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, *Flow Matching for Generative Modeling*, ICLR 2023. ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747))
- **Latent Flow Matching:** Q. Dao, H. Phung, B. Nguyen, and A. Tran, *Flow Matching in Latent Space*, 2023. ([arXiv:2307.08698](https://arxiv.org/abs/2307.08698))
- **U-Net Architecture (ADM):** P. Dhariwal and A. Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021. ([Paper](https://proceedings.nips.cc/paper/2021/hash/49ad23d1ec9fa4bd8d77d02681df5cfa-Abstract.html))
- **Latent Diffusion & VAE Framework:** R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022. ([Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html))

**Datasets and Pretrained Components**
- **AFHQ / AFHQv2:** Y. Choi, Y. Uh, J. Yoo, and J.-W. Ha, *StarGAN v2: Diverse Image Synthesis for Multiple Domains*, CVPR 2020 ([clovaai/stargan-v2](https://github.com/clovaai/stargan-v2)), with Lanczos-resampled AFHQv2 updates in collaboration with T. Karras et al., *Alias-Free Generative Adversarial Networks*, NeurIPS 2021 ([arXiv:2106.12423](https://arxiv.org/abs/2106.12423)).
- **FFHQ:** T. Karras, S. Laine, and T. Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks*, CVPR 2019. ([NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset))
- **Pretrained VAE:** Stability AI, [`stabilityai/sd-vae-ft-ema`](https://huggingface.co/stabilityai/sd-vae-ft-ema) (loaded via Hugging Face `diffusers`).

**Evaluation Metrics**
- **FID:** M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*, NeurIPS 2017. ([arXiv:1706.08500](https://arxiv.org/abs/1706.08500))
- **KID:** M. Bińkowski, D. J. Sutherland, M. Arbel, and A. Gretton, *Demystifying MMD GANs*, ICLR 2018. ([arXiv:1801.01401](https://arxiv.org/abs/1801.01401))
- **Precision & Recall:** T. Kynkäänniemi, T. Karras, S. Laine, J. Lehtinen, and T. Aila, *Improved Precision and Recall Metric for Assessing Generative Models*, NeurIPS 2019. ([arXiv:1904.06991](https://arxiv.org/abs/1904.06991))
- **Clean-FID:** G. Parmar, R. Zhang, and J.-Y. Zhu, *On Aliased Resizing and Surprising Subtleties in GAN Evaluation*, CVPR 2022. ([GaParmar/clean-fid](https://github.com/GaParmar/clean-fid))

### Licensing and Attribution

This project is an independent implementation of established generative modeling methods. Original source code, pretrained components, and datasets are governed separately:

- **Repository Code:** The Python implementation, tests, and documentation in this repository are original work released under the [MIT License](LICENSE).
- **Pretrained VAE (`stabilityai/sd-vae-ft-ema`):** Released by Stability AI under the **MIT License**; weights are downloaded directly from Hugging Face and are not redistributed in this repository.
- **Datasets:** **AFHQv2** is distributed by NAVER Corp. under **CC BY-NC 4.0** (non-commercial use with attribution), and **FFHQ** is distributed by NVIDIA under **CC BY-NC-SA 4.0** (non-commercial, share-alike; individual source photos retain their original Flickr licenses). Neither dataset is included in this repository.
- **Trained Checkpoints and Visual Assets:** Model weights and generated samples trained on AFHQv2 and FFHQ are intended for **non-commercial research use only** and remain subject to the upstream license terms of their respective datasets (including share-alike terms for FFHQ derivatives).
- **Third-Party Libraries:** Evaluation and runtime dependencies (including PyTorch, `diffusers`, and `clean-fid`, MIT License) remain subject to their respective licenses.
