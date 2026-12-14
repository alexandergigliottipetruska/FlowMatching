 # 1. Overview
This repository is an independent PyTorch implementation of unconditional latent-space Flow Matching for 256×256 image generation on AFHQv2 and FFHQ. It trains a 347.8M-parameter U-Net in the latent space of a frozen Stable Diffusion VAE and supports Euler, Heun, and RK4 sampling at inference. With 100-step Euler sampling, the models reach an FID-50k of 4.88 on AFHQv2 and 5.52 on FFHQ; in solver ablations, RK4 gets close to the same quality in just 5 steps (20 forward passes).
An earlier CIFAR-10 pixel-space implementation (models/pixel_unet.py) is also kept in the repo, though this README focuses on the latent models.


| AFHQv2 (100k checkpoint) | FFHQ (300k checkpoint) |
| :---: | :---: |
| ![AFHQv2 generation](assets/afhqv2_generation.gif) | ![FFHQ generation](assets/ffhq_generation.gif) |

*100-step generation from Gaussian noise to 256×256 images.*



# 2. Experimental Results
## 2.1 Quantitative Results
## 2.2 Qualitative Samples
## 2.3 Checkpoint Convergence and Matched-NFE Solver ablation
## 2.4 Supplementary Diagnostics (collapsible)

# 3. Architecture and Formulation
## 3.1 Flow Matching Objective and Latent Representation
## 3.2 Latent U-Net Velocity Network
## 3.3 Numerical ODE Solvers

# 4. Training and Evaluation Methodology
## 4.1 Datasets and Stochastic Posterior Caching
## 4.2 Optimization, Adaptive EMA, and Compute
## 4.3 Evaluation Protocol and Methodological Notes

# 5. Installation, Repository Structure, and Usage
## 5.1 Repository Structure
## 5.2 Installation and Release Checkpoints
## 5.3 Inference and Training Usage

# 6. Testing and Verification

- Published test suite and additional implementation validation.

# 7. Scope and Limitations

- Concise scientific and implementation limitations.

# 8. References and Licensing

- Research references, dataset attribution, pretrained components and licensing.
