"""Configuration dataclasses for latent and legacy pixel-space training and inference."""
from dataclasses import dataclass

# Create dataclass for configuration object
@dataclass
class TrainingConfig:
    batch_size: int
    learning_rate: float
    epochs: int
    seed: int
    device: str
    data_dir: str
    output_dir: str

@dataclass
class InferenceConfig:
    batch_size: int
    num_steps: int
    device: str
    data_dir: str
    checkpoint_dir: str

@dataclass
class LatentTrainingConfig:
    max_steps: int
    device: str
    output_dir: str
    cache_path: str
    batch_size: int = 64
    learning_rate: float = 5e-5
    seed: int = 1
    warmup_steps: int = 5000
    ema_decay: float = 0.9999
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    checkpoint_interval: int = 25000
    resume_from: str | None = None


@dataclass
class LatentInferenceConfig:
    checkpoint_path: str
    device: str
    solver: str = "euler"
    output_dir: str = "outputs/latent_samples"
    batch_size: int = 8
    num_steps: int = 100
    seed: int = 1