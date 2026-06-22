# config.py

from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

@dataclass
class Config:
    # Paths
    data_dir: str = os.getenv("DATA_DIR", "./data")
    checkpoint_dir: str = os.getenv("CHECKPOINT_DIR", "./checkpoints")

    # Dataset
    image_size: int = 64

    # VAE
    latent_dim: int = 128

    # Training
    batch_size: int = 128
    epochs: int = 80
    lr: float = 1e-3

    # Beta VAE
    beta: float = 1.0
    kl_warmup_epochs: int = 30

    checkpoint_every: int = 5

    num_workers: int = 4
    grid_size: int = 5
    grid_range: float = 3.0

    plot_path:str = os.getenv("PLOT_PATH","./results/")

cfg = Config()

Path(cfg.checkpoint_dir).mkdir(exist_ok=True)