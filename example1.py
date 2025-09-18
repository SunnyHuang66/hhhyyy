from __future__ import annotations
import random
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils


# -------------------------
# Utils
# -------------------------

def set_seed(seed: int = 1337):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dirs(out_dir: str):
    samples_dir = Path(out_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    project_root = samples_dir.parent  # sibling level for ckpt
    (project_root / "ckpt").mkdir(parents=True, exist_ok=True)


def ensure_unique_subdir(parent: Path, name: str) -> Path:
    base = parent / name
    if not base.exists():
        base.mkdir(parents=True, exist_ok=False)
        return base
    i = 1
    while True:
        cand = parent / f"{name}_{i}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        i += 1


# -------------------------
# Models
# -------------------------

class Generator(nn.Module):
    def __init__(self, nz: int = 100, img_dim: int = 28 * 28, hidden: int = 256):
        super().__init__()
        self.nz = nz
        self.net = nn.Sequential(
            nn.Linear(nz, hidden * 4),
            nn.BatchNorm1d(hidden * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden * 4, hidden * 2),
            nn.BatchNorm1d(hidden * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden * 2, hidden),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden, img_dim),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.net(z)
        return x


class Discriminator(nn.Module):
    def __init__(self, img_dim: int = 28 * 28, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden // 2, 1),  # logit
        )

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        return self.net(x_flat).squeeze(1)  # [B]


# -------------------------
# Data
# -------------------------

def get_loader(dataset: str = "mnist", batch_size: int = 128, num_workers: int = 2):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # -> [-1, 1]
    ])

    if dataset.lower() == "mnist":
        ds = datasets.MNIST(root="./data", train=True, download=True, transform= tfm)
    elif dataset.lower() == "fashion":
        ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=tfm)
    else:
        raise ValueError("dataset must be 'mnist' or 'fashion'")

    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)


# -------------------------
# Training
# -------------------------

def train(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    set_seed(args.seed)

    make_dirs(args.out_dir)
    loader = get_loader(args.dataset, args.batch_size, args.num_workers)

    img_dim = 28 * 28
    G = Generator(nz=args.nz, img_dim=img_dim, hidden=args.g_hidden).to(device)
    D = Discriminator(img_dim=img_dim, hidden=args.d_hidden, dropout=args.d_dropout).to(device)

    # Heuristic from DCGAN paper
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    criterion = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(64, args.nz, device=device)

    # Create a unique subfolder under samples (out_dir) to avoid overwriting
    run_tag = args.run_tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    samples_root = Path(args.out_dir)
    sample_dir = ensure_unique_subdir(samples_root, run_tag)  # e.g., samples/20250913-101530

    # Prepare ckpt path at the SAME LEVEL as samples
    ckpt_dir = samples_root.parent / "ckpt"

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        for i, (real, _) in enumerate(loader):
            B = real.size(0)
            real = real.to(device)
            real_flat = real.view(B, -1)

            # Labels with a bit of smoothing for real
            y_real = torch.full((B,), 0.9, device=device)
            y_fake = torch.zeros(B, device=device)

            # -----------------
            # Train D: maximize log(D(x)) + log(1 - D(G(z)))
            # -----------------
            z = torch.randn(B, args.nz, device=device)
            with torch.no_grad():
                fake_flat = G(z)

            D_real_logit = D(real_flat)
            D_fake_logit = D(fake_flat)
            lossD_real = criterion(D_real_logit, y_real)
            lossD_fake = criterion(D_fake_logit, y_fake)
            lossD = lossD_real + lossD_fake

            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()

            # -----------------
            # Train G: maximize log(D(G(z)))  <=> minimize BCE(D(G(z)), 1)
            # -----------------
            z = torch.randn(B, args.nz, device=device)
            fake_flat = G(z)
            D_fake_for_G = D(fake_flat)
            y_gen = torch.ones(B, device=device)
            lossG = criterion(D_fake_for_G, y_gen)

            optG.zero_grad(set_to_none=True)
            lossG.backward()
            optG.step()

            if global_step % args.log_every == 0:
                print(f"[Epoch {epoch:02d}/{args.epochs}] step {i:03d} | "
                      f"lossD={lossD.item():.4f} (real={lossD_real.item():.4f}, fake={lossD_fake.item():.4f}) | "
                      f"lossG={lossG.item():.4f}")
            global_step += 1

        # Save samples each epoch
        G.eval()
        with torch.no_grad():
            samples = G(fixed_z).view(-1, 1, 28, 28)
            samples = (samples + 1) / 2  # back to [0,1]
            utils.save_image(samples, fp=sample_dir / f"epoch_{epoch:02d}.png", nrow=8)

        # Optionally save checkpoints (to sibling ckpt/)
        if args.save_ckpt:
            torch.save({
                "G": G.state_dict(),
                "D": D.state_dict(),
                "optG": optG.state_dict(),
                "optD": optD.state_dict(),
                "epoch": epoch,
                "args": vars(args),
            }, ckpt_dir / f"gan_epoch_{epoch:02d}.pt")

    print("Training done.\n  Samples:", sample_dir.as_posix(), "\n  Ckpts: ", ckpt_dir.as_posix())


# -------------------------
# CLI
# -------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Vanilla GAN on MNIST (PyTorch)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--nz", type=int, default=100, help="latent vector size")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion"])
    p.add_argument("--g_hidden", type=int, default=256)
    p.add_argument("--d_hidden", type=int, default=256)
    p.add_argument("--d_dropout", type=float, default=0.3)
    p.add_argument("--out_dir", type=str, default="samples")  # samples 目录
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--run_tag", type=str, default=None, help="subfolder name under samples; default to timestamp")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
