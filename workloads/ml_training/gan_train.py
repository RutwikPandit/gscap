"""
E8: GAN Training (WGAN-GP) on CIFAR-10
======================================
Architecture: DCGAN-style Generator + Discriminator (Critic)
Loss:         Wasserstein GAN with Gradient Penalty (WGAN-GP)
Dataset:      CIFAR-10 (32x32 RGB)
n_critic:     5  -- 5 discriminator updates per generator update

The 5:1 discriminator-to-generator ratio creates a REPEATING ASYMMETRIC
idle pattern: 5 short idles (discriminator forward+backward, ~fast) followed
by 1 longer idle (generator forward+backward through the full pipeline).
The menu governor's EWMA converges to a value between the two idle lengths,
making wrong C-state decisions for both the short and long phases.

Profiling target: 1000 generator iterations (~6000 total discriminator
iterations). Run with the standard 18742_Profiler suite.

Usage:
    source gan_venv/bin/activate
    python gan_train.py [--n_iter 1000] [--batch_size 64] [--n_critic 5]
                        [--latent_dim 128] [--lambda_gp 10] [--lr 1e-4]
                        [--out_dir gan_output] [--save_images]
"""

import argparse
import os
import time
import json
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Model Definitions (DCGAN-style)
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """Maps latent vector z -> 32x32 RGB image."""
    def __init__(self, latent_dim: int = 128, ngf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # z -> 4x4 feature map
            nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # 4x4 -> 8x8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(ngf * 2, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.net(z)


class Critic(nn.Module):
    """Maps 32x32 RGB image -> scalar critic score (no sigmoid for WGAN)."""
    def __init__(self, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # 32x32 -> 16x16
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 8x8
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(ndf * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 8x8 -> 4x4
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(ndf * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 4x4 -> 1x1
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x):
        return self.net(x).view(-1)


# ---------------------------------------------------------------------------
# Gradient Penalty
# ---------------------------------------------------------------------------

def gradient_penalty(critic: Critic, real: torch.Tensor,
                     fake: torch.Tensor, device: torch.device,
                     lambda_gp: float = 10.0) -> torch.Tensor:
    """WGAN-GP gradient penalty on interpolated samples."""
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    score = critic(interpolated)
    grad = torch.autograd.grad(
        outputs=score,
        inputs=interpolated,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    # grad shape: (B, C, H, W)
    grad_norm = grad.view(B, -1).norm(2, dim=1)
    return lambda_gp * ((grad_norm - 1) ** 2).mean()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_cifar10_loader(batch_size: int, num_workers: int = 4,
                       data_root: str = "./data") -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=transform
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA: {torch.version.cuda}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Data
    loader = get_cifar10_loader(args.batch_size, num_workers=4,
                                data_root=os.path.join(args.out_dir, "data"))
    data_iter = iter(loader)

    # Models
    G = Generator(latent_dim=args.latent_dim).to(device)
    C = Critic().to(device)

    param_count_G = sum(p.numel() for p in G.parameters())
    param_count_C = sum(p.numel() for p in C.parameters())
    print(f"Generator params:  {param_count_G:,}")
    print(f"Critic params:     {param_count_C:,}")

    # Optimizers (Adam with WGAN-GP recommended betas)
    opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.9))
    opt_C = optim.Adam(C.parameters(), lr=args.lr, betas=(0.0, 0.9))

    # Timing log (CSV) -- captures per-phase wall-clock times
    timing_log_path = os.path.join(args.out_dir, "timing_log.csv")
    timing_file = open(timing_log_path, "w", newline="")
    timing_writer = csv.writer(timing_file)
    timing_writer.writerow([
        "gen_iter", "phase", "critic_step",
        "wall_start", "wall_end", "duration_s",
        "loss_C", "loss_G", "gp",
    ])

    # Step timestamps for profiler correlation
    step_ts_path = os.path.join(args.out_dir, "step_timestamps.csv")
    step_ts_file = open(step_ts_path, "w", newline="")
    step_ts_writer = csv.writer(step_ts_file)
    step_ts_writer.writerow(["gen_iter", "phase", "t_start", "t_end"])

    metrics = {
        "gen_iters": [],
        "loss_C": [],
        "loss_G": [],
        "gp": [],
        "time_critic_s": [],
        "time_gen_s": [],
    }

    print(f"\nStarting WGAN-GP training: {args.n_iter} generator iterations, "
          f"n_critic={args.n_critic}, batch={args.batch_size}")
    print(f"Output: {args.out_dir}\n")

    total_start = time.time()

    for gen_iter in tqdm(range(1, args.n_iter + 1), desc="Gen iter"):

        # ------------------------------------------------------------------
        # Discriminator (Critic) phase: n_critic steps
        # The key asymmetry: this runs n_critic=5 times before one generator
        # step. Each critic step is faster (no image generation pipeline).
        # ------------------------------------------------------------------
        t_critic_start = time.perf_counter()

        loss_C_accum = 0.0
        gp_accum = 0.0

        for cstep in range(1, args.n_critic + 1):
            # Fetch real batch (cycle through loader)
            try:
                real_imgs, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real_imgs, _ = next(data_iter)

            real_imgs = real_imgs.to(device, non_blocking=True)
            B = real_imgs.size(0)

            # Sample noise
            z = torch.randn(B, args.latent_dim, 1, 1, device=device)

            t0 = time.perf_counter()
            with torch.no_grad():
                fake_imgs = G(z)

            # Critic scores
            score_real = C(real_imgs)
            score_fake = C(fake_imgs.detach())

            # Gradient penalty (requires grad through critic + interpolation)
            gp = gradient_penalty(C, real_imgs, fake_imgs, device, args.lambda_gp)

            # Wasserstein loss: maximize E[real] - E[fake]  ->  minimize negative
            loss_C = score_fake.mean() - score_real.mean() + gp

            opt_C.zero_grad()
            loss_C.backward()
            opt_C.step()

            t1 = time.perf_counter()
            timing_writer.writerow([
                gen_iter, "critic", cstep,
                t0, t1, t1 - t0,
                loss_C.item(), "", gp.item(),
            ])
            step_ts_writer.writerow([gen_iter, f"critic_{cstep}", t0, t1])

            loss_C_accum += loss_C.item()
            gp_accum += gp.item()

        t_critic_end = time.perf_counter()

        # ------------------------------------------------------------------
        # Generator phase: 1 step
        # Slower because we generate images AND run them through the critic.
        # ------------------------------------------------------------------
        t0 = time.perf_counter()

        z = torch.randn(args.batch_size, args.latent_dim, 1, 1, device=device)
        fake_imgs = G(z)
        score_fake = C(fake_imgs)
        loss_G = -score_fake.mean()  # maximize critic score for fakes

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        t1 = time.perf_counter()
        timing_writer.writerow([
            gen_iter, "generator", 0,
            t0, t1, t1 - t0,
            "", loss_G.item(), "",
        ])
        step_ts_writer.writerow([gen_iter, "generator", t0, t1])

        # ------------------------------------------------------------------
        # Bookkeeping
        # ------------------------------------------------------------------
        avg_loss_C = loss_C_accum / args.n_critic
        avg_gp = gp_accum / args.n_critic

        metrics["gen_iters"].append(gen_iter)
        metrics["loss_C"].append(avg_loss_C)
        metrics["loss_G"].append(loss_G.item())
        metrics["gp"].append(avg_gp)
        metrics["time_critic_s"].append(t_critic_end - t_critic_start)
        metrics["time_gen_s"].append(t1 - t0)

        if gen_iter % 100 == 0:
            tqdm.write(
                f"[{gen_iter:5d}/{args.n_iter}] "
                f"loss_C={avg_loss_C:+.4f}  loss_G={loss_G.item():+.4f}  "
                f"GP={avg_gp:.4f}  "
                f"t_critic={t_critic_end - t_critic_start:.3f}s  "
                f"t_gen={t1 - t0:.3f}s"
            )

        if args.save_images and gen_iter % 200 == 0:
            with torch.no_grad():
                fixed_z = torch.randn(64, args.latent_dim, 1, 1, device=device)
                samples = G(fixed_z).cpu() * 0.5 + 0.5
            img_path = os.path.join(args.out_dir, f"samples_iter{gen_iter:05d}.png")
            torchvision.utils.save_image(samples, img_path, nrow=8)

    total_elapsed = time.time() - total_start
    timing_file.close()
    step_ts_file.close()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = {
        "n_iter": args.n_iter,
        "n_critic": args.n_critic,
        "batch_size": args.batch_size,
        "latent_dim": args.latent_dim,
        "lambda_gp": args.lambda_gp,
        "lr": args.lr,
        "total_elapsed_s": total_elapsed,
        "final_loss_C": metrics["loss_C"][-1] if metrics["loss_C"] else None,
        "final_loss_G": metrics["loss_G"][-1] if metrics["loss_G"] else None,
        "avg_time_critic_s": (sum(metrics["time_critic_s"]) / len(metrics["time_critic_s"])
                               if metrics["time_critic_s"] else None),
        "avg_time_gen_s": (sum(metrics["time_gen_s"]) / len(metrics["time_gen_s"])
                           if metrics["time_gen_s"] else None),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Training complete in {total_elapsed:.1f}s")
    print(f"  Avg critic phase: {summary['avg_time_critic_s']:.3f}s  "
          f"(n_critic={args.n_critic} steps)")
    print(f"  Avg gen phase:    {summary['avg_time_gen_s']:.3f}s  (1 step)")
    print(f"  Ratio (critic/gen per step): "
          f"{summary['avg_time_critic_s']/args.n_critic:.3f}s vs "
          f"{summary['avg_time_gen_s']:.3f}s")
    print(f"Summary: {summary_path}")
    print(f"Timing log: {timing_log_path}")
    print(f"Step timestamps: {step_ts_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="WGAN-GP GAN training on CIFAR-10 (E8 irregular workload)"
    )
    parser.add_argument("--n_iter", type=int, default=1000,
                        help="Number of generator iterations (default: 1000)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size (default: 64)")
    parser.add_argument("--n_critic", type=int, default=5,
                        help="Critic updates per generator update (default: 5)")
    parser.add_argument("--latent_dim", type=int, default=128,
                        help="Latent vector dimension (default: 128)")
    parser.add_argument("--lambda_gp", type=float, default=10.0,
                        help="Gradient penalty coefficient (default: 10.0)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate for both G and C (default: 1e-4)")
    parser.add_argument("--out_dir", type=str, default="gan_output",
                        help="Output directory (default: gan_output)")
    parser.add_argument("--save_images", action="store_true",
                        help="Save generated image grids every 200 iters")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
