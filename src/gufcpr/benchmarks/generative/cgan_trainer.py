from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 400
    batch_size: int = 32
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    lambda_l1: float = 100.0
    lambda_deriv: float = 0.0
    beta1: float = 0.5
    beta2: float = 0.999
    grad_clip_g: float = 1.0
    grad_clip_d: float = 1.0
    print_every: int = 20


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derivative_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
    dy_true = y_true[:, 1:] - y_true[:, :-1]
    return F.l1_loss(dy_pred, dy_true)


def model_trainer(config, dataloader, generator, discriminator, device):
    set_seed(config.seed)
    g_losses = []
    d_losses = []

    optimizer_g = optim.Adam(generator.parameters(), lr=config.lr_g, betas=(config.beta1, config.beta2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=config.lr_d, betas=(config.beta1, config.beta2))
    scheduler_g = lr_scheduler.CosineAnnealingLR(optimizer_g, T_max=config.epochs)
    scheduler_d = lr_scheduler.CosineAnnealingLR(optimizer_d, T_max=config.epochs)

    adv_criterion = nn.BCEWithLogitsLoss()
    recon_criterion = nn.L1Loss()

    for epoch in range(1, config.epochs + 1):
        g_epoch = 0.0
        d_epoch = 0.0

        for atp_spectrum, bruker_spectrum in dataloader:
            atp_spectrum = atp_spectrum.to(device)
            bruker_spectrum = bruker_spectrum.to(device)

            real_label = torch.ones_like(discriminator(atp_spectrum, bruker_spectrum))
            fake_label = torch.zeros_like(real_label)

            optimizer_d.zero_grad()
            with torch.no_grad():
                fake_bruker = generator(atp_spectrum)

            pred_real = discriminator(atp_spectrum, bruker_spectrum)
            pred_fake = discriminator(atp_spectrum, fake_bruker.detach())
            d_real_loss = adv_criterion(pred_real, real_label)
            d_fake_loss = adv_criterion(pred_fake, fake_label)
            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            if config.grad_clip_d and config.grad_clip_d > 0:
                nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=config.grad_clip_d)
            optimizer_d.step()

            optimizer_g.zero_grad()
            fake_bruker = generator(atp_spectrum)
            pred_fake = discriminator(atp_spectrum, fake_bruker)
            g_adv = adv_criterion(pred_fake, real_label)
            g_l1 = recon_criterion(fake_bruker, bruker_spectrum) * config.lambda_l1
            g_deriv = derivative_loss(fake_bruker, bruker_spectrum) * config.lambda_deriv
            g_loss = g_adv + g_l1 + g_deriv
            g_loss.backward()
            if config.grad_clip_g and config.grad_clip_g > 0:
                nn.utils.clip_grad_norm_(generator.parameters(), max_norm=config.grad_clip_g)
            optimizer_g.step()

            g_epoch += g_loss.item()
            d_epoch += d_loss.item()

        g_epoch /= len(dataloader)
        d_epoch /= len(dataloader)
        g_losses.append(g_epoch)
        d_losses.append(d_epoch)
        scheduler_g.step()
        scheduler_d.step()

        if epoch == 1 or epoch == config.epochs or epoch % config.print_every == 0:
            print(f"Process:{epoch}/{config.epochs} | D Loss={d_epoch:.4f}, G Loss={g_epoch:.4f}")

    return generator, {"g_losses": g_losses, "d_losses": d_losses}
