import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from dataclasses import dataclass


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 500
    batch_size: int = 32
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    lambda_l1: float = 100.0
    lambda_gp: float = 10.0
    lambda_deriv: float = 20.0
    d_steps: int = 1
    g_steps: int = 1
    val_ratio: float = 0.15
    grad_clip_g: float = 1.0
    grad_clip_d: float = 1.0
    ema_decay: float = 0.999
    print_every: int = 20
    use_derivative_loss: bool = True
    use_patchgan: bool = True


def derivative_loss(y_pred, y_true):
    """计算导数损失"""
    dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
    dy_true = y_true[:, 1:] - y_true[:, :-1]
    return F.l1_loss(dy_pred, dy_true)


def compute_gradient_penalty(D, real_samples, fake_samples):
    """计算梯度惩罚项"""
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)

    d_interpolates = D(interpolates)

    fake = torch.ones_like(d_interpolates, device=real_samples.device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_norm = gradients.norm(2, dim=1)
    gradient_penalty = ((gradient_norm - 1) ** 2).mean()
    return gradient_penalty


def model_trainer(config, dataloader, generator, discriminator, device):
    # 用于存储损失的列表
    g_losses = []
    d_losses = []

    epochs = config.epochs
    lr_g = config.lr_g
    lr_d = config.lr_d
    lambda_l1 = config.lambda_l1  # 初始L1权重
    lambda_gp = config.lambda_gp   # 梯度惩罚系数
    lambda_deriv = config.lambda_deriv  # 导数损失系数
    g_steps = config.g_steps  # 调整训练步数
    d_steps = config.d_steps  # 调整训练步数
    grad_clip_d = config.grad_clip_d
    grad_clip_g = config.grad_clip_g
    use_derivative_loss = getattr(config, "use_derivative_loss", True)
    use_patchgan = getattr(config, "use_patchgan", True)
    optimizer_G = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999)) if use_patchgan else None
    scheduler_g = lr_scheduler.CosineAnnealingLR(optimizer_G, T_max=epochs)
    scheduler_d = lr_scheduler.CosineAnnealingLR(optimizer_D, T_max=epochs) if use_patchgan else None

    criterion_L1 = nn.L1Loss()

    for epoch in range(1, epochs+1):
        g_loss_total = 0.0
        d_loss_total = 0.0

        for batch_idx, (atp_spectrum, bruker_spectrum) in enumerate(dataloader):
            atp_spectrum = atp_spectrum.to(device)
            bruker_spectrum = bruker_spectrum.to(device)

            # 先生成一次 fake，供 D 更新使用
            gen_bruker = generator(atp_spectrum)

            # ======== 更新判别器 D（WGAN-GP） ========
            d_loss = torch.tensor(0.0, device=device)
            if use_patchgan:
                for _ in range(d_steps):  # d_steps用来调整训练步数
                    optimizer_D.zero_grad()
                    # 计算判别器损失
                    real_pred = discriminator(bruker_spectrum)
                    fake_pred = discriminator(gen_bruker.detach())
                    gp_loss = compute_gradient_penalty(discriminator, bruker_spectrum.detach(), gen_bruker.detach())
                    # WGAN + GP: 目标是最大化 E[D(real)] - E[D(fake)]，优化器最小化其负值
                    d_loss = -(torch.mean(real_pred) - torch.mean(fake_pred)) + lambda_gp * gp_loss

                    d_loss.backward()
                    if grad_clip_d and grad_clip_d > 0:
                        nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=grad_clip_d)
                    optimizer_D.step()

                # # 重要！加参数clip
                # for p in discriminator.parameters():
                #     p.data.clamp_(-0.01, 0.01)

            # ======== 训练生成器 G ========
            for _ in range(g_steps):  # d_steps用来调整训练步数
                gen_bruker = generator(atp_spectrum)
                optimizer_G.zero_grad()
                if use_patchgan:
                    fake_pred = discriminator(gen_bruker)
                    g_gan_loss = -torch.mean(fake_pred)
                else:
                    g_gan_loss = torch.tensor(0.0, device=device)
                g_l1_loss = criterion_L1(gen_bruker, bruker_spectrum) * lambda_l1
                if use_derivative_loss and lambda_deriv > 0:
                    g_deriv_loss = derivative_loss(gen_bruker, bruker_spectrum) * lambda_deriv
                else:
                    g_deriv_loss = torch.tensor(0.0, device=device)
                g_loss = g_gan_loss + g_l1_loss + g_deriv_loss
                g_loss.backward()
                if grad_clip_g and grad_clip_g > 0:
                    nn.utils.clip_grad_norm_(generator.parameters(), max_norm=grad_clip_g)

                optimizer_G.step()

            d_loss_total += d_loss.item()
            g_loss_total += g_loss.item()

        g_loss_avg = g_loss_total / len(dataloader)
        d_loss_avg = d_loss_total / len(dataloader)
        g_losses.append(g_loss_avg)
        d_losses.append(d_loss_avg)

        scheduler_g.step()
        if scheduler_d is not None:
            scheduler_d.step()
        if epoch == 1 or epoch == epochs or epoch % config.print_every == 0:
            print(f"Process:{epoch}/{epochs} | D Loss={d_loss_avg:.4f}, G Loss={g_loss_avg:.4f}")
    return generator, {'g_losses': g_losses, 'd_losses': d_losses}
