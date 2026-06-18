import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from func.checkpoint import save_checkpoint
from func.utils import ensure_dir
from net.losses import SeismicBlockLoss


def _add_noise(seismic: torch.Tensor, noise_min: float, noise_max: float) -> torch.Tensor:
    noise_std = torch.empty(seismic.size(0), 1, 1, 1, device=seismic.device).uniform_(noise_min, noise_max)
    return seismic + noise_std * torch.randn_like(seismic)


def generate_enhance_pairs(model: torch.nn.Module, seismic: torch.Tensor, noise_min: float = 0.01, noise_max: float = 0.5, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    model.eval()
    noisy_seismic = _add_noise(seismic.to(device), noise_min, noise_max)
    with torch.no_grad():
        return model(noisy_seismic).cpu()


def train_enhance(enhancenet: nn.Module, pretrained_model: nn.Module, seismic: torch.Tensor, vmodel: torch.Tensor, save_dir: str, epochs: int = 25, batch_size: int = 128, lr: float = 0.001, noise_min: float = 0.01, noise_max: float = 0.5, device: torch.device = torch.device("cuda"), loss_fn: nn.Module = None, use_amp: bool = True, val_split: float = 0.2):
    enhancenet = enhancenet.to(device)
    pretrained_model = pretrained_model.to(device)
    ensure_dir(save_dir)

    if loss_fn is None:
        loss_fn = SeismicBlockLoss()

    coarse_vmodels = generate_enhance_pairs(pretrained_model, seismic, noise_min, noise_max, device)

    full_dataset = TensorDataset(coarse_vmodels, vmodel)
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    optimizer = torch.optim.Adam(enhancenet.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_val_loss = float("inf")
    no_improve_count = 0

    for epoch in range(1, epochs + 1):
        enhancenet.train()
        train_loss = 0.0
        for coarse, gt in train_loader:
            coarse, gt = coarse.to(device), gt.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = enhancenet(coarse)
                loss = loss_fn(pred, gt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * coarse.size(0)
        train_loss /= len(train_set)

        enhancenet.eval()
        val_loss = 0.0
        with torch.no_grad():
            for coarse, gt in val_loader:
                coarse, gt = coarse.to(device), gt.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred = enhancenet(coarse)
                    loss = loss_fn(pred, gt)
                val_loss += loss.item() * coarse.size(0)
        val_loss /= len(val_set)

        print(f"[EnhanceNet] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        save_checkpoint(enhancenet, optimizer, epoch, f"{save_dir}/last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_count = 0
            save_checkpoint(enhancenet, optimizer, epoch, f"{save_dir}/best.pt")
            print(f"  -> best model saved (val_loss={val_loss:.4f})")
        else:
            no_improve_count += 1
            if no_improve_count >= 5:
                print("  -> early stopping (no improvement for 5 epochs)")
                break

    return enhancenet
