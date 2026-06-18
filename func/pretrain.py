import torch
from torch.utils.data import DataLoader, random_split

from func.checkpoint import save_checkpoint
from func.utils import ensure_dir


def train_pretrain(model: torch.nn.Module, train_dataset, save_dir: str, epochs: int = 30, batch_size: int = 32, lr: float = 0.001, device: torch.device = torch.device("cuda"), val_split: float = 0.1, use_amp: bool = True):
    model = model.to(device)
    ensure_dir(save_dir)

    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size
    train_set, val_set = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for seismic, vmodel in train_loader:
            seismic, vmodel = seismic.to(device), vmodel.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(seismic)
                loss = criterion(pred, vmodel)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * seismic.size(0)
        train_loss /= len(train_set)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seismic, vmodel in val_loader:
                seismic, vmodel = seismic.to(device), vmodel.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred = model(seismic)
                    loss = criterion(pred, vmodel)
                val_loss += loss.item() * seismic.size(0)
        val_loss /= len(val_set)

        print(f"[Pretrain] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        save_checkpoint(model, optimizer, epoch, f"{save_dir}/last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, f"{save_dir}/best.pt")
            print(f"  -> best model saved (val_loss={val_loss:.4f})")

    return model
