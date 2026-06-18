import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from func.checkpoint import save_checkpoint
from func.datasets_reader import CacheBatchDataset, SeismicOnlyDataset
from func.utils import ensure_dir, save_json


def _save_cache_batch(seismic_np: np.ndarray, vmodel_np: np.ndarray, cache_dir: str, batch_idx: int):
    seismic_dir = os.path.join(cache_dir, "seismic")
    vmodel_dir = os.path.join(cache_dir, "vmodel")
    ensure_dir(seismic_dir)
    ensure_dir(vmodel_dir)
    np.save(os.path.join(seismic_dir, f"seismic_batch_{batch_idx}.npy"), seismic_np, allow_pickle=False)
    np.save(os.path.join(vmodel_dir, f"vmodel_batch_{batch_idx}.npy"), vmodel_np, allow_pickle=False)


def generate_intermediate_domain_cache(iteration: int, inversion_model: nn.Module, enhancenet: nn.Module, forward_simulator, target_seismic_loader: DataLoader, cache_root: str, device: torch.device, reuse_cache: bool = False, cleanup_cache: bool = False, cache_batch_size: int = 500):
    iter_cache_dir = os.path.join(cache_root, f"iter_{iteration:02d}")
    seismic_dir = os.path.join(iter_cache_dir, "seismic")

    if reuse_cache and os.path.exists(seismic_dir) and os.listdir(seismic_dir):
        print(f"[PDA iter {iteration}] Reusing existing cache at {iter_cache_dir}")
        return iter_cache_dir

    if cleanup_cache and os.path.exists(iter_cache_dir):
        import shutil

        shutil.rmtree(iter_cache_dir)

    ensure_dir(iter_cache_dir)
    inversion_model.eval()
    enhancenet.eval()

    all_seismic = []
    all_vmodel = []
    batch_count = 0
    total_samples = 0

    print(f"[PDA iter {iteration}] Generating intermediate-domain data...")
    with torch.no_grad():
        for seismic_batch in target_seismic_loader:
            if isinstance(seismic_batch, (list, tuple)):
                seismic_batch = seismic_batch[0]
            seismic_batch = seismic_batch.to(device)

            coarse_vmodel = inversion_model(seismic_batch)
            enhanced_vmodel = enhancenet(coarse_vmodel)

            for sample_idx in range(enhanced_vmodel.size(0)):
                enhanced_sample = enhanced_vmodel[sample_idx, 0].cpu()
                synthetic_seismic = forward_simulator.forward(enhanced_sample).numpy()
                all_seismic.append(synthetic_seismic)
                all_vmodel.append(enhanced_sample.numpy())
                total_samples += 1

                if len(all_seismic) >= cache_batch_size:
                    batch_count += 1
                    _save_cache_batch(
                        np.stack(all_seismic),
                        np.stack(all_vmodel).reshape(-1, 1, 70, 70),
                        iter_cache_dir,
                        batch_count,
                    )
                    all_seismic = []
                    all_vmodel = []

        if all_seismic:
            batch_count += 1
            _save_cache_batch(
                np.stack(all_seismic),
                np.stack(all_vmodel).reshape(-1, 1, 70, 70),
                iter_cache_dir,
                batch_count,
            )

    save_json({"batches": batch_count, "samples": total_samples}, os.path.join(iter_cache_dir, "meta.json"))
    print(f"[PDA iter {iteration}] Saved {batch_count} cache batches")
    return iter_cache_dir


def fine_tune_on_intermediate_domain(iteration: int, inversion_model: nn.Module, cache_dir: str, save_dir: str, epochs_per_iter: int = 5, batch_size: int = 32, lr: float = 0.001, device: torch.device = torch.device("cuda"), use_amp: bool = True, early_stop_patience: int = 5):
    iter_save_dir = os.path.join(save_dir, f"iter_{iteration:02d}")
    ensure_dir(iter_save_dir)

    cache_dataset = CacheBatchDataset(cache_dir)
    cache_loader = DataLoader(cache_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    optimizer = torch.optim.Adam(inversion_model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_loss = float("inf")
    no_improve_count = 0

    inversion_model.train()
    print(f"[PDA iter {iteration}] Fine-tuning inversion model...")
    for epoch in range(1, epochs_per_iter + 1):
        running_loss = 0.0
        for seismic, vmodel in cache_loader:
            seismic, vmodel = seismic.to(device), vmodel.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = inversion_model(seismic)
                loss = criterion(pred, vmodel)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * seismic.size(0)
        running_loss /= len(cache_dataset)
        print(f"[PDA iter {iteration}] Epoch {epoch}/{epochs_per_iter}  loss={running_loss:.4f}")

        save_checkpoint(inversion_model, optimizer, epoch, os.path.join(iter_save_dir, "last.pt"))
        if running_loss < best_loss:
            best_loss = running_loss
            no_improve_count = 0
            save_checkpoint(inversion_model, optimizer, epoch, os.path.join(iter_save_dir, "best.pt"))
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop_patience:
                print(f"[PDA iter {iteration}] Early stopping")
                break

    print(f"[PDA iter {iteration}] Checkpoint saved to {iter_save_dir}")
    return inversion_model


def run_pda_iteration(iteration: int, inversion_model: nn.Module, enhancenet: nn.Module, forward_simulator, target_seismic_loader: DataLoader, cache_root: str, save_dir: str, epochs_per_iter: int = 5, batch_size: int = 32, lr: float = 0.001, device: torch.device = torch.device("cuda"), use_amp: bool = True, reuse_cache: bool = False, cleanup_cache: bool = False, early_stop_patience: int = 5):
    iter_cache_dir = generate_intermediate_domain_cache(
        iteration=iteration,
        inversion_model=inversion_model,
        enhancenet=enhancenet,
        forward_simulator=forward_simulator,
        target_seismic_loader=target_seismic_loader,
        cache_root=cache_root,
        device=device,
        reuse_cache=reuse_cache,
        cleanup_cache=cleanup_cache,
    )
    return fine_tune_on_intermediate_domain(
        iteration=iteration,
        inversion_model=inversion_model,
        cache_dir=iter_cache_dir,
        save_dir=save_dir,
        epochs_per_iter=epochs_per_iter,
        batch_size=batch_size,
        lr=lr,
        device=device,
        use_amp=use_amp,
        early_stop_patience=early_stop_patience,
    )


def run_pda(inversion_model: nn.Module, enhancenet: nn.Module, forward_simulator, target_root: str, cache_root: str, save_dir: str, iterations: int = 3, epochs_per_iter: int = 5, batch_size: int = 32, lr: float = 0.001, device: torch.device = torch.device("cuda"), use_amp: bool = True, reuse_cache: bool = False, cleanup_cache: bool = False, mmap: bool = False, early_stop_patience: int = 5):
    target_dataset = SeismicOnlyDataset(target_root, mmap=mmap)
    target_loader = DataLoader(target_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    for iteration in range(1, iterations + 1):
        inversion_model = run_pda_iteration(
            iteration=iteration,
            inversion_model=inversion_model,
            enhancenet=enhancenet,
            forward_simulator=forward_simulator,
            target_seismic_loader=target_loader,
            cache_root=cache_root,
            save_dir=save_dir,
            epochs_per_iter=epochs_per_iter,
            batch_size=batch_size,
            lr=lr,
            device=device,
            use_amp=use_amp,
            reuse_cache=reuse_cache,
            cleanup_cache=cleanup_cache,
            early_stop_patience=early_stop_patience,
        )

    return inversion_model
