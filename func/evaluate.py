import os

import torch
from torch.utils.data import DataLoader

from func.metrics import compute_all_metrics
from func.utils import save_json


def evaluate(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, output_path: str = None, data_min: float = None, data_max: float = None, save_predictions: bool = False, save_dir: str = None):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for seismic, vmodel in dataloader:
            seismic = seismic.to(device)
            pred = model(seismic)
            all_preds.append(pred.cpu())
            all_targets.append(vmodel)

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    data_range = data_max - data_min if data_min is not None and data_max is not None else None
    metrics = compute_all_metrics(preds, targets, data_range=data_range, data_min=data_min, data_max=data_max)

    if output_path is not None:
        save_json(metrics, output_path)

    if save_predictions and save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(preds, os.path.join(save_dir, "predictions.pt"))

    return metrics
