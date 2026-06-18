import torch
import torch.nn.functional as F

import lpips
from piq import psnr as piq_psnr
from piq import ssim as piq_ssim

_lpips_model = None


def _to_float32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype == torch.float16 else t


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def bmae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target, reduction="none").mean(dim=(1, 2, 3)).mean()


def bmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3)).mean()


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = None, data_min: float = None, data_max: float = None) -> torch.Tensor:
    pred, target = _to_float32(pred), _to_float32(target)
    if data_range is None:
        if data_min is not None and data_max is not None:
            data_range = data_max - data_min
        else:
            data_range = float(torch.max(pred) - torch.min(target))
    if data_min is None:
        data_min = min(pred.min().item(), target.min().item())
    pred_norm = torch.clamp((pred - data_min) / data_range, 0, 1)
    target_norm = torch.clamp((target - data_min) / data_range, 0, 1)
    return piq_ssim(pred_norm, target_norm, data_range=1.0, reduction="none").mean()


def psnr_metric(pred: torch.Tensor, target: torch.Tensor, data_range: float = None, data_min: float = None, data_max: float = None) -> torch.Tensor:
    pred, target = _to_float32(pred), _to_float32(target)
    if data_range is None:
        if data_min is not None and data_max is not None:
            data_range = data_max - data_min
        else:
            data_range = float(torch.max(pred) - torch.min(target))
    if data_min is None:
        data_min = min(pred.min().item(), target.min().item())
    pred_norm = torch.clamp((pred - data_min) / data_range, 0, 1)
    target_norm = torch.clamp((target - data_min) / data_range, 0, 1)
    return piq_psnr(pred_norm, target_norm, data_range=1.0, reduction="none").mean()


def uqi(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    batch_size = pred.shape[0]
    x = pred.reshape(batch_size, -1)
    y = target.reshape(batch_size, -1)
    x_mean = x.mean(dim=1, keepdim=True)
    y_mean = y.mean(dim=1, keepdim=True)
    x_var = torch.var(x, dim=1, unbiased=False)
    y_var = torch.var(y, dim=1, unbiased=False)
    xy_cov = torch.mean((x - x_mean) * (y - y_mean), dim=1)
    numerator = 4 * x_mean.squeeze() * y_mean.squeeze() * xy_cov
    denominator = (x_mean.squeeze() ** 2 + y_mean.squeeze() ** 2) * (x_var + y_var)
    result = torch.where(denominator == 0, torch.tensor(0.0, device=pred.device, dtype=pred.dtype), numerator / denominator)
    return result.mean()


def lpips_metric(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net="alex", spatial=False).eval()
    pred, target = _to_float32(pred), _to_float32(target)
    _lpips_model = _lpips_model.to(pred.device)
    if pred.shape[1] == 1:
        pred = pred.repeat(1, 3, 1, 1)
        target = target.repeat(1, 3, 1, 1)
    with torch.no_grad():
        return _lpips_model(pred, target).mean()


def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor, data_range: float = None, data_min: float = None, data_max: float = None) -> dict:
    return {
        "MAE": mae(pred, target).item(),
        "MSE": mse(pred, target).item(),
        "BMAE": bmae(pred, target).item(),
        "BMSE": bmse(pred, target).item(),
        "PSNR": psnr_metric(pred, target, data_range, data_min, data_max).item(),
        "SSIM": ssim(pred, target, data_range, data_min, data_max).item(),
        "UQI": uqi(pred, target).item(),
        "LPIPS": lpips_metric(pred, target).item(),
    }
