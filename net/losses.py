import torch
import torch.nn as nn
import torch.nn.functional as F


class SeismicBlockLoss(nn.Module):
    """Composite objective for EnhanceNet training."""

    def __init__(self, alpha: float = 0.7, edge_threshold: float = 0.01, grad_clip: float = 1.0, mae_alpha: float = 2.0, k: float = 5.0):
        super().__init__()
        self.alpha = alpha
        self.edge_threshold = edge_threshold
        self.grad_clip = grad_clip
        self.mae_alpha = mae_alpha
        self.k = k

        sobel_x = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32)
        sobel_y = torch.tensor([[[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]], dtype=torch.float32)
        self.register_buffer("sobel_kernel_x", sobel_x)
        self.register_buffer("sobel_kernel_y", sobel_y)

    def detect_edges(self, img):
        grad_x = torch.clamp(F.conv2d(img, self.sobel_kernel_x.to(img.device), padding=1), -self.grad_clip, self.grad_clip)
        grad_y = torch.clamp(F.conv2d(img, self.sobel_kernel_y.to(img.device), padding=1), -self.grad_clip, self.grad_clip)
        magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        max_grad = magnitude.max()
        if max_grad < 1e-6:
            return torch.zeros_like(magnitude)
        return (magnitude > self.edge_threshold * max_grad).float()

    def forward(self, pred, target):
        edges = self.detect_edges(target)
        weighted_mask = torch.where(edges > 0, torch.ones_like(target) * self.mae_alpha, torch.ones_like(target))
        recon_loss = torch.mean(weighted_mask * torch.abs(pred - target))

        pred_x = torch.clamp(F.conv2d(pred, self.sobel_kernel_x.to(pred.device), padding=1), -self.grad_clip, self.grad_clip)
        pred_y = torch.clamp(F.conv2d(pred, self.sobel_kernel_y.to(pred.device), padding=1), -self.grad_clip, self.grad_clip)
        pred_mag = torch.sqrt(pred_x**2 + pred_y**2 + 1e-8)
        boundary_grad = pred_mag * edges
        boundary_loss = torch.mean(torch.exp(-1 * self.k * boundary_grad))

        total = self.alpha * recon_loss + (1 - self.alpha) * boundary_loss
        if torch.isnan(total) or torch.isinf(total):
            return recon_loss
        return total
