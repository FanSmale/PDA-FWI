import argparse

from torch.utils.data import DataLoader

from func.checkpoint import load_checkpoint
from func.datasets_reader import PairedSeismicDataset
from func.evaluate import evaluate
from func.utils import get_device, set_seed
from net.ConvNeXtFWI import ConvNeXtFWI


def parse_args():
    parser = argparse.ArgumentParser(description="PDA-FWI offline evaluation")
    parser.add_argument("--target-root", type=str, required=True, help="Path to target eval paired data (seismic/ + vmodel/)")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default=None, help="Path to save metrics JSON")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mmap", action="store_true", default=False)
    parser.add_argument("--data-min", type=float, default=None, help="Data minimum for SSIM/PSNR normalization")
    parser.add_argument("--data-max", type=float, default=None, help="Data maximum for SSIM/PSNR normalization")
    parser.add_argument("--save-predictions", action="store_true", default=False)
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    model = ConvNeXtFWI(backbone=args.backbone, pretrained=False)
    load_checkpoint(model, args.ckpt, device=args.device)
    model.to(device)
    model.eval()
    print(f"Loaded model from {args.ckpt}")

    dataset = PairedSeismicDataset(args.target_root, mmap=args.mmap)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    print(f"Evaluating on {len(dataset)} samples from {args.target_root}")

    metrics = evaluate(
        model=model,
        dataloader=loader,
        device=device,
        output_path=args.output,
        data_min=args.data_min,
        data_max=args.data_max,
        save_predictions=args.save_predictions,
        save_dir=args.save_dir,
    )

    print("\n=== Evaluation Results ===")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")

    if args.output:
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
