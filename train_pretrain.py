import argparse

from func.datasets_reader import PairedSeismicDataset
from func.pretrain import train_pretrain
from func.utils import get_device, set_seed
from net.ConvNeXtFWI import ConvNeXtFWI


def parse_args():
    parser = argparse.ArgumentParser(description="DL-FWI source-domain pretraining")
    parser.add_argument("--source-root", type=str, required=True, help="Path to source paired data directory")
    parser.add_argument("--save-dir", type=str, default="runs/pretrain", help="Checkpoint save directory")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k", help="ConvNeXt backbone name")
    parser.add_argument("--pretrained", action="store_true", default=False, help="Use pretrained backbone weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mmap", action="store_true", default=False, help="Use mmap for data loading")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    print(f"Loading source data from {args.source_root}")
    dataset = PairedSeismicDataset(args.source_root, mmap=args.mmap)
    print(f"  {len(dataset)} samples found")

    model = ConvNeXtFWI(backbone=args.backbone, pretrained=args.pretrained)
    print(f"Model: ConvNeXtFWI ({args.backbone})")

    train_pretrain(
        model=model,
        train_dataset=dataset,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        val_split=args.val_split,
    )
    print(f"Pretraining complete. Checkpoints saved to {args.save_dir}")


if __name__ == "__main__":
    main()
