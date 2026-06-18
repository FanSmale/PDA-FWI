import argparse

import torch

from func.checkpoint import load_checkpoint
from func.datasets_reader import PairedSeismicDataset
from func.enhance import train_enhance
from func.utils import get_device, set_seed
from net.ConvNeXtFWI import ConvNeXtFWI
from net.EnhanceNet import create_enhancenet
from net.losses import SeismicBlockLoss


def parse_args():
    parser = argparse.ArgumentParser(description="EnhanceNet training")
    parser.add_argument("--source-root", type=str, required=True, help="Path to source paired data directory")
    parser.add_argument("--pretrained-ckpt", type=str, required=True, help="Path to pretrained ConvNeXt checkpoint")
    parser.add_argument("--save-dir", type=str, default="runs/enhance", help="Checkpoint save directory")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--noise-min", type=float, default=0.01)
    parser.add_argument("--noise-max", type=float, default=0.5)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mmap", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    print(f"Loading source data from {args.source_root}")
    dataset = PairedSeismicDataset(args.source_root, mmap=args.mmap)
    all_seismic = []
    all_vmodel = []
    for index in range(len(dataset)):
        seismic, vmodel = dataset[index]
        all_seismic.append(seismic)
        all_vmodel.append(vmodel)
    seismic = torch.stack(all_seismic)
    vmodel = torch.stack(all_vmodel).unsqueeze(1) if all_vmodel[0].dim() == 2 else torch.stack(all_vmodel)
    print(f"  seismic: {seismic.shape}, vmodel: {vmodel.shape}")

    backbone_model = ConvNeXtFWI(backbone=args.backbone, pretrained=False)
    load_checkpoint(backbone_model, args.pretrained_ckpt, device=args.device)
    backbone_model.to(device)
    backbone_model.eval()
    print(f"Loaded pretrained ConvNeXt from {args.pretrained_ckpt}")

    enhancenet = create_enhancenet()
    print("EnhanceNet: EnhanceNetTanh + EnhanceNetRobustWrapper")

    train_enhance(
        enhancenet=enhancenet,
        pretrained_model=backbone_model,
        seismic=seismic,
        vmodel=vmodel,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        device=device,
        loss_fn=SeismicBlockLoss(),
        val_split=args.val_split,
    )
    print(f"EnhanceNet training complete. Checkpoints saved to {args.save_dir}")


if __name__ == "__main__":
    main()
