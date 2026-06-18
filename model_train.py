import argparse

from func.checkpoint import load_checkpoint
from func.forward_simulator import ForwardSimulator, RickerSourceGenerator
from func.pda import run_pda
from func.utils import get_device, set_seed
from net.ConvNeXtFWI import ConvNeXtFWI
from net.EnhanceNet import create_enhancenet


def parse_args():
    parser = argparse.ArgumentParser(description="PDA-FWI iterative adaptation")
    parser.add_argument("--target-root", type=str, required=True, help="Path to target seismic-only data directory")
    parser.add_argument("--pretrained-ckpt", type=str, required=True, help="Path to pretrained ConvNeXt checkpoint")
    parser.add_argument("--enhance-ckpt", type=str, required=True, help="Path to EnhanceNet checkpoint")
    parser.add_argument("--cache-root", type=str, default="cache", help="Intermediate-domain cache directory")
    parser.add_argument("--save-dir", type=str, default="runs/pda", help="Checkpoint save directory")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--iterations", type=int, default=3, help="Number of PDA iterations")
    parser.add_argument("--epochs-per-iter", type=int, default=20, help="Max fine-tuning epochs per PDA iteration")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-cache", action="store_true", default=False, help="Reuse existing cache")
    parser.add_argument("--cleanup-cache", action="store_true", default=False, help="Delete cache before generating")
    parser.add_argument("--mmap", action="store_true", default=False)
    parser.add_argument("--fw-nz", type=int, default=70)
    parser.add_argument("--fw-nx", type=int, default=70)
    parser.add_argument("--fw-dx", type=float, default=10.0)
    parser.add_argument("--fw-dt", type=float, default=0.001)
    parser.add_argument("--fw-nt", type=int, default=1000)
    parser.add_argument("--fw-shots", type=int, default=5)
    parser.add_argument("--fw-freq", type=float, default=15.0)
    parser.add_argument("--fw-source-spacing", type=int, default=14)
    parser.add_argument("--fw-first-source-offset", type=int, default=7)
    parser.add_argument("--fw-receivers-per-shot", type=int, default=70)
    parser.add_argument("--fw-pml-width", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    model = ConvNeXtFWI(backbone=args.backbone, pretrained=False)
    load_checkpoint(model, args.pretrained_ckpt, device=args.device)
    model.to(device)
    print(f"Loaded ConvNeXt from {args.pretrained_ckpt}")

    enhancenet = create_enhancenet()
    load_checkpoint(enhancenet, args.enhance_ckpt, device=args.device)
    enhancenet.to(device)
    print(f"Loaded EnhanceNet from {args.enhance_ckpt}")

    simulator = ForwardSimulator(
        nz=args.fw_nz,
        nx=args.fw_nx,
        dx=args.fw_dx,
        dt=args.fw_dt,
        nt=args.fw_nt,
        shots=args.fw_shots,
        source_generator=RickerSourceGenerator(freq=args.fw_freq),
        source_spacing=args.fw_source_spacing,
        first_source_offset=args.fw_first_source_offset,
        receivers_per_shot=args.fw_receivers_per_shot,
        pml_width=args.fw_pml_width,
        device=args.device,
    )

    run_pda(
        inversion_model=model,
        enhancenet=enhancenet,
        forward_simulator=simulator,
        target_root=args.target_root,
        cache_root=args.cache_root,
        save_dir=args.save_dir,
        iterations=args.iterations,
        epochs_per_iter=args.epochs_per_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        reuse_cache=args.reuse_cache,
        cleanup_cache=args.cleanup_cache,
        mmap=args.mmap,
    )
    print(f"PDA adaptation complete. Checkpoints saved to {args.save_dir}")


if __name__ == "__main__":
    main()
