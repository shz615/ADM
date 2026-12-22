"""Run ADM on the cross-domain or OOD generalization benchmark."""

import argparse
import json
import os
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dma import DMA
from dma.data import BENCHMARKS, TestImages, load_metadata
from dma.encoder import encode_observation, encode_text_banks


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--backbone", choices=["ViT-B/16", "RN50"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--weights-root", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def check_stop():
    for root in [Path.cwd(), Path(__file__).resolve().parent]:
        for name in ["STOP", "STOP_AFTER_CURRENT_TASK"]:
            if (root / name).exists():
                raise RuntimeError(f"Execution stopped by {root / name}")


def main():
    args = arguments()
    if args.runs < 1 or args.workers < 0:
        raise ValueError("runs must be positive and workers must be nonnegative.")
    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark uses a CUDA GPU and half-precision CLIP encoding.")
    checkpoint = args.weights_root / (args.backbone.replace("/", "-") + ".pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}. Run prepare_weights.py first.")
    torch.set_num_threads(4)
    torch.manual_seed(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    check_stop()
    # Only a local checkpoint is accepted. Evaluation makes no network requests.
    model, preprocess = clip.load(str(checkpoint), device="cuda", jit=False)
    model.eval().requires_grad_(False)
    all_runs = []
    args.output.mkdir(parents=True, exist_ok=True)
    for run in range(args.runs):
        results = {}
        for name in BENCHMARKS[args.benchmark]:
            check_stop()
            metadata = load_metadata(name)
            with torch.inference_mode():
                handcrafted, enriched = encode_text_banks(model, metadata, "cuda")
                memory = DMA(handcrafted, enriched)
                dataset = TestImages(args.data_root, metadata, preprocess,
                                     augmented=args.benchmark == "ood")
                loader = DataLoader(dataset, batch_size=1, shuffle=False,
                                    num_workers=args.workers, pin_memory=True)
                correct = 0
                for position, (views, label) in enumerate(tqdm(loader, desc=f"Run {run + 1}: {name}")):
                    if position % 128 == 0:
                        check_stop()
                    feature, scores = encode_observation(
                        model, views[0].cuda(non_blocking=True), handcrafted, enriched)
                    prediction = int(memory.predict(feature, scores).argmax())
                    # Labels are used exclusively to evaluate the completed prediction.
                    correct += prediction == int(label[0])
            results[name] = 100. * correct / len(dataset)
            print(f"{name}: {results[name]:.2f}%")
            del memory, handcrafted, enriched, loader
        all_runs.append(results)
        average = float(np.mean(list(results.values())))
        print(f"Run {run + 1} average: {average:.2f}%")
    averages = {name: float(np.mean([run[name] for run in all_runs]))
                for name in BENCHMARKS[args.benchmark]}
    report = {"benchmark": args.benchmark, "backbone": args.backbone,
              "runs": all_runs, "per_dataset": averages,
              "average": float(np.mean(list(averages.values())))}
    if args.benchmark == "ood":
        report["ood_average"] = float(np.mean([v for k, v in averages.items() if k != "imagenet"]))
    target = args.output / f"{args.benchmark}_{args.backbone.replace('/', '-')}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    print(f"Average over {args.runs} runs: {report['average']:.2f}%")
    print(f"Saved results to {target}")


if __name__ == "__main__":
    main()
