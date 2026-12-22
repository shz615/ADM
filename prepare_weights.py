"""Download the two official CLIP checkpoints before offline evaluation."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

import clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, default=Path("weights"))
    args = parser.parse_args()
    args.weights_root.mkdir(parents=True, exist_ok=True)
    for backbone in ["ViT-B/16", "RN50"]:
        url = clip.clip._MODELS[backbone]
        expected = url.split("/")[-2]
        target = args.weights_root / (backbone.replace("/", "-") + ".pt")
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(f"Verified {target}")
            continue
        temporary = target.with_suffix(".download")
        print(f"Downloading {backbone}")
        urllib.request.urlretrieve(url, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {temporary}")
        temporary.replace(target)
        print(f"Verified {target}")


if __name__ == "__main__":
    main()
