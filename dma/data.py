"""Dataset metadata and the image preprocessing used for evaluation."""

import gzip
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .augmix_ops import augmentations


BENCHMARKS = {
    "cross-domain": ["oxford_flowers", "dtd", "oxford_pets", "stanford_cars",
                     "ucf101", "caltech101", "food101", "sun397", "fgvc", "eurosat"],
    "ood": ["imagenet", "imagenet-v", "imagenet-a", "imagenet-r", "imagenet-s"],
}
METADATA = Path(__file__).resolve().parents[1] / "metadata"


def load_metadata(name):
    with gzip.open(METADATA / f"{name}.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


class TestImages(Dataset):
    def __init__(self, data_root, metadata, preprocess, augmented=False,
                 order_seed=1, augmentation_seed=1):
        self.root = Path(data_root)
        self.samples = metadata["samples"]
        self.preprocess = preprocess
        self.augmented = augmented
        self.augmentation_seed = augmentation_seed
        self.order = np.random.default_rng(order_seed).permutation(len(self.samples))
        self.crop = transforms.Compose([
            transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()])
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.48145466, .4578275, .40821073],
                                 [.26862954, .26130258, .27577711])])

    def __len__(self):
        return len(self.samples)

    def _augmix(self, image):
        cropped = self.crop(image)
        original = self.normalize(cropped)
        weights = np.float32(np.random.dirichlet([1., 1., 1.]))
        coefficient = np.float32(np.random.beta(1., 1.))
        mixture = torch.zeros_like(original)
        for i in range(3):
            transformed = cropped.copy()
            for _ in range(np.random.randint(1, 4)):
                transformed = np.random.choice(augmentations)(transformed, 1)
            mixture += weights[i] * self.normalize(transformed)
        return coefficient * original + (1 - coefficient) * mixture

    def __getitem__(self, position):
        index = int(self.order[position])
        relative_path, label = self.samples[index]
        path = self.root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}. See Dataset preparation in README.md.")
        with Image.open(path) as source:
            image = source.convert("RGB")
        if not self.augmented:
            return self.preprocess(image).unsqueeze(0), label
        # Tie augmentation to the recorded image index, independently of arrival order.
        seed = self.augmentation_seed * 1000003 + index
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        views = [self.preprocess(image)] + [self._augmix(image) for _ in range(63)]
        return torch.stack(views), label
