# Adaptive Discriminant Metric for Test-Time Adaptation of Vision-Language Models

| Table 1 · Cross-domain · ViT-B/16 | Table 2 · Cross-domain · ResNet-50 | Table 3 · OOD · ViT-B/16 | Table 4 · OOD · ResNet-50 |
| :---: | :---: | :---: | :---: |
| [Per-sample scores (.xlsx)](https://github.com/shz615/ADM/releases/download/scores-tables-1-4/Table_1_Source_Data.xlsx) | [Per-sample scores (.xlsx)](https://github.com/shz615/ADM/releases/download/scores-tables-1-4/Table_2_Source_Data.xlsx) | [Per-sample scores (.xlsx)](https://github.com/shz615/ADM/releases/download/scores-tables-1-4/Table_3_Source_Data.xlsx) | [Per-sample scores (.xlsx)](https://github.com/shz615/ADM/releases/download/scores-tables-1-4/Table_4_Source_Data.xlsx) |

Each workbook contains the final class scores from Adaptive Discriminant Metric (ADM) for each test image, along with the image identifier and the true and predicted labels. These scores reproduce the ADM results in the corresponding table.

## Installation

Use Python 3.10 and an NVIDIA CUDA GPU. The following commands install the environment used to verify this release:

```bash
conda create -n adm python=3.10 -y
conda activate adm
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Download the official CLIP checkpoints once:

```bash
python prepare_weights.py
```

The checkpoints are saved under `weights/`. Evaluation uses local images and checkpoints and does not require an internet connection.

## Dataset preparation

```text
data/
├── oxford_flowers/jpg/
├── dtd/images/
├── oxford_pets/images/
├── stanford_cars/cars_test/
├── ucf101/UCF-101-midframes/
├── caltech-101/101_ObjectCategories/
├── food-101/images/
├── sun397/SUN397/
├── fgvc_aircraft/images/
├── eurosat/2750/
├── imagenet/images/val/
├── imagenetv2/imagenetv2-matched-frequency-format-val/
├── imagenet-adversarial/imagenet-a/
├── imagenet-rendition/imagenet-r/
└── imagenet-sketch/images/
```

## Run the main experiments

```bash
# Cross-domain generalization with ViT-B/16
python evaluate.py --benchmark cross-domain --backbone ViT-B/16

# Cross-domain generalization with ResNet-50
python evaluate.py --benchmark cross-domain --backbone RN50

# OOD generalization with ViT-B/16
python evaluate.py --benchmark ood --backbone ViT-B/16

# OOD generalization with ResNet-50
python evaluate.py --benchmark ood --backbone RN50
```

## Selected results

**Figure 9. Effect of the discriminant metric on predictions from the visual branch.** Each panel compares the labeled-class score minus the highest competing-class score before and after metric adaptation. Positive values indicate correct predictions.

![Figure 9: Effect of the discriminant metric](assets/figure9.png)

**Figure 10. UMAP visualization of image features and class representations on EuroSAT.** The panels compare PTA and ADM, with enlarged views of four classes.

![Figure 10: EuroSAT visualization](assets/figure10.png)

**Figure 12. Performance and efficiency on an NVIDIA Jetson Orin NX.** The horizontal axis shows inference throughput, the vertical axis shows accuracy, and circle area indicates peak memory.

![Figure 12: Evaluation on an edge device](assets/figure12.png)

## Acknowledgments

Our implementation builds on [CLIP](https://github.com/openai/CLIP) and [PTA](https://github.com/hzhxmu/PTA). We thank the authors for making their code publicly available.
