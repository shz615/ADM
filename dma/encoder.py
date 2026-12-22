"""Frozen CLIP text encoding and image observations."""

import clip
import torch


@torch.no_grad()
def encode_text_banks(model, metadata, device):
    handcrafted, enriched = [], []
    for index, name in enumerate(metadata["classes"]):
        hand_prompts = [template.format(name.replace("_", " "))
                        for template in metadata["templates"]]
        start, end = metadata["offsets"][index:index + 2]
        enriched_prompts = metadata["prompts"][start:end]
        for prompts, bank in [(hand_prompts, handcrafted), (enriched_prompts, enriched)]:
            chunks = []
            for offset in range(0, len(prompts), 128):
                tokens = clip.tokenize(prompts[offset:offset + 128], truncate=False).to(device)
                encoded = model.encode_text(tokens)
                encoded /= encoded.norm(dim=-1, keepdim=True)
                chunks.append(encoded)
            center = torch.cat(chunks).mean(0)
            bank.append(center / center.norm())
    return torch.stack(handcrafted), torch.stack(enriched)


@torch.no_grad()
def encode_observation(model, views, handcrafted, enriched):
    features = model.encode_image(views)
    features /= features.norm(dim=-1, keepdim=True)
    # Preserve the native half-precision ordering: scale before matrix multiplication.
    hand_scores = 100. * features @ handcrafted.T
    if len(features) == 1:
        rich_scores = 100. * features @ enriched.T
        return features[0], torch.stack((hand_scores[0], rich_scores[0])).float()
    if len(features) != 64:
        raise ValueError("OOD evaluation requires one center view and 63 augmented views.")
    entropy = -(hand_scores.softmax(1) * hand_scores.log_softmax(1)).sum(1)
    selected = torch.argsort(entropy)[:6]
    # Scores average selected views. ADM normalizes the mean feature in predict().
    rich_scores = 100. * features[selected] @ enriched.T
    return features[selected].mean(0), torch.stack(
        (hand_scores[selected].mean(0), rich_scores.mean(0))).float()
