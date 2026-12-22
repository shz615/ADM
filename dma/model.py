"""Adaptive Discriminant Metric (ADM) for frozen CLIP features."""

import torch
import torch.nn.functional as F


class DMA:
    """Maintain bounded online statistics and predict one image at a time.

    Text features have shape [classes, dimension]. The two score channels
    contain handcrafted and enriched CuPL scores, respectively. Labels are
    never passed to this class.
    """

    def __init__(self, handcrafted, enriched, refresh_interval=128):
        self.c, self.d = handcrafted.shape
        self.K = min(4 * self.c, 1024)
        self.B = int(refresh_interval)
        if self.B < 1 or enriched.shape != handcrafted.shape:
            raise ValueError("Check the refresh interval and text feature shapes.")
        device = handcrafted.device
        self.steps = 0
        self.T = F.normalize(.25 * handcrafted.float() + .75 * enriched.float(), dim=1)
        self.eye = torch.eye(self.d, device=device)
        # M_c, F_c, R_c, G_c in the paper.
        self.mass = torch.zeros(self.c, device=device)
        self.feature_sum = torch.zeros(self.c, self.d, device=device)
        self.squared_mass = torch.zeros(self.c, device=device)
        self.squared_weight_feature_sum = torch.zeros_like(self.feature_sum)
        self.second_moment = torch.zeros(self.d, self.d, device=device)
        self.stream_sum = torch.zeros(self.d, device=device)
        self.count = torch.zeros((), device=device)
        self.mean = torch.zeros(self.d, device=device)
        self.metric = self.eye.clone()
        self.weight = self.T.clone()
        self.class_norm = torch.ones(self.c, device=device)
        self.bias = torch.zeros(self.c, device=device)
        self.ready = torch.zeros((), device=device)
        self.group_count = torch.zeros(self.K, device=device)
        self.group_sum = torch.zeros(self.K, self.d, device=device)
        self.group_prob_sum = torch.zeros(self.K, self.c, device=device)
        self.block_features = torch.zeros(self.B, self.d, device=device)
        self.block_probs = torch.zeros(self.B, self.c, device=device)
        self.block_groups = torch.zeros(self.B, dtype=torch.long, device=device)

    def _accumulate(self, x, q):
        mean = self.stream_sum / self.count.clamp_min(1)
        centers = self.group_sum / self.group_count.clamp_min(1)[:, None] - mean
        visual = F.normalize(centers, dim=1) @ F.normalize(x - mean, dim=0)
        probs = self.group_prob_sum / self.group_count.clamp_min(1)[:, None]
        probs = probs / probs.sum(1, keepdim=True).clamp_min(1e-12)
        agreement = probs.clamp_min(0).sqrt() @ q.clamp_min(0).sqrt()
        similarity = .5 * (visual + agreement)
        similarity = torch.where(self.group_count > 0, similarity,
                                 torch.full_like(similarity, -1e4))
        index = torch.where(self.count < self.K, self.count.long(),
                            similarity.argmax()).reshape(1)
        self.group_count.index_add_(0, index, torch.ones_like(self.count).reshape(1))
        self.group_sum.index_add_(0, index, x[None])
        self.group_prob_sum.index_add_(0, index, q[None])
        self.second_moment += torch.outer(x, x)
        self.stream_sum += x
        self.count += 1
        position = (self.count.long() - 1).remainder(self.B).reshape(1)
        self.block_features.index_copy_(0, position, x[None])
        self.block_probs.index_copy_(0, position, q[None])
        self.block_groups.index_copy_(0, position, index)
        return index

    def _refresh(self):
        count = self.group_count
        probs = self.group_prob_sum / count.clamp_min(1)[:, None]
        probs = torch.where((count > 0)[:, None], probs,
                            torch.full_like(probs, 1 / self.c))
        probs = probs.double().clamp_min(1e-12)
        probs = probs / probs.sum(1, keepdim=True)
        marginal = (count.double() / self.count.double()) @ probs
        bias = -.5 * marginal.log()
        bias -= bias.mean()
        own = self.block_probs.double().clamp_min(1e-12)
        context = probs.index_select(0, self.block_groups)
        weights = (.5 * (own.log() + context.log()) + bias).softmax(1)
        x = self.block_features.double()
        self.mass.copy_((self.mass.double() + weights.sum(0)).float())
        self.feature_sum.copy_((self.feature_sum.double() + weights.T @ x).float())
        self.squared_mass.copy_((self.squared_mass.double() + weights.square().sum(0)).float())
        self.squared_weight_feature_sum.copy_(
            (self.squared_weight_feature_sum.double() + weights.square().T @ x).float())
        self.bias.copy_(bias.float())

        n = self.count.double()
        mass = self.mass.double()
        feature_sum = self.feature_sum.double()
        squared_sum = self.squared_weight_feature_sum.double()
        squared_mass = self.squared_mass.double()
        mean = self.stream_sum.double() / n
        prior = mass / n
        text = self.T.double()
        denominator = mass.clamp_min(1e-8)
        anchor = mean[None] + text - (prior @ text)[None]
        raw = feature_sum / denominator[:, None]
        variance = (squared_mass * (1 + raw.square().sum(1))
                    - 2 * (raw * squared_sum).sum(1)) / denominator.square()
        variance = variance.clamp_min(0)
        beta = (variance / (raw - anchor).square().sum(1).clamp_min(1e-12)).clamp(0, 1)
        beta = torch.where(mass > 1e-8, beta, torch.ones_like(beta))
        centers = (1 - beta[:, None]) * raw + beta[:, None] * anchor
        residual = (self.second_moment.double() - feature_sum.T @ centers
                    - centers.T @ feature_sum + centers.T @ (mass[:, None] * centers))
        within = (residual + residual.T) * .5 / n
        eta = self.d / (n + self.d)
        covariance = ((1 - eta) * within
                      + eta * within.diag().mean().clamp_min(1e-8) * self.eye.double())
        cholesky = torch.linalg.cholesky(covariance)
        metric = torch.cholesky_inverse(cholesky)
        centered = centers - mean[None]
        weight = centered @ metric
        norm = (weight * centered).sum(1).clamp_min(1e-12)
        self.mean.copy_(mean.float())
        self.metric.copy_(metric.float())
        self.weight.copy_(weight.float())
        self.class_norm.copy_(norm.float())
        self.ready.fill_(1)

    @torch.no_grad()
    def predict(self, feature, scores):
        """Update from an unlabeled observation and return its class scores."""
        x = F.normalize(feature.float(), dim=0)
        z = scores.float()
        frozen = .25 * z[0] + .75 * z[1]
        q = .25 * z[0].softmax(0) + .75 * z[1].softmax(0)
        class_support = (q * self.mass / (self.mass + 1)).sum()
        index = self._accumulate(x, q)
        # Use group evidence preceding the current observation for the gate.
        previous_count = (self.group_count.index_select(0, index)[0] - 1).clamp_min(0)
        previous_probs = ((self.group_prob_sum.index_select(0, index)[0] - q).clamp_min(0)
                          / previous_count.clamp_min(1))
        previous_probs = previous_probs / previous_probs.sum().clamp_min(1e-12)
        agreement = (q.clamp_min(0).sqrt() * previous_probs.clamp_min(0).sqrt()).sum()
        agreement = torch.where(previous_count > 0, agreement.clamp(0, 1),
                                torch.zeros_like(agreement))
        gate = class_support * (previous_count / (previous_count + 1)) * agreement.pow(2.)
        if (self.steps + 1) % self.B == 0:
            self._refresh()
        u = x - self.mean
        visual = 100 * (self.weight @ u) / (
            self.class_norm * (u @ (self.metric @ u)).clamp_min(1e-12)).sqrt()
        full = frozen + self.ready * (visual - visual.mean()) + self.ready * self.bias
        self.steps += 1
        return frozen + gate * (full - frozen)
