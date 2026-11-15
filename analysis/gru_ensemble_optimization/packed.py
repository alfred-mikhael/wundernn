"""Pack compatible GRUs into vectorized single-row inference operations."""

import torch
from torch import nn
from torch.nn import functional as F

from models.architectures.gru import GRURegressor
from models.feature_engineering.lag_profile import AdjustedEWStatisticsState
from models.feature_engineering.statistics import update_moving_variance, variance_standard_deviation


class InferenceRowFeatures(nn.Module):
    """Remove gradient-only branches from the single-row feature transform."""

    def __init__(self, original, *, simplify_variance=True):
        super().__init__()
        self.indices = original.indices
        self.short_index, self.slow_index = original.short_index, original.slow_index
        self.epsilon = original.epsilon
        self.simplify_variance = simplify_variance
        self.register_buffer("decay", torch.tensor([1-2/(s+1) for s in original.spans]).reshape(1,-1,1))

    def forward(self, features, state):
        selected = features[..., list(self.indices)]
        weight = self.decay*state.weight_sum+1
        squared = self.decay.square()*state.squared_weight_sum+1
        rate = weight.reciprocal()
        mean, variance = update_moving_variance(selected, state.mean, state.variance, rate, 1-rate)
        correction = 1-squared/weight.square()
        if self.simplify_variance:
            # First-row variance is exactly zero; a finite denominator preserves it.
            std = (variance/correction.clamp_min(1e-8)).clamp_min(0).sqrt()
        else:
            valid = correction > 0
            corrected = torch.where(valid, variance/torch.where(valid, correction, 1.), 0.)
            std = variance_standard_deviation(corrected)
        slow = std[:, self.slow_index:self.slow_index+1].clamp_min(self.epsilon)
        short = std[:, self.short_index:self.short_index+1].clamp_min(self.epsilon)
        level = (selected-mean[:, self.slow_index:self.slow_index+1])/slow
        output = torch.cat((features, std.flatten(1).unsqueeze(1), short.log()-slow.log(), level), -1)
        return output, AdjustedEWStatisticsState(mean, variance, weight, squared)


class PackedGRUs(nn.Module):
    """Share input projections and batch independent recurrent/readout matrices."""

    def __init__(self, models, feature_transform, *, dense_recurrent=False, fold=False):
        super().__init__()
        first = models[0]
        self.count, self.width = len(models), first.gru.hidden_size
        self.head_width = first.head1.out_features
        self.features = feature_transform
        self.dense_recurrent = dense_recurrent
        self.fold = fold
        for model in models:
            if type(model) is not GRURegressor:
                raise ValueError("Packed export supports standard GRURegressor checkpoints only")
            assert model.gru.num_layers == 1 and not model.gru.bidirectional
            assert model.gru.hidden_size == self.width
            assert model.head1.out_features == self.head_width
            assert model.layernorm.eps == first.layernorm.eps
            for key in ("spans", "indices", "epsilon"):
                assert getattr(model.compute_features, key) == getattr(first.compute_features, key)
            torch.testing.assert_close(model.feature_mean, first.feature_mean, atol=0, rtol=0)
            torch.testing.assert_close(model.feature_scale, first.feature_scale, atol=0, rtol=0)
        self.epsilon = first.layernorm.eps
        self.register_buffer("feature_mean", first.feature_mean.detach().clone())
        self.register_buffer("feature_scale", first.feature_scale.detach().clone())
        # One GEMV computes every input-to-GRU projection and every readout skip.
        self.register_buffer("input_weight", torch.cat([
            torch.cat((m.gru.weight_ih_l0, m.head1.weight[:, self.width:])) for m in models]).detach())
        self.register_buffer("input_bias", torch.cat([
            torch.cat((m.gru.bias_ih_l0, m.head1.bias)) for m in models]).detach())
        recurrent = [m.gru.weight_hh_l0.detach() for m in models]
        self.register_buffer("recurrent_weight", torch.block_diag(*recurrent) if dense_recurrent
                             else torch.stack([w.T for w in recurrent]))
        self.register_buffer("recurrent_bias", torch.stack([m.gru.bias_hh_l0 for m in models]).detach().unsqueeze(1))
        self.register_buffer("norm_weight", torch.stack([m.layernorm.weight for m in models]).detach().unsqueeze(1))
        self.register_buffer("norm_bias", torch.stack([m.layernorm.bias for m in models]).detach().unsqueeze(1))
        self.register_buffer("head_weight", torch.stack([m.head1.weight[:, :self.width].T for m in models]).detach())
        self.register_buffer("output_weight", torch.stack([m.head2.weight.T for m in models]).detach())
        self.register_buffer("output_bias", torch.stack([m.head2.bias for m in models]).detach().unsqueeze(1))
        if fold:
            self.fold_constants()

    def fold_constants(self):
        """Fold layernorm affine terms into readout, and the average into output."""
        bias = torch.bmm(self.norm_bias, self.head_weight).squeeze(1)
        input_bias = self.input_bias.reshape(self.count, -1).clone()
        input_bias[:, 3*self.width:] += bias
        self.input_bias = input_bias.flatten()
        self.head_weight = self.head_weight*self.norm_weight.transpose(1,2)
        self.output_weight = self.output_weight.permute(2,0,1).reshape(2,-1)/self.count
        self.output_bias = self.output_bias.mean(0).flatten()

    def forward(self, features, hidden, mean, variance, weight, squared):
        raw = (features-self.feature_mean)/self.feature_scale
        engineered, feature_state = self.features(raw, AdjustedEWStatisticsState(mean, variance, weight, squared))
        projected = F.linear(engineered, self.input_weight, self.input_bias).reshape(self.count, 1, -1)
        inputs, skip = projected.split((3*self.width, self.head_width), dim=-1)
        if self.dense_recurrent:
            recurrent = F.linear(hidden.flatten(), self.recurrent_weight).reshape(self.count, 1, -1)
        else:
            recurrent = torch.bmm(hidden, self.recurrent_weight)
        recurrent = recurrent + self.recurrent_bias
        inn, hn = inputs[..., 2*self.width:], recurrent[..., 2*self.width:]
        reset, update = (inputs[..., :2*self.width]+recurrent[..., :2*self.width]).sigmoid().chunk(2, dim=-1)
        candidate = (inn+reset*hn).tanh()
        hidden = candidate+update*(hidden-candidate)
        normalized = F.layer_norm(hidden, (self.width,), eps=self.epsilon)
        if not self.fold:
            normalized = normalized*self.norm_weight+self.norm_bias
        head = F.gelu(torch.bmm(normalized, self.head_weight)+skip)
        if self.fold:
            prediction = F.linear(head.reshape(1, 1, -1), self.output_weight, self.output_bias)
        else:
            prediction = (torch.bmm(head, self.output_weight)+self.output_bias).mean(0, keepdim=True)
        return (prediction, hidden, *feature_state)
