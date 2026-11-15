"""Vectorized FP32 inference for a two-layer GRU and its FiLM companion."""
import torch
from torch import nn
from torch.nn import functional as F

from models.architectures.gru import GRURegressor
from models.architectures.gru_film import FiLMGRURegressor
from models.feature_engineering.lag_profile import AdjustedEWStatisticsState
from models.feature_engineering.statistics import update_moving_variance


class PairFeatures(nn.Module):
    """Compute union-span statistics once and select each model's own features."""

    def __init__(self, profiles):
        super().__init__()
        first = profiles[0]
        self.indices, self.epsilon = first.indices, first.epsilon
        self.spans = sorted({span for p in profiles for span in p.spans})
        self.span_indices = [[self.spans.index(span) for span in p.spans] for p in profiles]
        self.short = [p.short_index for p in profiles]
        self.slow = [p.slow_index for p in profiles]
        for profile in profiles:
            assert profile.indices == self.indices and profile.epsilon == self.epsilon
            assert profile.output_size == first.output_size
        self.register_buffer("decay", torch.tensor([1-2/(s+1) for s in self.spans]).reshape(1,-1,1))

    def forward(self, raw, state):
        selected = raw[...,list(self.indices)]
        weight = self.decay*state.weight_sum+1
        squared = self.decay.square()*state.squared_weight_sum+1
        rate = weight.reciprocal()
        mean, variance = update_moving_variance(selected,state.mean,state.variance,rate,1-rate)
        correction = (1-squared/weight.square()).clamp_min(1e-8)
        std = (variance/correction).clamp_min(0).sqrt()
        features = []
        for indices, short_index, slow_index in zip(self.span_indices,self.short,self.slow):
            values = std[:,indices]
            short = values[:,short_index:short_index+1].clamp_min(self.epsilon)
            slow = values[:,slow_index:slow_index+1].clamp_min(self.epsilon)
            slow_mean = mean[:,indices[slow_index]:indices[slow_index]+1]
            level = (selected-slow_mean)/slow
            features.append(torch.cat((raw,values.flatten(1).unsqueeze(1),short.log()-slow.log(),level),-1))
        return torch.cat(features,dim=0), AdjustedEWStatisticsState(mean,variance,weight,squared)


def padded_head(model, width):
    """Zero-pad a smaller readout so both models share the same batched shape."""
    padding = width-model.head1.out_features
    return (F.pad(model.head1.weight,(0,0,0,padding)), F.pad(model.head1.bias,(0,padding)),
            F.pad(model.head2.weight,(0,padding)))


class PackedFiLMPair(nn.Module):
    """Keep both two-layer recurrences and dynamic FiLM modulation intact."""

    def __init__(self, models, *, projection="batched"):
        super().__init__()
        if len(models) != 2 or type(models[0]) is not GRURegressor or type(models[1]) is not FiLMGRURegressor:
            raise ValueError("Expected a standard GRU followed by a FiLM GRU")
        first, film = models
        self.width = first.gru.hidden_size
        self.head_width = max(m.head1.out_features for m in models)
        self.epsilon = first.layernorm.eps
        if projection not in ("batched","linear_input","linear_all","union"):
            raise ValueError("Unknown projection strategy")
        self.projection = projection
        for model in models:
            assert model.gru.num_layers == 2 and model.gru.hidden_size == self.width
            assert not model.gru.bidirectional and model.layernorm.eps == self.epsilon
            torch.testing.assert_close(model.feature_mean,first.feature_mean,rtol=0,atol=0)
            torch.testing.assert_close(model.feature_scale,first.feature_scale,rtol=0,atol=0)
        self.features = PairFeatures([m.compute_features for m in models])
        heads = [padded_head(m,self.head_width) for m in models]
        self.register_buffer("feature_mean",first.feature_mean.detach().clone())
        self.register_buffer("feature_scale",first.feature_scale.detach().clone())
        self.register_buffer("input_weight",torch.stack([torch.cat((m.gru.weight_ih_l0,h[0][:,self.width:])).T for m,h in zip(models,heads)]).detach())
        self.register_buffer("input_bias",torch.stack([torch.cat((m.gru.bias_ih_l0,h[1])) for m,h in zip(models,heads)]).detach().unsqueeze(1))
        self.register_buffer("layer_weight",torch.stack([m.gru.weight_ih_l1.T for m in models]).detach())
        self.register_buffer("layer_bias",torch.stack([m.gru.bias_ih_l1 for m in models]).detach().unsqueeze(1))
        self.register_buffer("recurrent_weight",torch.stack([getattr(m.gru,f"weight_hh_l{layer}").T for layer in (0,1) for m in models]).detach())
        self.register_buffer("recurrent_bias",torch.stack([getattr(m.gru,f"bias_hh_l{layer}") for layer in (0,1) for m in models]).detach().unsqueeze(1))
        self.register_buffer("norm_weight",torch.stack([m.layernorm.weight for m in models]).detach().unsqueeze(1))
        self.register_buffer("norm_bias",torch.stack([m.layernorm.bias for m in models]).detach().unsqueeze(1))
        self.register_buffer("head_weight",torch.stack([h[0][:,:self.width].T for h in heads]).detach())
        self.register_buffer("output_weight",torch.cat([h[2] for h in heads],dim=1).detach()/2)
        self.register_buffer("output_bias",torch.stack([m.head2.bias for m in models]).detach().mean(0))
        self.register_buffer("conditioning_weight",film.conditioning.weight.detach().clone())
        self.register_buffer("conditioning_bias",film.conditioning.bias.detach().clone())
        self.auxiliary_indices = film.auxiliary_indices
        if projection == "union":
            self.prepare_union_projection(models)

    def prepare_union_projection(self, models):
        """Project the shared feature prefix and model-specific tails together."""
        spans = [m.compute_features.spans for m in models]
        common = 0
        for a,b in zip(*spans):
            if a != b:
                break
            common += 1
        self.prefix = 112+common*len(self.features.indices)
        width = self.input_weight.shape[1]
        extra = width-self.prefix
        first = F.pad(self.input_weight[0].T,(0,extra))
        second = self.input_weight[1].T
        second = torch.cat((second[:,:self.prefix],torch.zeros_like(second[:,:extra]),second[:,self.prefix:]),dim=1)
        self.register_buffer("union_weight",torch.cat((first,second),dim=0))
        self.register_buffer("union_bias",self.input_bias.flatten())

    def input_projection(self, engineered):
        if self.projection == "union":
            union = torch.cat((engineered[0],engineered[1,:,self.prefix:]),dim=-1)
            return F.linear(union,self.union_weight,self.union_bias).reshape(2,1,-1)
        if self.projection in ("linear_input","linear_all"):
            return torch.stack([F.linear(engineered[i],self.input_weight[i].T,self.input_bias[i,0]) for i in range(2)])
        return torch.bmm(engineered,self.input_weight)+self.input_bias

    def project(self, values, weights, bias=None):
        if self.projection == "linear_all":
            return torch.stack([F.linear(values[i],weights[i].T,None if bias is None else bias[i,0])
                                for i in range(weights.shape[0])])
        result = torch.bmm(values,weights)
        return result if bias is None else result+bias

    def step(self, inputs, recurrent, hidden):
        reset, update = (inputs[...,:2*self.width]+recurrent[...,:2*self.width]).sigmoid().chunk(2,-1)
        candidate = (inputs[...,2*self.width:]+reset*recurrent[...,2*self.width:]).tanh()
        return candidate+update*(hidden-candidate)

    def forward(self, features, hidden, mean, variance, weight, squared):
        raw = (features-self.feature_mean)/self.feature_scale
        engineered, state = self.features(raw,AdjustedEWStatisticsState(mean,variance,weight,squared))
        inputs, skip = self.input_projection(engineered).split((3*self.width,self.head_width),-1)
        recurrent = self.project(hidden,self.recurrent_weight,self.recurrent_bias)
        first = self.step(inputs,recurrent[:2],hidden[:2])
        second_inputs = self.project(first,self.layer_weight,self.layer_bias)
        second = self.step(second_inputs,recurrent[2:],hidden[2:])
        normalized = F.layer_norm(second,(self.width,),eps=self.epsilon)*self.norm_weight+self.norm_bias
        scale, shift = F.linear(raw[...,list(self.auxiliary_indices)],self.conditioning_weight,self.conditioning_bias).chunk(2,-1)
        conditioned = torch.cat((normalized[:1],normalized[1:]*(1+scale)+shift),dim=0)
        head = F.gelu(self.project(conditioned,self.head_weight)+skip)
        prediction = F.linear(head.reshape(1,1,-1),self.output_weight,self.output_bias)
        return (prediction,torch.cat((first,second),dim=0),*state)
