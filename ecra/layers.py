import math

import torch
import torch.nn as nn


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        inter = self.dropout_1(gelu(self.w_1(self.layer_norm(x))))
        return self.dropout_2(self.w_2(inter)) + x


class MultiHeadedAttention(nn.Module):
    def __init__(self, head_count, model_dim, dropout):
        super().__init__()
        assert model_dim % head_count == 0
        self.head_count = head_count
        self.dim_per_head = model_dim // head_count
        self.linear_k = nn.Linear(model_dim, model_dim)
        self.linear_v = nn.Linear(model_dim, model_dim)
        self.linear_q = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(model_dim, model_dim)

    def split_heads(self, x):
        return x.view(x.size(0), -1, self.head_count, self.dim_per_head).transpose(1, 2)

    def forward(self, key, value, query, blocked):
        batch_size = key.size(0)
        key = self.split_heads(self.linear_k(key))
        value = self.split_heads(self.linear_v(value))
        query = self.split_heads(self.linear_q(query)) / math.sqrt(self.dim_per_head)
        scores = torch.matmul(query, key.transpose(2, 3))
        scores = scores.masked_fill(blocked.unsqueeze(1).expand_as(scores), -1e10)
        attention = self.dropout(torch.softmax(scores, dim=-1))
        context = (
            torch.matmul(attention, value)
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.head_count * self.dim_per_head)
        )
        return self.linear(context)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.attention = MultiHeadedAttention(heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, index, source, target, blocked):
        intra = source is target
        target = self.layer_norm(target) if index else target
        source = target if intra else source
        context = self.attention(source, source, target, blocked)
        return self.feed_forward(self.dropout(context) + target)


class CausalBranch(nn.Module):
    def __init__(self, d_model, heads, d_ff, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            TransformerEncoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)
        )

    def forward(self, target, source, blocked):
        intra = target is source
        for index, layer in enumerate(self.layers):
            target = layer(index, target if intra else source, target, blocked)
        return target
