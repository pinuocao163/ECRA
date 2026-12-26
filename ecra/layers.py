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


def causal_speaker_relations(speakers, mask):
    """Compute strictly causal same-speaker and addressee indices per dialogue turn.

    For each valid turn t:
      - prev_same[b, t]: most recent j < t with speaker[b, j] == speaker[b, t] (or t if none).
      - has_prev_same[b, t]: whether such a j < t exists.
      - addressee_idx[b, t]: most recent j < t with speaker[b, j] != speaker[b, t] (or t if none).
    """
    bsz, length = speakers.shape
    device = speakers.device
    idx_grid = torch.arange(length, device=device).view(1, 1, length)
    past = torch.ones(length, length, dtype=torch.bool, device=device).tril(-1).unsqueeze(0)
    valid_src = mask.unsqueeze(1)
    same_spk = speakers.unsqueeze(2).eq(speakers.unsqueeze(1))

    same_past = past & valid_src & same_spk
    has_prev_same = same_past.any(dim=-1) & mask
    prev_same_scores = torch.where(same_past, idx_grid, torch.full_like(idx_grid, -1))
    prev_same = prev_same_scores.max(dim=-1).values
    self_idx = torch.arange(length, device=device).unsqueeze(0).expand(bsz, length)
    prev_same = torch.where(has_prev_same, prev_same, self_idx)

    diff_past = past & valid_src & (~same_spk)
    has_addr = diff_past.any(dim=-1) & mask
    addr_scores = torch.where(diff_past, idx_grid, torch.full_like(idx_grid, -1))
    addr_idx = addr_scores.max(dim=-1).values
    addr_idx = torch.where(has_addr, addr_idx, self_idx)
    return prev_same, has_prev_same, addr_idx


class CausalPersonaRefinement(nn.Module):
    """Causal persona-infused speaker-addressee refinement for PCGNet."""

    def __init__(self, hidden, num_speakers, dropout):
        super().__init__()
        self.persona = nn.Embedding(num_speakers + 1, hidden, padding_idx=num_speakers)
        self.gate = nn.Linear(4 * hidden, hidden)
        self.update = nn.Linear(3 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, speakers, mask, addr_idx):
        bsz, length, hidden = states.shape
        device = states.device
        p_spk = self.persona(speakers)
        addr_speakers = speakers.gather(1, addr_idx)
        p_addr = self.persona(addr_speakers)

        past = torch.ones(length, length, dtype=torch.bool, device=device).tril(-1).unsqueeze(0)
        same_past = past & mask.unsqueeze(1) & speakers.unsqueeze(2).eq(speakers.unsqueeze(1))
        counts = same_past.float().sum(dim=-1, keepdim=True)
        weights = same_past.float() / counts.clamp(min=1.0)
        hist = torch.matmul(weights, states)
        hist = torch.where(counts > 0, hist, states)

        ctx = torch.cat([p_spk, p_addr, hist], dim=-1)
        gate = torch.sigmoid(self.gate(torch.cat([states, ctx], dim=-1)))
        delta = torch.tanh(self.update(ctx))
        return self.norm(states + self.dropout(gate * delta))


class CausalRelationalGraphLayer(nn.Module):
    """Strictly causal multi-relational graph attention layer (self, same-speaker, inter-speaker)."""

    def __init__(self, hidden, dropout, window=8):
        super().__init__()
        self.window = window
        self.w_rel = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.attn_src = nn.Linear(hidden, 1, bias=False)
        self.attn_dst = nn.Linear(hidden, 1, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(3))
        self.norm = nn.LayerNorm(hidden, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, speakers, mask):
        bsz, length, hidden = h.shape
        device = h.device
        pos = torch.arange(length, device=device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        causal_win = (dist >= 0) & (dist <= self.window)
        valid_edge = causal_win.unsqueeze(0) & mask.unsqueeze(1) & mask.unsqueeze(2)

        eye = torch.eye(length, dtype=torch.bool, device=device).unsqueeze(0)
        same = speakers.unsqueeze(2).eq(speakers.unsqueeze(1))
        rel_masks = (
            valid_edge & eye,
            valid_edge & (~eye) & same,
            valid_edge & (~eye) & (~same),
        )

        # Pairwise attention logits over all causal edges, weighted per relation type
        q_score = self.attn_dst(h)
        k_score = self.attn_src(h).transpose(1, 2)
        base_logits = torch.nn.functional.leaky_relu(q_score + k_score, negative_slope=0.2)

        agg = torch.zeros_like(h)
        for r_idx, (r_mask, proj) in enumerate(zip(rel_masks, self.w_rel)):
            has_nbr = r_mask.any(dim=-1, keepdim=True)
            logits = (base_logits + self.rel_bias[r_idx]).masked_fill(~r_mask, -1e9)
            alpha = torch.softmax(logits, dim=-1)
            alpha = torch.where(has_nbr, alpha, torch.zeros_like(alpha))
            alpha = self.dropout(alpha)
            agg = agg + torch.matmul(alpha, proj(h))
        return self.norm(h + self.dropout(torch.relu(agg)))


class CausalCrossTaskGraph(nn.Module):
    """Causal cross-task graph coupling Emotion Recognition (ERC) and Emotion Shift Detection (ESD)."""

    def __init__(self, hidden, dropout, layers=2, window=8):
        super().__init__()
        self.shift_init = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden, eps=1e-6),
        )
        self.erc_layers = nn.ModuleList(
            [CausalRelationalGraphLayer(hidden, dropout, window=window) for _ in range(layers)]
        )
        self.esd_layers = nn.ModuleList(
            [CausalRelationalGraphLayer(hidden, dropout, window=window) for _ in range(layers)]
        )
        self.esd_to_erc = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.erc_to_esd = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.erc_norms = nn.ModuleList([nn.LayerNorm(hidden, eps=1e-6) for _ in range(layers)])
        self.esd_norms = nn.ModuleList([nn.LayerNorm(hidden, eps=1e-6) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_init, speakers, mask, prev_same):
        idx = prev_same.unsqueeze(-1).expand(-1, -1, h_init.size(-1))
        h_prev = h_init.gather(1, idx)
        h_esd = self.shift_init(torch.cat([h_init, h_init - h_prev, h_init * h_prev], dim=-1))
        h_erc = h_init
        for erc_g, esd_g, g_e2r, g_r2e, n_erc, n_esd in zip(
            self.erc_layers,
            self.esd_layers,
            self.esd_to_erc,
            self.erc_to_esd,
            self.erc_norms,
            self.esd_norms,
        ):
            erc_next = erc_g(h_erc, speakers, mask)
            esd_next = esd_g(h_esd, speakers, mask)
            gate_erc = torch.sigmoid(g_e2r(torch.cat([erc_next, esd_next], dim=-1)))
            gate_esd = torch.sigmoid(g_r2e(torch.cat([esd_next, erc_next], dim=-1)))
            h_erc = n_erc(erc_next + self.dropout(gate_erc * esd_next))
            h_esd = n_esd(esd_next + self.dropout(gate_esd * erc_next))
        return h_erc, h_esd
