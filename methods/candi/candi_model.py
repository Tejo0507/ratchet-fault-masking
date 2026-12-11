# Vendored from external/CANDI/TSB-AD/TSB_AD/models/CANDI.py (TemporalEmbedding,
# SANA, MLP, MLPEncoder, MLPDecoder) and external/CANDI/TSB-AD/TSB_AD/layers/
# {Transformer_EncDec.py: EncoderLayer, Encoder; SelfAttention_Family.py:
# FullAttention, AttentionLayer}.
# CANDI: Copyright (c) 2026 HyunGi Kim, "Modified MIT License (Non-Commercial with
# Permission)", see LICENSE_CANDI in this folder (academic use only; commercial use
# needs written permission). TSB-AD layers: Apache-2.0.
#
# Changes vs the source (no change to the maths):
#  * layers inlined; unused branches (masking, conv_layers, tau/delta args) removed;
#  * SANA default size is a constructor argument (we pass d_model=d_ff=128, 6 GB GPU);
#  * output_attention=False (attention maps are never used; saves memory);
#  * SANA's per-variable ModuleLists vectorised (grouped conv / einsum), same maths;
#    TemporalEmbedding class therefore folded into SANA.
from __future__ import annotations

import copy
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


class FullAttention(nn.Module):
    def __init__(self, scale=None, attention_dropout=0.0):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        scale = self.scale or 1.0 / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,bshd->blhd", A, values).contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        dk = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, dk * n_heads)
        self.key_projection = nn.Linear(d_model, dk * n_heads)
        self.value_projection = nn.Linear(d_model, dk * n_heads)
        self.out_projection = nn.Linear(dk * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, q, k, v):
        B, L, _ = q.shape
        S = k.shape[1]
        H = self.n_heads
        out = self.inner_attention(self.query_projection(q).view(B, L, H, -1),
                                   self.key_projection(k).view(B, S, H, -1),
                                   self.value_projection(v).view(B, S, H, -1))
        return self.out_projection(out.view(B, L, -1))


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        x = x + self.dropout(self.attention(x, x, x))
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x):
        for layer in self.attn_layers:
            x = layer(x)
        return self.norm(x) if self.norm is not None else x


class SANA(nn.Module):

    def __init__(self, win_size, n_var, gating_init, d_model=512, d_ff=512, n_heads=8,
                 e_layers=1, dropout=0.0, activation="gelu"):
        super().__init__()
        self.N, self.D = n_var, d_model
        self.gating = nn.Parameter(gating_init * torch.ones(n_var))
        self.temporal_embedding = nn.Conv1d(n_var, n_var * d_model, kernel_size=3, padding=1, groups=n_var)
        self.encoder = Encoder(
            [EncoderLayer(AttentionLayer(FullAttention(attention_dropout=dropout), d_model, n_heads),
                          d_model, d_ff, dropout=dropout, activation=activation)
             for _ in range(e_layers)],
            norm_layer=nn.LayerNorm(d_model))
        b = 1.0 / sqrt(d_model)
        self.proj_w = nn.Parameter(torch.empty(n_var, d_model, win_size).uniform_(-b, b))
        self.proj_b = nn.Parameter(torch.empty(n_var, win_size).uniform_(-b, b))

    def forward(self, x):
        B = x.shape[0]
        x = x.permute(0, 2, 1)
        enc = F.relu(self.temporal_embedding(x)).view(B, self.N, self.D, -1).mean(dim=3)
        enc = self.encoder(enc)
        dec = torch.einsum("bnd,ndl->bnl", enc, self.proj_w) + self.proj_b
        return dec.permute(0, 2, 1) * torch.tanh(self.gating)


class MLPEncoder(nn.Module):
    def __init__(self, input_size, latent):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_size, input_size // 2), nn.ReLU(),
                                 nn.Linear(input_size // 2, input_size // 4), nn.ReLU(),
                                 nn.Linear(input_size // 4, latent), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(self, input_size, latent):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, input_size // 4), nn.ReLU(),
                                 nn.Linear(input_size // 4, input_size // 2), nn.ReLU(),
                                 nn.Linear(input_size // 2, input_size))

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):

    def __init__(self, seq_len, num_channels, latent_space_size):
        super().__init__()
        self.L, self.C = seq_len, num_channels
        self.encoder = MLPEncoder(seq_len * num_channels, latent_space_size)
        self.decoder = MLPDecoder(seq_len * num_channels, latent_space_size)

    def forward(self, X):
        B, L, C = X.shape
        if hasattr(self, "sana_in") and hasattr(self, "sana_out"):
            xn = X + self.sana_in(X)
            r = self.decoder(self.encoder(xn.reshape(B, L * C))).reshape(B, L, C)
            return r - self.sana_out(r)
        return self.decoder(self.encoder(X.reshape(B, L * C))).reshape(B, L, C)

    @torch.no_grad()
    def get_representations(self, X):
        B, L, C = X.shape
        was = copy.deepcopy(self.training)
        self.eval()
        if hasattr(self, "sana_in"):
            X = X + self.sana_in(X)
        z = F.normalize(self.encoder(X.reshape(B, L * C)), p=2, dim=1)
        self.train(was)
        return z

    @torch.no_grad()
    def get_anomaly_scores(self, X):
        was = copy.deepcopy(self.training)
        self.eval()
        loss = F.mse_loss(self.forward(X), X, reduction="none")
        self.train(was)
        return loss.mean(dim=(1, 2))
