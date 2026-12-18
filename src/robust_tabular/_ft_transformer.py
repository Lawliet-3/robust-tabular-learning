from __future__ import annotations

import torch
from torch import nn


class FTTransformerNet(nn.Module):
    """Feature Tokenizer + Transformer encoder for numerical and categorical features."""

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_token: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.n_num_features = n_num_features
        if n_num_features > 0:
            self.num_weight = nn.Parameter(torch.empty(n_num_features, d_token))
            self.num_bias = nn.Parameter(torch.empty(n_num_features, d_token))
            nn.init.xavier_uniform_(self.num_weight)
            nn.init.normal_(self.num_bias, std=0.01)
        else:
            self.register_parameter("num_weight", None)
            self.register_parameter("num_bias", None)

        if cat_cardinalities:
            self.cat_embeddings = nn.ModuleList(
                [nn.Embedding(card, d_token) for card in cat_cardinalities]
            )
            for embedding in self.cat_embeddings:
                nn.init.normal_(embedding.weight, std=0.02)
            self.cat_bias = nn.Parameter(torch.zeros(len(cat_cardinalities), d_token))
        else:
            self.cat_embeddings = nn.ModuleList()
            self.register_parameter("cat_bias", None)

        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = [self.cls.expand(features.shape[0], -1, -1)]
        if self.n_num_features > 0:
            x_num = features[:, : self.n_num_features]
            parts.append(x_num.unsqueeze(-1) * self.num_weight + self.num_bias)
        if self.cat_embeddings:
            x_cat = features[:, self.n_num_features :]
            cat_tokens: list[torch.Tensor] = []
            for j, embedding in enumerate(self.cat_embeddings):
                raw_col = x_cat[:, j]
                valid = torch.isfinite(raw_col)
                codes = torch.where(
                    valid,
                    torch.round(torch.nan_to_num(raw_col, nan=-1.0)).long() + 1,
                    torch.zeros_like(raw_col, dtype=torch.long),
                )
                out_of_range = (codes < 0) | (codes >= embedding.num_embeddings)
                codes = torch.where(out_of_range, torch.zeros_like(codes), codes)
                cat_tokens.append(embedding(codes) + self.cat_bias[j])
            parts.append(torch.stack(cat_tokens, dim=1))
        encoded = self.encoder(torch.cat(parts, dim=1))
        return self.head(self.norm(encoded[:, 0]))
