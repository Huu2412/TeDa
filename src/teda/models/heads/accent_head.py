"""Accent head (E01): predicts the speaker's region (North / Central / South) from the encoder.

    12 block outputs --(per-layer LayerNorm, softmax-weighted sum)--> (B, T', D)
                     --(masked attentive pooling)------------------> (B, D)   [or mean+std: pooling="asp"]
                     --(LayerNorm, Linear, GELU, Dropout, Linear)--> 3 logits

Why a weighted sum over blocks: the last block is pulled towards phonetic content by the CTC loss, while
regional pronunciation cues are usually clearer in the middle blocks. The mixing weights are learned
(softmax over 12 numbers, initialised uniform), so after training they show WHICH blocks carry accent
information, which is itself a result worth reporting. layers="last" uses only the final output (ablation).

Training-time only: this module is not used at inference, so ASR cost is unchanged.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class AccentHead(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_classes: int = 3,
        layers: str = "weighted",
        pooling: str = "att",
        hidden: int = 256,
        dropout: float = 0.1,
        label_smoothing: float = 0.1,
        attn_dim: int = 128,
        conditioning: str = "none",
        cond_layers: Sequence[int] = (),
        film_input: str = "probs",
        film_max_scale: float = 0.2,
    ):
        super().__init__()
        if layers not in ("weighted", "last"):
            raise ValueError(f"accent.layers must be 'weighted' or 'last', got {layers!r}")
        if pooling not in ("att", "asp"):
            raise ValueError(f"accent.pooling must be 'att' or 'asp', got {pooling!r}")
        if conditioning not in ("none", "film"):
            raise ValueError(f"accent.conditioning must be 'none' or 'film', got {conditioning!r}")
        if film_input not in ("probs", "hidden"):
            raise ValueError(f"accent.film_input must be 'probs' or 'hidden', got {film_input!r}")
        if film_max_scale < 0.0:
            raise ValueError(f"accent.film_max_scale must be >= 0, got {film_max_scale!r}")
        self.layers, self.pooling, self.num_layers = layers, pooling, num_layers
        self.label_smoothing = float(label_smoothing)
        self.conditioning = conditioning
        self.cond_layers = tuple(int(i) for i in cond_layers) if conditioning == "film" else ()
        self.film_input = film_input
        self.film_max_scale = float(film_max_scale)
        if layers == "weighted":
            self.layer_logits = nn.Parameter(torch.zeros(num_layers))  # softmax(0,...,0) = uniform
        self.att = nn.Sequential(nn.Linear(dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        pooled = dim * (2 if pooling == "asp" else 1)
        self.mlp = nn.Sequential(
            nn.LayerNorm(pooled), nn.Linear(pooled, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes)
        )
        self.film: Optional[nn.ModuleDict] = None
        if conditioning == "film":
            if not self.cond_layers:
                raise ValueError("accent.cond_layers must be non-empty when accent.conditioning='film'")
            in_dim = num_classes if film_input == "probs" else hidden
            use_bias = film_input != "probs"  # probs sum to 1, so a bias is redundant with the per-region columns
            self.film = nn.ModuleDict()
            for k in self.cond_layers:
                lin = nn.Linear(in_dim, 2 * dim, bias=use_bias)
                nn.init.zeros_(lin.weight)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)  # zero-init: at step 0, h' = h * (1 + 0) + 0 = h
                self.film[str(k)] = lin
        self.register_buffer("class_weight", torch.ones(num_classes))

    # ----------------------------------------------------------------------------- setup
    def set_class_weights(self, counts: Sequence[int]) -> None:
        """Inverse-frequency weights from TRAIN counts, normalised to mean 1 (so the loss scale stays comparable)."""
        c = torch.tensor([max(int(x), 1) for x in counts], dtype=torch.float32)
        w = c.sum() / (len(c) * c)
        self.class_weight.copy_(w / w.mean())

    def layer_weights(self) -> Optional[torch.Tensor]:
        """Softmax mixing weights over the blocks (None for layers='last'); for logging / the report."""
        return torch.softmax(self.layer_logits.detach().float(), 0) if self.layers == "weighted" else None

    # --------------------------------------------------------------------------- forward
    def _mix(self, layer_outs: List[torch.Tensor], last: torch.Tensor) -> torch.Tensor:
        if self.layers == "last":
            return last.float()
        if len(layer_outs) != self.num_layers:
            raise RuntimeError(f"expected {self.num_layers} block outputs, captured {len(layer_outs)} "
                               "(is encoder_layerdrop > 0? the accent head needs every block to run)")
        w = torch.softmax(self.layer_logits.float(), 0)
        # Blocks have residual streams of different scale: normalise each before weighting, otherwise the
        # largest-scale block dominates the sum whatever the learned weights are.
        return sum(w[i] * F.layer_norm(h.float(), h.shape[-1:]) for i, h in enumerate(layer_outs))

    def extract(self, layer_outs: List[torch.Tensor], last: torch.Tensor, lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (cond_vec, logits (B, C)) from captured block outputs.
        cond_vec is softmax(logits) (B, C) when film_input='probs', or the hidden bottleneck (B, hidden) when 'hidden'."""
        x = self._mix(layer_outs, last)                                        # (B,T',D) fp32
        valid = torch.arange(x.size(1), device=x.device)[None, :] < lens[:, None]
        score = self.att(x).squeeze(-1).masked_fill(~valid, float("-inf"))
        a = torch.softmax(score, dim=-1).unsqueeze(-1)                        # (B,T',1), zero on padding
        mean = (a * x).sum(1)
        if self.pooling == "asp":
            std = ((a * (x - mean[:, None, :]) ** 2).sum(1)).clamp_min(1e-5).sqrt()
            mean = torch.cat([mean, std], dim=-1)
        d = self.mlp[:-1](mean)                                               # (B, hidden)
        logits = self.mlp[-1](d)                                              # (B, num_classes)
        cond_vec = torch.softmax(logits.float(), dim=-1) if self.film_input == "probs" else d
        return cond_vec, logits

    def forward(self, layer_outs: List[torch.Tensor], last: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """layer_outs: L x (B,T',D); last: final captured output (B,T',D); lens: valid frames (B,). -> logits (B,C)."""
        return self.extract(layer_outs, last, lens)[1]

    def modulate(
        self, h: torch.Tensor, cond_vec: torch.Tensor, valid_mask: torch.Tensor, layer_idx: int, scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Residual FiLM: h' = h * (1 + scale * gamma) + scale * beta on valid frames; padded frames stay untouched.
        When film_max_scale > 0, gamma and beta are bounded to [-film_max_scale, +film_max_scale] via tanh.
        Returns (h_cond, mean |scale * gamma|, mean |scale * beta|).
        """
        assert self.film is not None, "modulate() called on AccentHead with conditioning='none'"
        raw = self.film[str(layer_idx)](cond_vec.float())                      # (B, 2*D)
        if self.film_max_scale > 0.0:
            raw = self.film_max_scale * torch.tanh(raw)
        gamma, beta = raw.chunk(2, dim=-1)                                     # each (B, D)
        s = float(scale)
        g, b = (s * gamma).unsqueeze(1), (s * beta).unsqueeze(1)               # (B, 1, D)
        h_f = h.float()
        h_mod = h_f * (1.0 + g) + b
        mask = valid_mask.reshape(h.size(0), h.size(1), 1).bool()
        h_out = torch.where(mask, h_mod, h_f).to(h.dtype)
        return h_out, g.detach().abs().mean(), b.detach().abs().mean()

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), labels, weight=self.class_weight, label_smoothing=self.label_smoothing)
