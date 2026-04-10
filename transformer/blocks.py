import torch
import torch.nn as nn

from transformer.attention import SelfAttention

# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 1 — FEED FORWARD NETWORK (FFN)
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Simple 2-layer MLP applied independently to every token position.

    Why does this exist if we already have attention?
    Attention mixes information ACROSS tokens ("who talks to whom").
    FFN processes each token's vector INDEPENDENTLY ("think deeper about what you've learned").
    They do fundamentally different things.

    Architecture:
        Linear(d_model → d_ff)  → ReLU → Linear(d_ff → d_model)

    d_ff is typically 4 × d_model — the paper's choice.
    The expansion gives the model more representational capacity in the middle.

    Input  : [B, T, d_model]
    Output : [B, T, d_model]   ← same shape, richer representation
    """

    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()

        # Default expansion: 4× d_model, following the original paper
        d_ff = d_ff or 4 * d_model

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),   # expand
            nn.ReLU(),                  # non-linearity — introduces expressiveness
            nn.Dropout(dropout),        # Extra: regularisation inside FFN
            nn.Linear(d_ff, d_model),   # project back down
            nn.Dropout(dropout),        # Extra: regularisation on FFN output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        # nn.Linear operates on the last dim, so it automatically applies
        # the same MLP to every token position — no loop needed
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 2 — TRANSFORMER BLOCK
# Wraps: LayerNorm → Attention → Residual → LayerNorm → FFN → Residual
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One full transformer layer.

    Two sub-layers, each wrapped in:
        output = x + SubLayer(LayerNorm(x))    ← Pre-LN variant (more stable)

    Why Residual connections?
        Without them, gradients vanish in deep networks — earlier layers
        stop learning. Residuals give gradients a "highway" to flow back
        directly, bypassing the sub-layer. This lets you stack many layers.

        Intuitively: the sub-layer only needs to learn the *correction*
        (the residual), not the full transformation. Much easier to optimise.

    Why LayerNorm?
        Normalises each token's vector to zero mean, unit variance.
        Prevents activations from exploding or vanishing across layers.
        Applied BEFORE the sub-layer here (Pre-LN) — more stable than
        the original paper's Post-LN during training from scratch.

    Flow:
        x → LN → Attention → + x  (residual)
          → LN → FFN       → + x  (residual)
        → output
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 1,
        d_ff: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Import here to avoid circular imports when files are separate
        from transformer.attention import SelfAttention

        self.attention = SelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=True,
        )
        self.ffn       = FeedForward(d_model, d_ff, dropout=dropout)

        # One LayerNorm per sub-layer
        # normalized_shape=d_model means it normalises across the last dimension
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── Sub-layer 1: Self-Attention ───────────────────────────────────
        # Pre-LN: normalise FIRST, then apply sub-layer, then add residual
        x = x + self.attention(self.norm1(x))

        # ── Sub-layer 2: Feed Forward ─────────────────────────────────────
        x = x + self.ffn(self.norm2(x))

        return x   # [B, T, d_model]


# ─────────────────────────────────────────────────────────────────────────────
# SANITY TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from embeddings.embeddings import Embeddings

    VOCAB_SIZE = 2048
    D_MODEL    = 128
    BATCH      = 2
    SEQ_LEN    = 10

    embed = Embeddings(vocab_size=VOCAB_SIZE, d_model=D_MODEL)
    block = TransformerBlock(d_model=D_MODEL, n_heads=1, dropout=0.1)

    token_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

    x   = embed(token_ids)   # [2, 10, 128]
    out = block(x)           # [2, 10, 128]

    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {out.shape}")          # must stay [2, 10, 128]
    print(f"Shape preserved : {x.shape == out.shape}")
    print(f"\nSample input  [0,0,:6] : {x[0,0,:6].tolist()}")
    print(f"Sample output [0,0,:6] : {out[0,0,:6].tolist()}")