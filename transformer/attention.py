import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelfAttention(nn.Module):
    """
    Single-head Scaled Dot-Product Self-Attention.

    For every token, computes how much it should attend to every other token,
    then produces a new contextualised vector as a weighted sum of all Values.

    Flow:
        input [B, T, d_model]
            → Q, K, V projections
            → attention scores = Q @ Kᵀ / √d_k
            → softmax → weights
            → weights @ V
        output [B, T, d_model]
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        # Three independent linear projections — no bias, following the paper
        # Each maps [d_model → d_model], i.e. d_k = d_model for single head
        self.W_q = nn.Linear(d_model, d_model, bias=False)  # Query projection
        self.W_k = nn.Linear(d_model, d_model, bias=False)  # Key projection
        self.W_v = nn.Linear(d_model, d_model, bias=False)  # Value projection

        # Output projection — applied after the weighted sum of Values
        # Gives the model an extra learned transformation before passing forward
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Scaling factor: 1 / √d_k — computed once, reused every forward pass
        self.scale = math.sqrt(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, T, d_model]   (B=batch, T=seq_len)
        returns [B, T, d_model]
        """

        # ── Step 1: Project input into Q, K, V ───────────────────────────────
        # Each is shape [B, T, d_model]
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # ── Step 2: Compute raw attention scores ─────────────────────────────
        # Q @ Kᵀ → [B, T, T]
        # Each entry [b, i, j] = how much token i attends to token j
        # K.transpose(-2, -1) swaps the last two dims: [B, T, d] → [B, d, T]
        scores = (Q @ K.transpose(-2, -1)) / self.scale
        # scores shape: [B, T, T]

        # ── Step 3: Softmax → attention weights ──────────────────────────────
        # dim=-1 means softmax over the KEY dimension (last dim)
        # Each row sums to 1: token i's attention distribution over all tokens
        weights = F.softmax(scores, dim=-1)
        # weights shape: [B, T, T]

        # ── Step 4: Weighted sum of Values ───────────────────────────────────
        # weights @ V → [B, T, T] @ [B, T, d_model] = [B, T, d_model]
        # Each token's new vector = weighted blend of all Value vectors
        out = weights @ V
        # out shape: [B, T, d_model]

        # ── Step 5: Output projection ─────────────────────────────────────────
        out = self.W_o(out)

        return out



# Quick Testing

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from embeddings.embeddings import Embeddings

    VOCAB_SIZE = 2048
    D_MODEL    = 128
    BATCH      = 2
    SEQ_LEN    = 10

    # ── Build embedding + attention layers ───────────────────────────────────
    embed     = Embeddings(vocab_size=VOCAB_SIZE, d_model=D_MODEL)
    attention = SelfAttention(d_model=D_MODEL)

    # ── Fake input — simulate tokenizer.encode() output ──────────────────────
    token_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

    # ── Forward pass ─────────────────────────────────────────────────────────
    embedded = embed(token_ids)       # [2, 10, 128]
    out      = attention(embedded)    # [2, 10, 128]

    print(f"Token IDs shape  : {token_ids.shape}")   # [2, 10]
    print(f"Embedded shape   : {embedded.shape}")    # [2, 10, 128]
    print(f"Attention output : {out.shape}")         # [2, 10, 128]

    # Spot check — vectors before and after should differ (context has been mixed in)
    print(f"\nEmbedded[0, 0, :6] : {embedded[0, 0, :6].tolist()}")
    print(f"Attended[0, 0, :6] : {out[0, 0, :6].tolist()}")
    print(f"Vectors changed    : {not torch.allclose(embedded, out)}")