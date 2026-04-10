import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from embeddings.embeddings import Embeddings
from transformer.blocks import TransformerBlock


class Transformer(nn.Module):
    """
    Full Transformer Language Model.

    Stacks N TransformerBlocks on top of the embedding layer,
    then projects the final vectors to vocab_size logits.

    From logits → probabilities → predicted next token.

    Architecture:
        Embeddings
            ↓
        TransformerBlock × N
            ↓
        LayerNorm          ← final normalisation before the head
            ↓
        Linear(d_model → vocab_size)   ← the "LM Head"
            ↓
        logits [B, T, vocab_size]

    "Logits" = raw unnormalised scores, one per vocab token.
    Softmax converts them to probabilities during inference.
    During training we feed them directly into CrossEntropyLoss.
    """

    def __init__(
        self,
        vocab_size : int,
        d_model    : int = 128,
        n_layers   : int = 4,      # number of stacked TransformerBlocks
        n_heads    : int = 1,      # Extra: keep modular, single-head for now
        d_ff       : int = None,   # FFN inner dim, defaults to 4×d_model inside block
        max_seq_len: int = 512,
        dropout    : float = 0.1,  # Extra: shared dropout used across the model
    ):
        super().__init__()

        # ── 1. Embedding layer ────────────────────────────────────────────────
        self.embeddings = Embeddings(
            vocab_size  = vocab_size,
            d_model     = d_model,
            max_seq_len = max_seq_len,
            dropout     = dropout,
        )

        # ── 2. Stack of N transformer blocks ─────────────────────────────────
        # nn.ModuleList: like a Python list but PyTorch tracks all parameters
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # ── 3. Final LayerNorm ────────────────────────────────────────────────
        # Applied once after all blocks, before the LM head
        # Stabilises the vectors going into the final projection
        self.norm = nn.LayerNorm(d_model)

        # ── 4. LM Head ────────────────────────────────────────────────────────
        # Projects each token's d_model vector → vocab_size scores
        # The score for each vocab token = "how likely is this token next?"
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying — share the embedding matrix with the LM head
        # The intuition: the same token representations used at input
        # should mirror the output predictions — reduces parameters too
        # This is a standard trick used in GPT-2 and the original paper
        self.lm_head.weight = self.embeddings.token_embed.embed.weight

        # Initialise weights — small normal distribution
        # Prevents early training instability from large random activations
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids : [B, T]
        returns     [B, T, vocab_size]  ← logits
        """

        # ── Step 1: Embed tokens + positions ─────────────────────────────────
        x = self.embeddings(token_ids)      # [B, T, d_model]

        # ── Step 2: Pass through each transformer block ───────────────────────
        for block in self.blocks:
            x = block(x)                    # [B, T, d_model] throughout

        # ── Step 3: Final normalisation ───────────────────────────────────────
        x = self.norm(x)                    # [B, T, d_model]

        # ── Step 4: Project to vocab scores ──────────────────────────────────
        logits = self.lm_head(x)            # [B, T, vocab_size]

        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# SANITY TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    VOCAB_SIZE = 2048
    D_MODEL    = 128
    N_LAYERS   = 4
    BATCH      = 2
    SEQ_LEN    = 10

    model = Transformer(
        vocab_size = VOCAB_SIZE,
        d_model    = D_MODEL,
        n_layers   = N_LAYERS,
        n_heads    = 1,
        dropout    = 0.1,
    )

    token_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

    logits = model(token_ids)       # [2, 10, 2048]

    print(f"Input shape     : {token_ids.shape}")    # [2, 10]
    print(f"Logits shape    : {logits.shape}")       # [2, 10, 2048]
    print(f"Total params    : {model.count_parameters():,}")

    # Convert logits → probabilities for one token, just to verify
    probs = torch.softmax(logits[0, 0], dim=-1)      # [2048]
    print(f"\nProbs sum to 1  : {probs.sum().item():.6f}")
    print(f"Top predicted token ID : {probs.argmax().item()}")