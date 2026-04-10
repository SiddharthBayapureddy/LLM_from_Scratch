import torch
import torch.nn as nn
import math


# 1. Token Embeddings (Learnt during training)

# Unique tokenID --> embedding vector
# Embedding Matrix : size = vocab_size x d_model  (dimensions)

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        # Matrix of shape ==  [vocab_size, d_model]
        # Randomly initialized, updated during training by backpropagation
        self.embed = nn.Embedding(vocab_size, d_model)

    # Outputs the Embedding Vector based on the tokenID
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(token_ids)


# 1. Position Encodings - Sinusoidal 
# Fixed vectors, not learnt at training

class SinusoidalPositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_seq_len: int = 512):
        super().__init__()

        # PE Matrix: size --> [max_seq_len, d_model]
        pe = torch.zeros(max_seq_len, d_model)

        # Column vector of positions: [[0], [1], [2], ..., [max_seq_len-1]]
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        # shape: [max_seq_len, 1]

        # The denominator: 10000^(2i/d_model), one value per i
        # arange(0, d_model, 2) gives [0, 2, 4, ..., d_model-2] — the 2i values
        # Computed in log-space for numerical stability (avoids huge exponents)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        # shape: [d_model/2]

        # position * div_term broadcasts to [max_seq_len, d_model/2]
        # i.e. every (pos, i) combination gets computed in one shot
        pe[:, 0::2] = torch.sin(position * div_term)   # even dims ← sin
        pe[:, 1::2] = torch.cos(position * div_term)   # odd  dims ← cos

        # Add batch dimension: [1, max_seq_len, d_model]
        # So it broadcasts over any batch size
        pe = pe.unsqueeze(0)

        # register_buffer: part of the model's state (saved/loaded)
        # but NOT a trainable parameter — optimizer ignores it
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, d_model]
        # Slice PE to actual seq_len (sequence may be shorter than max_seq_len)
        # Then add — broadcasts across batch dimension automatically
        return x + self.pe[:, :x.size(1), :]


# 3. Embeddings 

# Embed = TokenEmbed + PE

class Embeddings(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_embed = TokenEmbedding(vocab_size, d_model)
        self.pos_encode  = SinusoidalPositionalEncoding(d_model, max_seq_len)
        self.scale       = math.sqrt(d_model)   # √d_model scaling factor

        # Dropout on the final embedding representation
        # Helps regularization during training
        self.dropout     = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Step 1: fetch token vectors, scale them down
        x = self.token_embed(token_ids) * self.scale
        # Step 2: add positional signal
        x = self.pos_encode(x)
        # Step 3: apply dropout to embeddings before transformer blocks
        x = self.dropout(x)
        # Output: [batch, seq_len, d_model] — ready for transformer
        return x



 # Test with random init vlaues
if __name__ == "__main__":

    VOCAB_SIZE = 2048
    D_MODEL    = 128
    BATCH      = 2
    SEQ_LEN    = 10

    # Default dropout is enabled; for deterministic testing you can set dropout=0.0
    embed = Embeddings(vocab_size=VOCAB_SIZE, d_model=D_MODEL, dropout=0.1)

    # Simulating tokenizer.encode() output
    dummy_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
    # shape: [2, 10]

    out = embed(dummy_ids)
    # shape: [2, 10, 128]

    print(f"Input shape  : {dummy_ids.shape}")        # [2, 10]
    print(f"Output shape : {out.shape}")              # [2, 10, 128]
    print(f"\nVector for batch=0, pos=0 (first 8 dims):")
    print(out[0, 0, :8])
    print(f"\nVector for batch=0, pos=1 (first 8 dims):")
    print(out[0, 1, :8])