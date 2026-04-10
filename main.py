import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── fix: correct import paths matching your file structure ──
from tokenizer.bpe_tokenizer import BPETokenizer
from model import Transformer


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

config = {
    "vocab_size"  : 2048,
    "d_model"     : 128,
    "n_layers"    : 4,
    "max_seq_len" : 128,
    "batch_size"  : 32,
    "epochs"      : 5,
    "lr"          : 3e-4,
    "device"      : "cuda" if torch.cuda.is_available() else "cpu",
}


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    """
    Carves a flat list of token IDs into (input, target) pairs.

    input  = tokens[i   : i+seq_len]
    target = tokens[i+1 : i+seq_len+1]   ← shifted by 1, next-token objective
    """

    def __init__(self, token_ids: list[int], seq_len: int):
        self.seq_len = seq_len
        self.data    = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        chunk  = self.data[idx : idx + self.seq_len + 1]
        return chunk[:-1], chunk[1:]   # input, target


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────────────────────────────────────

def train():

    device = config["device"]
    print(f"Training on : {device}")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    from datasets import load_dataset
    dataset = load_dataset("roneneldan/TinyStories", split="train[:5000]")
    corpus  = "\n".join(dataset["text"])
    print(f"Corpus : {len(corpus):,} chars")

    print("\nTraining tokenizer...")
    tokenizer = BPETokenizer(special_tokens=["<|endoftext|>"])
    tokenizer.train(corpus, vocab_size=config["vocab_size"])

    # ── Encode corpus ─────────────────────────────────────────────────────────
    print("\nEncoding corpus...")
    token_ids = tokenizer.encode(corpus)
    print(f"Tokens : {len(token_ids):,}")

    # ── Dataloader ────────────────────────────────────────────────────────────
    train_dataset = TokenDataset(token_ids, seq_len=config["max_seq_len"])
    train_loader  = DataLoader(
        train_dataset,
        batch_size = config["batch_size"],
        shuffle    = True,
    )
    print(f"Samples : {len(train_dataset):,} | Batches/epoch : {len(train_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = Transformer(
        vocab_size  = config["vocab_size"],
        d_model     = config["d_model"],
        n_layers    = config["n_layers"],
        max_seq_len = config["max_seq_len"],
    ).to(device)
    print(f"\nParameters : {model.count_parameters():,}")

    # ── Loss + Optimiser ──────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])

    # ── Loop ──────────────────────────────────────────────────────────────────
    print("\nStarting training...\n")

    for epoch in range(config["epochs"]):

        model.train()
        total_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):

            inputs  = inputs.to(device)    # [B, T]
            targets = targets.to(device)   # [B, T]

            # Forward
            logits = model(inputs)         # [B, T, vocab_size]
            B, T, V = logits.shape

            # Loss — flatten batch+time into one dim
            loss = criterion(
                logits.view(B * T, V),
                targets.view(B * T),
            )

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                avg = total_loss / (batch_idx + 1)
                print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {avg:.4f}")

        print(f"\n── Epoch {epoch+1} done | Loss: {total_loss/len(train_loader):.4f} ──\n")

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), "model.pt")
    tokenizer.save("tokenizer.json")
    print("Saved → model.pt, tokenizer.json")

    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def generate(model, tokenizer, prompt: str, max_new_tokens: int = 50):
    """
    Greedy decoding — always picks the highest probability next token.
    """

    model.eval()
    device = next(model.parameters()).device

    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    print(f"\nPrompt : {prompt}")
    print("Output : ", end="", flush=True)

    with torch.no_grad():
        for _ in range(max_new_tokens):

            # Crop to max_seq_len if needed
            ids_in = ids[:, -config["max_seq_len"]:]

            logits  = model(ids_in)                             # [1, T, vocab_size]
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]

            ids = torch.cat([ids, next_id], dim=1)

            print(tokenizer.decode([next_id.item()]), end="", flush=True)

            # Stop at <|endoftext|>
            if next_id.item() == tokenizer.bytes_to_id.get("<|endoftext|>".encode()):
                break

    print()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model, tokenizer = train()
    generate(model, tokenizer, prompt="Once upon a time")