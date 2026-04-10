import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


# Make imports work reliably when this file is run from the project root
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import Transformer
from tokenizer.bpe_tokenizer import BPETokenizer


# =========================
# CONFIG — change here only
# =========================
WEIGHTS_PATH = "model2.pt"
TOKENIZER_PATH = "tokenizer.json"
CONFIG_PATH = "model_config.json"

PROMPT = None                  # Example: "Once upon a time"
ASK_INPUT_IF_NONE = True       # If PROMPT is None, ask in terminal

MAX_NEW_TOKENS = 120
TEMPERATURE = 0.9              # Set 0.0 for greedy
TOP_K = 40
GREEDY = False                 # True = greedy decoding


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model(config: dict, device: torch.device) -> Transformer:
    model = Transformer(
        vocab_size=config["vocab_size"],
        d_model=config.get("d_model", 128),
        n_layers=config.get("n_layers", 4),
        n_heads=config.get("n_heads", 1),
        d_ff=config.get("d_ff", None),
        max_seq_len=config.get("max_seq_len", 512),
        dropout=config.get("dropout", 0.0),
    ).to(device)
    return model


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    min_topk = values[..., -1, None]
    filtered = logits.masked_fill(logits < min_topk, float("-inf"))
    return filtered


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    do_sample: bool = True,
) -> int:
    logits = logits.float()

    if temperature <= 0:
        return torch.argmax(logits, dim=-1).item()

    logits = logits / temperature
    logits = top_k_filter(logits, top_k)

    if not do_sample:
        return torch.argmax(logits, dim=-1).item()

    probs = F.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return next_id.item()


@torch.no_grad()
def generate(
    model: Transformer,
    tokenizer: BPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 40,
    do_sample: bool = True,
) -> str:
    model.eval()

    input_ids = tokenizer.encode(prompt)
    if len(input_ids) == 0:
        raise ValueError("Prompt became empty after tokenization.")

    max_seq_len = model.embeddings.pos_encode.pe.shape[1]
    generated = list(input_ids)

    for _ in range(max_new_tokens):
        context = generated[-max_seq_len:]
        x = torch.tensor([context], dtype=torch.long, device=device)

        logits = model(x)
        next_token_logits = logits[0, -1]

        next_id = sample_next_token(
            next_token_logits,
            temperature=temperature,
            top_k=top_k,
            do_sample=do_sample,
        )
        generated.append(next_id)

    return tokenizer.decode(generated)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = load_json(CONFIG_PATH)
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)

    model = build_model(config, device)
    state = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    print("Model loaded successfully.")
    print(f"Parameters: {model.count_parameters():,}")

    prompt = PROMPT
    if prompt is None and ASK_INPUT_IF_NONE:
        prompt = input("Enter prompt: ").strip()

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    output = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        do_sample=not GREEDY,
    )

    print("\n--- Generated Text ---\n")
    print(output)


if __name__ == "__main__":
    main()