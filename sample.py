import torch
from model import PicoGPT, load_tokenizer
import os

TOKENIZER_PATH = "tokenizer/tok4k.model"
MODEL_PATH = "models/tiny_stories/model.pth"

if not os.path.exists(TOKENIZER_PATH):
    print(f"`{TOKENIZER_PATH}` does not exist")
    exit(1)

if not os.path.exists(MODEL_PATH):
    print(f"`{MODEL_PATH}` does not exist")
    exit(1)

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
print(f"Using device: {device}")

tokenizer, vocab_len = load_tokenizer(TOKENIZER_PATH)

model = PicoGPT(
    tokenizer=tokenizer,
    vocab_size=vocab_len,
    d_model=512,
    d_ff=2048,
    n_heads=8,
    num_blocks=4,
    max_len=400
).to(device)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

prompt = input("Enter a prompt: ")
max_tokens = input("Max tokens to sample[250]: ")
try:
    max_tokens = int(max_tokens)
except ValueError:
    max_tokens = 250

model.sample(max_tokens, prompt)
