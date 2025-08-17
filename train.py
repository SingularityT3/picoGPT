import os
import random
import json

import torch
from torch import nn
from torchinfo import summary
import model

import tqdm
import matplotlib.pyplot as plt
import numpy as np

DISP_INTERVAL = 500

class Trainer:
    def __init__(self, model: nn.Module, train_data: torch.Tensor, validation_data: torch.Tensor) -> None:
        self.model = model
        self.train_data = train_data
        self.validation_data = validation_data
        self.device = next(self.model.parameters()).device

        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.00005)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=0, min_lr=5e-5)
        self.scaler = torch.amp.grad_scaler.GradScaler(str(self.device))

        self.iters = 0
        self.train_loss_history = []
        self.test_loss_history = []

    def save(self, path: str) -> None:
        if not os.path.exists(path):
            os.mkdir(path)
        torch.save(self.model.state_dict(), os.path.join(path, f"model_{self.iters}.pth"))
        torch.save(self.model.state_dict(), os.path.join(path, f"model.pth"))
        with open(os.path.join(path, "model_stats.json"), "w") as f:
            json.dump(
                {
                    "iters": self.iters,
                    "train_loss_hist": self.train_loss_history,
                    "test_loss_hist": self.test_loss_history
                },
                f
            )

    def load(self, path: str, iters: int | None = None) -> None:
        model_file = "model.pth" if iters is None else f"model_{iters}.pth"

        self.model.load_state_dict(torch.load(os.path.join(path, model_file), map_location=self.device))
        with open(os.path.join(path, "model_stats.json"), "r") as f:
            stats = json.load(f)
            self.iters = stats["iters"]
            self.train_loss_history = stats["train_loss_hist"]
            self.test_loss_history = stats["test_loss_hist"]

    def test(self, context: int, batch_size: int) -> float:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        iter_step = context * batch_size
        num_iters = (len(self.validation_data) + iter_step - 1) // iter_step
        last_idx = batch_size * (len(self.validation_data) // batch_size)

        with torch.no_grad():
            for i in range(num_iters):
                seq = self.validation_data[(i * iter_step):min((i + 1) * iter_step, last_idx)].reshape(batch_size, -1).to(self.device)

                with torch.autocast(str(self.device)):
                    logits = self.model(seq[:, :-1])
                    loss = self.loss_fn(logits.reshape(-1, vocab_len), seq[:, 1:].reshape(-1))
                
                tokens_in_batch = seq.numel() - batch_size
                total_loss += loss.item() * tokens_in_batch
                total_tokens += tokens_in_batch
        
        return total_loss / total_tokens


    def train(self, iters: int, batch_size: int, accum_steps: int, min_ctx: int, max_ctx: int):
        last_idx = len(self.train_data) - max_ctx - 2

        self.model.train()
        cum_loss = 0.0
        self.optimizer.zero_grad()

        disp_interval = DISP_INTERVAL * accum_steps
        pbar = tqdm.trange(1, iters * accum_steps + 1)
        for i in pbar:
            context = random.randint(min_ctx, max_ctx)
            idx = torch.randint(0, last_idx, (batch_size,), device=self.device)
            seq = torch.stack([self.train_data[x:x+context+1] for x in idx]).to(self.device)
            
            with torch.autocast(str(self.device)):
                logits = self.model(seq[:, :-1])
                loss = self.loss_fn(logits.reshape(-1, vocab_len), seq[:, 1:].reshape(-1))
                scaled_loss = loss / accum_steps

            self.scaler.scale(scaled_loss).backward()
            cum_loss += loss.item()

            if i % accum_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.iters += 1

            if i % disp_interval == 0:
                test_loss = self.test(max_ctx, batch_size)
                self.test_loss_history.append(test_loss)
                self.model.train()

                train_loss = cum_loss / disp_interval
                self.train_loss_history.append(train_loss)

                pbar.write(f"Iteration {self.iters} - Train Loss: {train_loss:.4f} - Validation Loss: {test_loss:.4f}")
                self.scheduler.step(test_loss)
                cum_loss = 0.0

    def plot_loss(self, out_path: str) -> None:
        x = list(range(DISP_INTERVAL, self.iters + 1, DISP_INTERVAL))
        plt.plot(x, self.train_loss_history, label="Train")
        plt.plot(x, self.test_loss_history, label="Test")

        plt.title("Loss History")
        plt.xlabel("Iterations")
        plt.ylabel("Loss")
        plt.legend()

        plt.savefig(os.path.join(out_path, "loss_history.png"), dpi=250)


def load_data(path: str) -> str:
    with open(path, "r") as f:
        data = f.read()
    return data


TOKENIZER_PATH = "tokenizer/tok4k.model"
DATASET_TRAIN_PATH = "dataset/tiny_stories/TinyStoriesV2-GPT4-train.bin"
DATASET_VALIDATION_PATH = "dataset/tiny_stories/TinyStoriesV2-GPT4-valid.bin"
MODEL_PATH = "models/tiny_stories"


if __name__ == "__main__":
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
    print("Using device:", device)

    print("Loading tokenizer")
    tokenizer, vocab_len = model.load_tokenizer(TOKENIZER_PATH)

    print("Loading training dataset")
    train_data = np.fromfile(DATASET_TRAIN_PATH, dtype=np.int32)
    train_data = torch.from_numpy(train_data).long()
    print(f"Loaded {len(train_data)} tokens")

    print("Loading validation dataset")
    validation_data = np.fromfile(DATASET_VALIDATION_PATH, dtype=np.int32)
    validation_data = torch.from_numpy(validation_data).long()
    print(f"Loaded {len(validation_data)} tokens")

    pico_gpt = model.PicoGPT(
        tokenizer=tokenizer,
        vocab_size=vocab_len,
        d_model=512,
        d_ff=2048,
        n_heads=8,
        num_blocks=8,
        max_len=600
    ).to(device)
    print("\nModel Summary")
    summary(pico_gpt)
    print()

    trainer = Trainer(pico_gpt, train_data, validation_data)

    if os.path.exists(MODEL_PATH):
        trainer.load(MODEL_PATH)
        print("Loaded existing model")

    print("Starting training")
    for _ in range(13):
        trainer.train(1000, 16, 4, 150, 600)
        trainer.save(MODEL_PATH)

    trainer.plot_loss(MODEL_PATH)
