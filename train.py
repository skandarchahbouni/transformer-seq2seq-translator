from pathlib import Path

import torch
import torch.nn.functional as F

from data_prep import IGNORE_INDEX, ROOT, get_dataloaders
from model import CONFIG, Transformer
from tokenizer import EnglishTokenizer, ArabicTokenizer

# Override whatever you need from the default model config
cfg = {
    **CONFIG,
    # "emb_dim": 128,
    # "n_layers": 4,
}

TRAIN_CFG = {
    "data_path": str(ROOT / "data" / "translation.json"),
    "batch_size": 16,
    "epochs": 30,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "log_every": 0,  # steps (0 = no step logging: there are only ~10 steps per epoch)
    "save_every": 10,  # epochs
    "checkpoint_dir": str(ROOT / "checkpoints"),  # already in .gitignore
}


def run_epoch(model, loader, device, optimizer=None, log_every=0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            src_input, src_mask, tgt_input, tgt_output, tgt_mask = (t.to(device) for t in batch)
            # teacher forcing: the decoder receives the TRUE target shifted right (tgt_input), not its own predictions
            logits = model(src_input, src_mask, tgt_input, tgt_mask)  # (batch, Tt, tgt_vocab_size)
            # padded targets are IGNORE_INDEX: skipped by the loss (mean over real tokens only)
            loss = F.cross_entropy(logits.flatten(0, 1), tgt_output.flatten(), ignore_index=IGNORE_INDEX)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if log_every and step % log_every == 0:
                    print(f"  step {step}/{len(loader)} | loss {loss.item():.4f}")

            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    src_tokenizer, tgt_tokenizer = EnglishTokenizer(), ArabicTokenizer()
    # keep the model in sync with the tokenizers actually used
    assert cfg["src_vocab_size"] == src_tokenizer.vocab_size and cfg["tgt_vocab_size"] == tgt_tokenizer.vocab_size

    train_loader, val_loader = get_dataloaders(
        TRAIN_CFG["data_path"],
        src_tokenizer,
        tgt_tokenizer,
        src_context_length=cfg["src_context_length"],
        tgt_context_length=cfg["tgt_context_length"],
        batch_size=TRAIN_CFG["batch_size"],
    )
    print(f"train pairs: {len(train_loader.dataset)} | val pairs: {len(val_loader.dataset)}")

    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])

    ckpt_dir = Path(TRAIN_CFG["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer, TRAIN_CFG["log_every"])
        val_loss = run_epoch(model, val_loader, device)
        print(f"epoch {epoch}/{TRAIN_CFG['epochs']} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        # Save every `save_every` epochs, and always after the last one
        if epoch % TRAIN_CFG["save_every"] == 0 or epoch == TRAIN_CFG["epochs"]:
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "cfg": cfg,
            }
            path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            torch.save(checkpoint, path)
            print("  saved to", path)


if __name__ == "__main__":
    main()
