# 05 - Training

This branch contains the training script of the English → Arabic Transformer. The code is in [train.py](train.py) and the operations are explained step by step, on toy tensors, in [notebooks/train.ipynb](notebooks/train.ipynb). It follows the same structure as the training script of the gpt-2 repo (`TRAIN_CFG`, `run_epoch`, `main`, checkpoints), adapted to an encoder-decoder.

It uses the data pipeline of [data_prep.py](data_prep.py) and the model of [model.py](model.py).

## What it does

For every batch `(src_input, src_mask, tgt_input, tgt_output, tgt_mask)` from the data loader:

```python
logits = model(src_input, src_mask, tgt_input, tgt_mask)   # (batch, Tt, tgt_vocab_size)
loss = F.cross_entropy(logits.flatten(0, 1), tgt_output.flatten(), ignore_index=IGNORE_INDEX)
```

then `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`. The optimizer is `AdamW` with a constant learning rate and no scheduler, like in gpt-2.

- **Teacher forcing.** The decoder does not generate during training: it receives the **true** Arabic sentence shifted right (`tgt_input`, starting with `<`) and predicts the next true token at every position (`tgt_output`, ending with `>`). All positions are predicted in a single pass, thanks to the causal mask. At inference there is no true sentence, so the model feeds on its own predictions (the next step).
- **Loss on the target side only.** The source is just an input. The padded target positions are `-100` (`IGNORE_INDEX`) and are skipped, so the loss is the mean over the real tokens. The `>` targets count: this is how the model learns to stop.
- **`run_epoch(model, loader, device, optimizer=None)`** trains when an optimizer is given and evaluates otherwise (`model.train()` / `model.eval()` for the dropout, `torch.set_grad_enabled(training)` for the gradients). It returns the mean loss.
- **Sanity check.** A model that knows nothing gives every token the same probability, so its loss is `ln(74) = 4.30`. The untrained model starts close to it (about 4.4), and the loss then goes down.

## Config

`cfg` is a copy of the model `CONFIG`, where anything can be overridden (`emb_dim`, `n_layers`, ...). The training settings are in `TRAIN_CFG`:

| key | value | |
|---|---|---|
| `data_path` | `data/translation.json` | the pairs |
| `batch_size` | 16 | |
| `epochs` | 30 | |
| `lr` | 1e-3 | constant |
| `weight_decay` | 0.01 | |
| `log_every` | 0 | steps; 0 = no step logging (only 11 steps per epoch) |
| `save_every` | 10 | epochs (a checkpoint is also saved after the last epoch) |
| `checkpoint_dir` | `checkpoints/` | already in `.gitignore` |

## Checkpoints

`checkpoints/epoch_010.pt`, `epoch_020.pt`, `epoch_030.pt`: a dictionary with

| key | |
|---|---|
| `model` | the weights (`state_dict`) |
| `optimizer` | the optimizer state, to resume training |
| `epoch`, `train_loss`, `val_loss` | |
| `cfg` | the model config, to rebuild the model: `Transformer(ckpt["cfg"])` then `load_state_dict(ckpt["model"])` |

## Run

```
python train.py
```

Prints the number of train / validation pairs, then one line per epoch with the train and validation losses (about a second per epoch on a CPU), and the path of each saved checkpoint.

## What to expect

The dataset is **tiny** (166 train pairs, 19 validation pairs), so the model memorizes the training set quickly: the train loss keeps going down while the validation loss stops improving around epoch 10 to 20 (about 2.4) and then rises again. Training for 100 epochs brings the train loss close to 0.1 but the validation loss back close to chance, which is why the default is 30 epochs. With so little data the translations are rough: after 30 epochs the model writes Arabic-looking words, some close to the target, but it is far from fluent. A bigger dataset is the way to improve this.
