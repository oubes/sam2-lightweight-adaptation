# Training record: reduction 16, after block, depth 1

This is the configuration and per-epoch training record of the reference run on the NVIDIA A100, trained on 2 December 2026.

| Setting | Value |
|---|---|
| GPU | NVIDIA A100 (Google Colab) |
| Batch size | 20 |
| Configured epochs | 40 |
| Epochs completed in the log | 9 |
| Evaluated checkpoint | `checkpoint_8.pt`, after 8 epochs and 2,072 steps |
| Time for the first 8 epochs | About 2 h 24 min |
| Encoder learning rate | 3e-6, with cosine decay to 3e-7 over 40 epochs |

The learning rate schedule covers 40 epochs, so training had reached 20% of the schedule at the evaluated checkpoint. The encoder learning rate was still about 2.74e-6. The depth-3 run recorded in `Training/Training_Sam2.ipynb` was configured for 8 epochs with batch size 12, so its learning rate decayed fully. Comparisons between this run and that one therefore also reflect different training settings.

- `config.yaml` is the configuration saved by the trainer.
- `train_stats.json` has one line per completed epoch with the training losses. `Trainer/epoch` starts at 0, so epoch 7 is the evaluated checkpoint.

The full log is not included because it contains Colab session details.
