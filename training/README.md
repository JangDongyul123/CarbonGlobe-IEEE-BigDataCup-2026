# Training records

These files link the archived DNN and CatBoost training runs to the four checkpoints in `assets/`. The historical source, configuration, and log files retain their original bytes. Their archive locations and hashes are listed in [SOURCES_SHA256.json](SOURCES_SHA256.json).

## Check the records

From the repository root:

```bash
python verify_package.py
python training/verify_lineage.py
```

The second command checks source hashes, training histories, checkpoint-selection records, and the hashes of the released checkpoints. The local audit also loaded the DNN weights into the original network definition, checked the CatBoost tree counts and parameters, and compared the archived split arrays with the released split. Its results are in [lineage_verification.json](lineage_verification.json).

## Selected checkpoints

| Model | Training history | Selected checkpoint | Released file |
| --- | --- | --- | --- |
| Swish DNN, coordinates | 201 epochs | Epoch 101 | `assets/coordinates.pt` |
| Swish DNN, coordinate-free | 201 epochs | Epoch 101 | `assets/control.pt` |
| CatBoost Height | 5,000 iterations | 5,000 trees | `assets/cat_height.cbm` |
| CatBoost AGB | 5,000 iterations | 4,996 trees | `assets/cat_agb.cbm` |

Both DNN runs stopped after 100 epochs without a new validation minimum. The selected `best.pt` and exported `weights.pt` in the archive are byte-for-byte identical to the corresponding released checkpoint. The last-epoch DNN weights are different and were not substituted for the selected weights.

## DNN

- Source and configuration: [dnn/source](dnn/source).
- Training preparation record: [dnn/records/prepared.json](dnn/records/prepared.json). Its six source/configuration hashes match the files here.
- Coordinate route: [dnn/records/swish_coordinates](dnn/records/swish_coordinates).
- Coordinate-free route: [dnn/records/swish_control](dnn/records/swish_control).

The network has 294 inputs, hidden widths 256/128/64, SiLU activations, and two outputs. Both routes use 116,802 parameters and seed 20261102. AdamW uses an initial learning rate of 0.001 and weight decay of 0.0001. `ReduceLROnPlateau` monitors validation loss.

The loss is the mean squared error over the two normalized target changes. Height and AGB are divided by 10.90645 and 3.39567, respectively. Hard2 is applied to two input features during the official inference pipeline; it is not a training loss term.

The original experiment also ran CNN arms. Those branches remain in the hashed source snapshot, while the records released here cover the two official Swish checkpoints. `result.json` also records disagreement with an earlier submission's predictions. Those entries are not errors against SSP target labels.

## CatBoost

- Training source: [catboost/source/catboost_co2_replacement.py](catboost/source/catboost_co2_replacement.py).
- Feature-construction dependency: [catboost/source/run_ablation.py](catboost/source/run_ablation.py).
- Training contract: [catboost/records/CONTRACT.json](catboost/records/CONTRACT.json).
- Height parameters, results, and logs: [catboost/records/height](catboost/records/height).
- AGB parameters, results, and logs: [catboost/records/agb](catboost/records/agb).

Both stages used GPU training, depth 8, learning rate 0.05, seed 20261105, and `RMSE` loss on normalized target changes. Each stage completed 5,000 iterations before the best validation iteration was selected. The selected Height model takes 293 features; the AGB model takes 294, including Height.

AGB training and validation checkpoint selection used true Height. The final cascade uses predicted Height. The stage-selection residual errors in these logs therefore differ from the final cascade's development errors in the main README.

The trainer, feature dependency, selected checkpoints, parameters, and histories match entries in the [archived package checksum file](catboost/records/archived_package_sha256.json). The contract's `source_code_sha256` refers to `run_ablation.py`, the feature dependency. The archived package lists the CatBoost trainer's hash separately. Checks here cover the official `CUM_ABOVE_YEAR1` arm; other experiment arms listed in that historical checksum file are outside this release.

## Running the historical sources

The original scripts use Linux `/workspace/...` paths and depend on their prepared caches and experiment files. They are preserved here as training records, not as a portable training command. Review them in a separate working copy before adapting paths or starting a new run. Original competition arrays, prepared training caches, optimizer checkpoints, earlier reference submissions, and unrelated experiments are not included in this directory.

For the tested raw-input-to-submission command, use the root [reproduce.py](../reproduce.py) and the main [README](../README.md).

This audit did not retrain either model. A same-seed DNN initialization check in the current Windows/CPU environment did not match the archived initialization fingerprint; the reason was not established. The selected checkpoint files, source hashes, histories, and selection records passed the checks described above. Identical weights from a new training run have not been demonstrated.
