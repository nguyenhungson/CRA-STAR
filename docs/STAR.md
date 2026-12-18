# Reproducing CRA on STAR

## Data

Download [02_STAR_data](https://drive.google.com/drive/folders/1e6tqmElObS9Jun4thgzMA5XVTWYTaNEI) and preserve its subdirectories. Access to Drive is managed separately from GitHub. The package provides cached CLIP-L features, causal features, annotations and test metadata. The replay can use these files directly without decoding MP4s. Only load trusted causal features because the historical code uses PyTorch object deserialization.

| Split | Questions | Use |
| --- | ---: | --- |
| Train | 45,731 | Fit model parameters |
| Validation | 7,098 | Select the checkpoint by answer accuracy |
| Test | 7,377 | Export predictions and measure grounding against public time boundaries |

## Prepare a fresh run

Use Git and Python 3.11+ from the repository root. Pass a new output directory each time. The preparation script also accepts the extracted local `CRA_STAR_inputs_full.zip`.

```bash
python scripts/star/prepare.py --data /path/to/02_STAR_data --out runs/star
cd runs/star
```

The script copies the source into `repo/`, restores the original run's line endings and applies [notebook.patch](../scripts/star/notebook.patch) in the copy. It verifies 49 source and configuration files and 17 input files with SHA-256. Keep the root source files unchanged to reproduce this snapshot. The patch covers the STAR YAML, data loading, pretrained model loading, causal feature deserialization and pipeline logging. The archived YAML retains legacy GPEB settings. The CRA implementation at this commit does not use them.

## Train and evaluate

The recorded environment used Linux, Python 3.12, PyTorch 2.14.1+cu130 and a CUDA environment at `/venv/main`. The following commands assume that environment already provides a compatible PyTorch installation. Adjust the activation path in the generated copy of `env.sh` if needed. Allow space for all 30 inference checkpoints and native training checkpoints.

```bash
source /venv/main/bin/activate
head -n 11 requirements-extra.txt | python -m pip install --no-deps -t deps -r /dev/stdin
tail -n +12 requirements-extra.txt | python -m pip install -t deps -r /dev/stdin
bash fetch.sh
source env.sh
python -u run30.py
python -u test_epochs.py
```

The run uses batch size 64, 32 temporal samples, Adam, learning rate 1e-5 and seed 2024. W&B logs locally. The scripts store inference weights under `ram/ckpt/` and epoch metrics, prediction archives and CSV files under `metrics/`. The test worker waits for each epoch's validation record and verifies its matching checkpoint. Start it after training or in another shell with the same environment. The notebook's original STAR test log repeats validation scores. The exported test columns come from a separate pass over the held-out split.

## Use a saved checkpoint

Choose a row in the [checkpoint index](../results/Checkpoint_index.csv). Download its JSON manifest and all six numbered parts into one directory. Run this command from the repository root for the best validation checkpoint.

```bash
python scripts/star/checkpoint_parts.py join /path/to/epoch_15/epoch_15.json
```

The script checks the SHA-256 of each part and of the assembled file. Load the result into the matching CRA model built from the prepared run configuration.

```python
import torch

checkpoint = torch.load("epoch_15.pth", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["state_dict"], strict=True)
```

The 30 Drive checkpoints contain inference weights. The full optimizer checkpoints for epochs 15 and 30 are kept separately on the training project owner's machine.

## Read the metrics

The wide CSV stores `train/acc` and `val/acc` as fractions. Mode-specific scores are percentages. The long CSV has one row per epoch, split and mode. Test answer metrics are empty because the answer key is hidden. Local grounding uses the public start and end annotations. The source contains 999 validation and 1,013 test questions whose annotated end exceeds the decoded duration. The replay preserves these annotations.

## Provenance

The repository root preserves the authors' original Python sources and model configurations at [aaf4da4](https://github.com/WissingChen/CRA-GQA/tree/aaf4da4961337b3f2db53b2493ce0faa5ac05012). Historical logs and unrelated FrozenBiLM predictions were omitted. The original README is archived under [docs](UPSTREAM.md). The replay notebook and exported metrics are separate additions.
