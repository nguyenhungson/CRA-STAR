# CRA on STAR

**[Cross-modal Causal Relation Alignment for Video Question Grounding](https://arxiv.org/abs/2503.07635) · CVPR 2025 Highlight**

Weixing Chen, Yang Liu, Binglin Chen, Jiandong Su, Yongsen Zheng, Liang Lin

[Original implementation](https://github.com/WissingChen/CRA-GQA/tree/aaf4da4961337b3f2db53b2493ce0faa5ac05012) · [STAR data](https://drive.google.com/drive/folders/1e6tqmElObS9Jun4thgzMA5XVTWYTaNEI) · [Checkpoints](https://drive.google.com/drive/folders/1BdaHhF7D53gCgGpTKPLfeM3Yqel3OOAr) · [Run instructions](docs/STAR.md) · [Metrics](results/CRA_STAR_val_test.csv)

This repository reproduces the authors' CRA model on STAR. The root contains the original model, pipeline, utilities, configurations and preprocessing notebooks from commit `aaf4da4`. The STAR experiment uses TempCLIP with CLIP-L features and RoBERTa. The results below come from one 30-epoch run on an RTX 5090.

![Cross-modal Causal Relation Alignment, from the original CRA repository](method.png)

## Results

All scores are percentages. Grounding uses the **merge** mode. Checkpoints link to private Google Drive folders.

| Epoch | Selection | Val GQA | Val VQA | Val mIoP | Val mIoU | Test mIoP¹ | Test mIoU¹ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [3](https://drive.google.com/drive/folders/1RzZpcb5_j9hiQX5lvr_HZnjf0UM-lNP-) | Highest val GQA | **25.01** | 57.04 | 40.53 | 14.63 | 39.86 | 14.37 |
| [15](https://drive.google.com/drive/folders/1EASsatPm86rQpMQdwcrqVLbjAi0BR4_4) | **Best by val accuracy** | 22.43 | **60.59** | 35.27 | 8.76 | 34.34 | 8.42 |
| [30](https://drive.google.com/drive/folders/1gSD_VNgWCss_9ZvLGc_8V6LioUnNBJin) | Final | 22.20 | 60.19 | 35.24 | 8.69 | 34.30 | 8.34 |

¹ Local grounding evaluation uses the public time boundaries of 7,377 STAR test questions on full videos. STAR withholds answer labels. Test VQA and GQA are blank in the exported CSV. These local measurements are separate from official leaderboard scores.

- [All 30 checkpoints and their SHA-256 hashes](results/Checkpoint_index.csv)
- [Train, validation and test by epoch](results/CRA_STAR_val_test.csv) · [Pre-hoc, post-hoc and merge scores](results/CRA_STAR_modes.csv)
- [Predictions and training logs](https://drive.google.com/file/d/19Myjp_eY6zLaMhPD13TQ-1FXs8_KKIAI/view)

## Getting started

Clone the repository and verify the STAR source tree with Git and Python 3.11 or later.

```bash
git clone https://github.com/nguyenhungson/CRA-STAR.git
cd CRA-STAR
python scripts/star/prepare.py --out runs/source-check
```

Follow the [STAR instructions](docs/STAR.md) for training, evaluation and checkpoint assembly. The [Colab replay notebook](notebooks/CRA_GQA_STAR_30E_Replay.ipynb) preserves the earlier training workflow. Use the separate test evaluation script for held-out grounding.

## Repository layout

| Path | Purpose |
| --- | --- |
| [main.py](main.py), [config/](config), [requirements.yml](requirements.yml) | Original entry point, settings and environment |
| [models/](models), [modules/](modules), [pipeline/](pipeline), [utils/](utils) | Original architecture, training loop and data loading |
| [FrozenBiLM/](FrozenBiLM) | Additional upstream backbone code |
| [scripts/star/](scripts/star) | STAR compatibility patch, exact run configuration, training and evaluation scripts |
| [results/](results) | Reproduction metrics and checkpoint index |
| [Upstream README](docs/UPSTREAM.md) | Original instructions and attribution |

## Citation

Credit the original authors when using CRA.

```bibtex
@inproceedings{chen2025cross,
  title={Cross-modal Causal Relation Alignment for Video Question Grounding},
  author={Chen, Weixing and Liu, Yang and Chen, Binglin and Su, Jiandong and Zheng, Yongsen and Lin, Liang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```
