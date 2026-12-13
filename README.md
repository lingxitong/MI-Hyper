# MI-Hyper

[**Open the executed notebook**](MI-Hyper.ipynb) · [Feature downloads](https://github.com/lingxitong/MI-Hyper/releases/tag/esca-fold0-v1) · [Paper](https://arxiv.org/abs/2611.22968)

Generate a multiple-instance learning predictor from one task prompt, apply it to whole-slide patch features, and map its attention back onto an H&E slide. This example uses **one CVPR checkpoint (fold 0)** and the original canonical prompt for the TCGA-ESCA **CIN vs. ESCC** task.

> Histopathology of esophagus. Predict source-selected molecular subtype.

The prompt and two ordered class descriptions generate an attention query (1 × 128), a classifier matrix (2 × 256) and two biases. The [inference checkpoint](weights/mihyper-fold0.pt) includes the generator and shared MIL basis. The notebook also exports the [642 generated task parameters](results/generated-mil.npz).

## Run

```bash
git clone https://github.com/lingxitong/MI-Hyper.git
cd MI-Hyper
python -m pip install -r requirements.txt
python -m jupyterlab MI-Hyper.ipynb
```

Select **Run All**. CPU is sufficient. The first run downloads six losslessly compressed feature archives (1.30 GB total) into `feature-cache/` and verifies each SHA-256. For offline use, download the archives into that directory first. Each bag contains all stored 768-dimensional CONCH v1.5 patch vectors in original slide order. [Manifest, class labels, slide IDs and checksums](data/manifest.json).

The exact [prompt strings](data/prompt.json) and frozen CONCH-Z embeddings are bundled so the example runs without a separate text-model download. The notebook generates the MIL parameters on each run. For live text encoding, authorized users can load their local [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z) checkout (revision `60211fced9c25a014494e248eedb6a6be80109f7`) with its documented dependencies and set `live_encoder = AutoModel.from_pretrained(local_model_dir, trust_remote_code=True).eval()` after importing `AutoModel` from `transformers`. The demo implements the name-only inference path used for this task.

## Results

The notebook evaluated **141 case bags, 143 slides and 456,763 patches**, including 56 CIN and 85 ESCC cases. This task was chosen as a high-performing example. These are single-prompt results on the complete retrospective task pool; the task was held out and patients can recur across source tasks.

| ROC AUC | Balanced accuracy | Macro F1 | Accuracy |
|---:|---:|---:|---:|
| 0.9855 | 0.8661 | 0.8821 | 0.8936 |

[Per-case predictions](results/predictions.csv) · [Metrics and confusion matrix](results/metrics.json). CPU probabilities reproduced the archived canonical-condition predictions within a maximum absolute difference of 3.58 × 10⁻⁷.

![H&E and MI-Hyper patch attention on the first TCGA-ESCA case](results/attention.png)

The heatmap uses the first case in manifest order, [TCGA-2H-A9GM](https://portal.gdc.cancer.gov/files/850d8150-2a6a-4255-aa01-f5e112f6d828). Red indicates above-uniform pooling attention and blue below-uniform attention. The original slide includes visible ink markings. The color scale shows log₂(N × attention).

**Attribution.** Slides and underlying data come from the [TCGA Research Network](https://www.cancer.gov/tcga). The features use [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5) and the prompt embeddings use [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z). Respect the original data and encoder terms, including non-commercial research restrictions. The repository code license does not grant additional rights to third-party materials.
