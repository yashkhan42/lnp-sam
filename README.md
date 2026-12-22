# LNP-SAM

[![DOI](https://zenodo.org/badge/github/1505059499.svg)](https://doi.org/10.5281/zenodo.25517878)

**Sizing and typing lignin nanoparticles in electron micrographs from nested Segment Anything masks.**

LNP-SAM measures lignin nanoparticles (LNPs) in TEM and SEM images. The Segment Anything Model (SAM) often returns several overlapping masks for one ambiguous object: a particle, its cavity, a cluster it belongs to. Other pipelines discard this nesting as noise. LNP-SAM reads it as structure and assigns each mask a physical role with fixed rules that need no labeled training data. It reports per-particle sizes and shapes, classifies each particle as solid, hollow or rod-shaped, and gives an image-level morphology verdict.

LNP-SAM runs as a desktop application, from the command line, or on a remote GPU or HPC machine.

## How it works

| Step | What it does |
|---|---|
| 1. Cleanup | Crops margins, removes text, scale bars and label boxes, and reads the scale (nm per pixel) from the scale bar and its label with OCR |
| 2. Proposals | Runs SAM ViT-B over the cleaned image and keeps a permissive set of candidate masks with shape and contrast features |
| 3. Graph | Links masks that are duplicates, nested (parent and child) or adjacent |
| 4. Resolve | Assigns every mask a role (particle, cavity, core, aggregate, background and others) with ordered rules on intensity, shape and nesting |
| 5. Measure | Measures each particle, classifies it (solid, hollow, rod), computes summary statistics and writes masks, tables and overlays |

An optional learned classifier can take over the particle, cluster and background decision in Step 4 (see [Optional classifier](#optional-classifier)).

## Installation

LNP-SAM is developed and tested with Python 3.11. The dependency versions in `requirements.txt` are the tested ones.

```bash
git clone https://github.com/yashkhan42/lnp-sam.git
cd lnp-sam
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you need a specific PyTorch build (for example CUDA), install it first by following the [PyTorch instructions](https://pytorch.org/get-started/locally/), then install the requirements.

### SAM model weights

Processing images requires Meta's SAM ViT-B checkpoint (about 375 MB), which is not included in this repository. Download it into the repository folder:

```bash
curl -L -o sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

`config.yaml` points to this file and records its SHA-256 hash (`ec2df627…eb8c912`). LNP-SAM checks the hash before every run and refuses to run with a different model. To check the download yourself, use `shasum -a 256 sam_vit_b_01ec64.pth` (macOS) or `sha256sum sam_vit_b_01ec64.pth` (Linux).

EasyOCR downloads its text-recognition models on first use.

## Usage

Run all commands from the repository folder.

### Desktop application

```bash
python -m lnpsam.gui
```

Add PNG, JPG or TIFF images (or drag them into the window), choose the modality (TEM or SEM), optionally enter the scale in nm per pixel, and click **Run**. The results view shows the image with numbered particle outlines, a size distribution, summary statistics and a sortable particle table, and can save everything as a zip archive.

Results are saved under `~/LNP-SAM runs/`. To reopen a finished run without processing again:

```bash
python -m lnpsam.gui --results "<results folder>"
```

Options: `--device auto|cpu|mps|cuda` (default `auto`: CUDA, then Apple MPS, then CPU), `--config <file>` and `--checkpoint <file>`.

### Command line

Describe the images in a CSV manifest:

| Column | Required | Description |
|---|---|---|
| `panel_id` | yes | Unique name for the image |
| `paper_id` | yes | Group the image belongs to (for example its source study) |
| `image_path` | yes | Path to the image file |
| `modality` | yes | `TEM` or `SEM` |
| `nm_per_px` | no | Known scale; overrides the scale read from the image |

```csv
panel_id,paper_id,image_path,modality,nm_per_px
sample01,study1,images/sample01.tif,TEM,
sample02,study1,images/sample02.png,SEM,2.5
```

Then run:

```bash
python -m lnpsam.run --manifest manifest.csv --config config.yaml --out runs/my_run
```

| Option | Description |
|---|---|
| `--device` | `auto` (default), `cpu`, `mps`, `cuda` or `cuda:<index>` for SAM |
| `--verifier` | Use the optional classifier in Step 4 |
| `--proposals-from DIR` | Reuse SAM proposals computed elsewhere (for example on an HPC cluster) when their settings match, instead of running SAM again |
| `--allow-stale-proposals` | With `--proposals-from`, use a proposal file whose settings do not match when it is the only one found for an image (prints a warning) |

SAM proposals are cached in the output folder. Rerunning into the same folder skips SAM for every image whose image and Step 1–2 settings are unchanged.

### Remote processing

SAM is the slow step, so the desktop app can send images to a more powerful machine. On that machine, with LNP-SAM and the SAM checkpoint installed:

```bash
python -m lnpsam.server --host 0.0.0.0 --port 8765 --token <secret>
```

The token can also be given in the `LNPSAM_SERVER_TOKEN` environment variable. In the app, open **Settings…**, choose **Remote server**, and enter the server's address and token. The server speaks plain HTTP, so use it only on a trusted network or through an SSH tunnel.

## Output

For each image, `--out` (or the app's results folder) contains:

| Location | Contents |
|---|---|
| `measure/<panel_id>__particles.csv` | One row per particle (columns below) |
| `measure/<panel_id>__panel.json` | Summary statistics and the image-level morphology verdict |
| `measure/<panel_id>__particles.tif`, `__aggregates.tif` | One mask per page, in table order |
| `measure/<panel_id>__overlay.png`, `__overlay_ids.png` | Particle and aggregate outlines, with and without ID labels |
| `particles_all.csv`, `panels_all.csv` | All images combined (top of the output folder) |
| `resolve/` | Review trace: every SAM mask with its role and the rule that set it, plus all-role overlays |
| `cleanup/`, `proposals/` | Intermediate results of Steps 1 and 2 |

Main columns of `particles.csv`:

| Column | Meaning |
|---|---|
| `d_nm`, `d_px` | Equivalent-area diameter, √(4A/π) |
| `feret_max_nm`, `aspect` | Maximum Feret diameter; major/minor axis ratio |
| `area_nm2` | Particle area |
| `hollow`, `cavity_d_nm`, `shell_nm` | Whether a cavity was found, its diameter and the shell thickness |
| `morph` | `solid`, `hollow` or `rod` |
| `shape`, `irregular`, `circularity` | Outline shape descriptors |
| `aggregate_id` | The cluster the particle belongs to, if any |
| `truncated`, `in_stats` | Cut by the image edge; included in the summary statistics |
| `rule_id`, `flags` | The rule that called the mask a particle, and any warnings |

Sizes are in nanometers when the scale is known and in pixels otherwise (the `_px` columns are always filled).

## Configuration

All thresholds live in [`config.yaml`](config.yaml), grouped by step: `cleanup`, `sam`, `graph`, `resolve`, `measure` and `morphology`, plus `verifier` for the optional classifier. Pass a modified copy with `--config`.

## Optional classifier

A learned classifier can make the particle, cluster and background call for every mask in Step 4. It combines gradient-boosted trees on measured mask features with logistic regression on DINOv2 ViT-S/14 image embeddings. The trained models are included in `runs/verifier_classifier_v2` and `runs/verifier_classifier_v3`. DINOv2 is downloaded through PyTorch Hub (about 85 MB) on first use.

The classifier is off by default. Enable it on the command line with `--verifier`, or set `verifier.enabled: true` in `config.yaml`.

## Reproducing the published results

The results in the manuscript were produced with the tagged versions of this repository:

| Tag | Used for |
|---|---|
| `paper-freeze-v8` | Per-particle method evaluated in the manuscript |
| `paper-freeze-v9` | Adds the image-level morphology verdict; per-particle output identical to v8 |

```bash
git checkout paper-freeze-v8
```

The test images come from published figures and are not redistributed here.

## Tests

```bash
pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The tests replace SAM and OCR with fakes, so they need no model weights.

## Citation

If you use LNP-SAM, please cite:

> T. K. Yash and K. Rajan. *LNP-SAM: sizing and typing lignin nanoparticles in electron micrographs from nested Segment Anything masks.* Manuscript in preparation.

## Acknowledgements

LNP-SAM builds on [Segment Anything](https://github.com/facebookresearch/segment-anything) (Meta AI), [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI) and [EasyOCR](https://github.com/JaidedAI/EasyOCR).
