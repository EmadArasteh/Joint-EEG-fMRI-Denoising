# EEG Reconstruction from fMRI (Pretrained-Integrated Pipeline)

This folder (`fFeature_plus_pretrain/`) is a **self-contained training setup** that integrates two local pretrained checkpoints into the existing EEG↔fMRI reconstruction architecture.

It is still the same high-level idea as the original code:

- Build paired EEG windows and fMRI context blocks per subject (`src/preprocess.py`, `src/create_loader.py`).
- Encode EEG and fMRI.
- Decode to reconstructed EEG and optimize reconstruction losses.

The key difference is:

- **EEG encoder Transformer blocks can be initialized from LaBraM** (`labram-pretrained`).
- **fMRI encoder can be replaced by an offline fmri-fm MAE encoder** (`fm_mae_vit_base_patch16-2.hcp`) with a deterministic adapter from volumetric fMRI to the checkpoint’s expected “video-like” input.

## Project Layout

- `src/preprocess.py`: preprocess raw EEG/fMRI → serialized per-subject datasets (`processed_datasets/`)
- `src/create_loader.py`: creates paired EEG/fMRI PyTorch loaders
- `src/eeg_encoder.py`: EEG chunk embedding + masking + Transformer encoder
- `src/fmri_encoder.py`: original volumetric fMRI patch encoder (still available)
- `src/fmri_fm_mae_encoder.py`: **new** pretrained fmri-fm MAE encoder wrapper
- `src/pretrained_labram.py`: **new** LaBraM → EEGEncoder weight initializer
- `src/decoder.py`: decoder with EEG self-attn + EEG↔fMRI cross-attn + reconstruction head
- `src/model.py`: wrapper composing fMRI encoder + EEG encoder + decoder, with feature projections
- `src/main.py`: training loop (reads `config.yaml`)
- `src/evaluate_remaining_subjects.py`: evaluation on remaining subjects (reads `config.yaml`)

## Pretrained Checkpoints (Local)

Expected locations (already set in `config.yaml`):

- EEG (LaBraM init): `pretrained/huggingface/labram-pretrained/`
- fMRI (fmri-fm MAE): `pretrained/huggingface/fm_mae_vit_base_patch16-2.hcp/`

## Data Shapes (As Fed to the Model)

- EEG window: `(B, C=30, L=2000)`
- fMRI block (volumetric): `(B, 1, H=96, W=96, D=96, T=10)`

## Model (What Changed)

### 1) EEG Encoder: LaBraM Block Initialization

- The EEG encoder remains `src/eeg_encoder.py` (chunking + masking logic unchanged).
- If `eeg.pretrained_labram_dir` is set, `src/pretrained_labram.py` copies **matching Transformer block weights** from LaBraM into your `EEGEncoder` blocks.

Important constraints:

- LaBraM block weights are `embed_dim=200`, `depth=12`, `num_heads=10`.
- To benefit from the initialization (and avoid shape mismatches), `config.yaml` sets:
  - `eeg.embed_dim: 200`
  - `eeg.depth: 12`
  - `eeg.num_heads: 10`

What is initialized:

- Attention (`qkv`, `proj`) and LayerNorm weights for each block.
- MLP weights (`LaBraM mlp.0/mlp.2` → `EEGEncoder mlp.fc1/mlp.fc2`).

What is NOT initialized (kept as-is in your encoder):

- LaBraM-specific parameters not present in your architecture (e.g., q/k norm layers, layer-scale gamma).
- LaBraM positional/temporal embeddings (your EEG patching/masking differs).

### 2) fMRI Encoder: fmri-fm MAE (Offline)

When `fmri.pretrained_checkpoint_dir` is set, `src/model.py` uses `src/fmri_fm_mae_encoder.py` instead of `src/fmri_encoder.py`.

The fmri-fm checkpoint is trained on a **video-like** input with patching `(t_patch=2 frames) × (16×16 spatial)` and a ViT-style encoder with `embed_dim=768`.

Because your pipeline uses volumetric fMRI `(96×96×96×T)`, this repo implements a deterministic adapter:

1. Flatten each fMRI volume `(H×W×D)` into a vector.
2. Select `target_h * target_w` voxel indices by `linspace` (deterministic).
3. Reshape to a pseudo-image `(target_h, target_w)` per timepoint.
4. Pad/trim time from `T=10` to `num_frames=16`.
5. Patchify into tubelets (2 frames per tubelet, 16×16 patches).
6. Run the pretrained encoder and return the **CLS pooled** feature `(B, 768)`.

Default adapter size is chosen to keep attention memory manageable:

- `fmri.pretrained_target_hw: [128, 256]` → 8×16 spatial patches per frame → 1024 patch tokens total (plus CLS).

### 3) Feature Projections (Dim Mismatch)

- EEG encoder outputs 200-d tokens.
- Pretrained fMRI encoder outputs a 768-d pooled vector.
- The decoder runs at `decoder.embed_dim=200`.

`src/model.py` adds a learned linear projection:

- `fmri_to_decoder: Linear(768 → 200)`

So the decoder receives a 200-d conditioning vector.

## Training

### Config

Training/eval in this folder uses `fFeature_plus_pretrain/config.yaml` if present. If not, it falls back to the parent repo `../config.yaml`.

Key defaults in `fFeature_plus_pretrain/config.yaml`:

- `epochs_number: 50`
- `learning_rate: 5e-5`
- `time_mse_loss_weight: 0.1` (adds a small waveform MSE term in addition to band-power loss)

### Freezing Schedule

To stabilize early training, `src/main.py` can freeze pretrained components for the first N epochs:

- `fmri.pretrained_freeze_epochs: 5`
- `eeg.pretrained_freeze_epochs: 3` (freezes EEG Transformer blocks, keeps chunk embedding trainable)

## Running

- Train:
  - `sbatch sbatch_train_feature.sh`
- Evaluate remaining subjects:
  - `sbatch sbatch_eval_feature.sh`

The Slurm scripts activate either:

- `fFeature_plus_pretrain/venv/` if it exists, otherwise
- `../venv/` from the parent directory.

## Caveats / What to Validate Next

- The volumetric→pseudo-video mapping for the fmri-fm checkpoint is **not anatomically informed**. It is a pragmatic adapter so you can run end-to-end training offline with pretrained weights.
- If you want a more faithful fMRI pretraining transfer, the next step is to replace the adapter with a brain mask + atlas/surface mapping consistent with the fmri-fm pretraining pipeline.
