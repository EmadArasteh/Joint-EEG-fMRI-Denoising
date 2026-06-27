# Methodology: EEG Reconstruction from fMRI (Multimodal Transformer Pipeline)

This document describes the data, addresses, preprocessing goals, model, training, and post-training outputs of the EEG–fMRI denoising/reconstruction codebase.

---

## 1. Overview and Goals

**Scientific goal:** Train a multimodal Transformer that uses **fMRI context** to help **reconstruct EEG** in a simultaneous EEG–fMRI setting. The model learns to fuse fMRI and EEG and to reconstruct EEG (with emphasis on masked regions), supporting applications such as denoising or imputation.

**Why use fMRI to reconstruct EEG?**  
In simultaneous EEG–fMRI, EEG is contaminated by scanner gradients and head motion. Because fMRI and EEG are recorded at the same time, **fMRI carries shared temporal structure** (e.g. task-related activity) that is not present in the artifact. The model is trained to use this shared structure (encoded from fMRI) to **fill in or clean** the EEG—either by reconstructing masked chunks or by denoising artifact-corrupted EEG. So the goal is not to “predict EEG from fMRI” in a generic sense, but to use fMRI as **context** so the decoder can produce a better (cleaner or more complete) EEG estimate than using EEG alone.

**Pipeline stages:**
1. **Preprocessing** — Turn raw EEG/fMRI into serialized, windowed, per-subject datasets.
2. **Training** — Train fMRI encoder, EEG encoder, and decoder with reconstruction loss (optionally loading a previous best checkpoint).
3. **Post-training** — Best and final weights, training/eval history, and periodic reconstructions and decoder features are saved for analysis.

**High-level data flow:**

```mermaid
flowchart LR
  subgraph prep [Preprocessing]
    RawEEG[Raw EEG]
    RawfMRI[Raw fMRI]
    RawEEG --> Preprocess
    RawfMRI --> Preprocess
    Preprocess --> Pickles["processed_datasets/*.pkl"]
  end
  subgraph train [Training]
    Pickles --> Loader[DataLoader]
    Loader --> Model[Transformer model]
    Model --> Loss[Reconstruction loss]
    Loss --> Update[Update weights]
  end
  subgraph out [Outputs]
    Update --> Best[best_model.pth]
    Update --> History[training_history.json]
  end
```

---

## 2. Data Sources and Addresses

### 2.1 Dataset

- **Dataset:** XP1 (Open Neuro dataset **ds002336**): simultaneous 64-channel EEG and fMRI during right-hand motor imagery and neurofeedback (Lioi et al., BioRxiv 2019; Perronnet et al., Frontiers in Human Neuroscience 2017).
- **Task used:** **task-eegfmriNF** (bimodal EEG–fMRI neurofeedback run).
- **Subjects:** 10 subjects, IDs `sub-xp101` through `sub-xp110`.

### 2.2 Directory Layout (Paths)

All paths below are relative to the **project root** (repository root).

| Purpose | Path | Description |
|--------|------|-------------|
| **Raw EEG (BIDS-like)** | `Data/ds002336/{subject_id}/eeg/` | Per-subject EEG folder. |
| **Raw fMRI (BIDS-like)** | `Data/ds002336/{subject_id}/func/` | Per-subject raw functional NIfTI. |
| **Preprocessed fMRI** | `Data/ds002336/Myderivatives/{subject_id}/func/` | MNI-preprocessed BOLD (preferred for training). |
| **Preprocessed datasets (output of preprocessing)** | `processed_datasets/` | Serialized EEG and fMRI datasets and optional masked indices. |
| **Training config** | `config.yaml` | Subject lists, hyperparameters, paths. |
| **Training outputs** | `Results/train/` | Best/final weights, history, reconstructions. |
| **Evaluation outputs** | `Results/eval/` | Eval reconstructions. |
| **Decoder features** | `Results/decoder_features/` | Optional decoder feature dumps. |
| **Logs (sbatch)** | `logs/` | SLURM stdout/stderr for submitted jobs. |

### 2.3 File Naming Conventions (Used by Code)

**EEG (preferred → fallback):**
- `{subject_id}_task-eegfmriNF_eeg(final).set` (EEGLAB)
- `{subject_id}_task-eegfmriNF_eeg.set`
- `{subject_id}_task-eegfmriNF_eeg.vhdr` (Brain Vision)
- Fallback glob: `{subject_id}_task-eegfmriNF_eeg*.set` or `*.vhdr` (e.g. `(afterICA).set`).

**fMRI (preferred → fallback):**
- `{subject_id}_task-eegfmriNF_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz` (in `Myderivatives/.../func/`)
- `{subject_id}_task-eegfmriNF_bold.nii.gz` (in `Data/ds002336/.../func/`).

**Preprocessing outputs (in `processed_datasets/`):**
- `{subject_id}_eeg_dataset.pkl` — Serialized EEG dataset (windows, 30 channels).
- `{subject_id}_fmri_dataset.pkl` — Serialized fMRI dataset (temporal blocks).
- `{subject_id}_masked_indices.npy` — Precomputed masked chunk indices (test subject only, e.g. `sub-xp103`).

---

## 3. Preprocessing: Goals and Procedures

**Script:** `src/preprocess.py` (run via `./run.sh preprocess`).

**Goals:**
- Build **temporally aligned** EEG windows and fMRI blocks for the **task-eegfmriNF** run.
- Expose one paired (EEG window, fMRI block) per sample for training/eval.
- Restrict to **30 EEG channels** (first 30 of 64) to match the model.
- For a designated **test subject**, precompute **deterministic masked chunk indices** (for reproducible eval masking).

**Steps:**

1. **Paths and subjects**
   - **Base directories:**  
     - EEG: `{project_root}/Data/ds002336`  
     - fMRI: `{project_root}/Data/ds002336/Myderivatives`  
   - **Save directory:** `{project_root}/processed_datasets`.
   - Subject list: all directories under the EEG base that start with `sub-` and are directories (e.g. sub-xp101 … sub-xp110).
   - For each subject, the script finds one EEG file and one fMRI file using the naming rules above.

2. **Subject-specific parameters**
   - **TR** is read from the fMRI NIfTI header (zooms, 4th dimension).
   - **EEG sampling rate:** `fs = fs_base / TR` with `fs_base = 1000` (e.g. TR=2 s → fs=500 Hz).

3. **EEG**
   - Load EEG (EEGLAB `.set` or Brain Vision `.vhdr`/`.vmrk`) with MNE.
   - **Crop to task:** Use markers **S 99** (Rest) and **S  2** (Task); crop from first to last such event plus a short buffer (default 2 s).
   - Resample to the computed `fs` if needed.
   - **Channel subset:** Keep only the first **30 channels** (raw has 64).
   - **Windowing:** Non-overlapping or overlapping windows of length `eeg_window_len` seconds → samples = `eeg_window_len * TR * fs` (e.g. 2 s × 2 × 500 = 2000 samples).
   - **Stride:** `stride` (in samples) between consecutive windows (e.g. stride = 1 TR in samples).
   - **Per window:** Z-score normalize across time per channel; optionally apply **deterministic masking** for the test subject (half of chunks masked per window).
   - Output: **EEGDataset** — each item is a tensor of shape `(30, 2000)` (30 channels, 2000 samples per window).

4. **fMRI**
   - Load 4D NIfTI; use temporal dimension length `T`.
   - **Blocks:** Consecutive blocks of `fmri_window_len` TRs (e.g. 10 TRs).
   - **fMRIDataset:** Each item is a block of shape `(H, W, D, fmri_window_len)` (e.g. `(H, W, D, 10)`); no channel dimension at this stage.

5. **Alignment**
   - Number of EEG windows and number of fMRI blocks are matched by **minimum length** per subject when building the combined loader later; preprocessing produces one EEG dataset and one fMRI dataset per subject with compatible indexing (same temporal structure so that index `i` corresponds to the same time window in both).

6. **Outputs written**
   - `processed_datasets/{subject_id}_eeg_dataset.pkl`
   - `processed_datasets/{subject_id}_fmri_dataset.pkl`
   - `processed_datasets/{subject_id}_masked_indices.npy` for the test subject only (e.g. `sub-xp103`).

**Preprocessing parameters (in script):**
- `fs_base = 1000`, `eeg_window_len = 2` s, `fmri_window_len = 10` TRs, `stride = 1`, `num_channels = 30`, `chunk_len = 100`, `mask_ratio = 0.5` (for test-subject deterministic masking).

---

## 4. Training-Time Data Loading and Addressing

**Script:** `src/create_loader.py`; used by `src/main.py`.

- **Config:** `config.yaml` specifies `subject_id` (training subjects), `eval_subject_id`, and `save_dir` (e.g. `processed_datasets`). Paths under `save_dir` are resolved relative to project root in `main.py` if not absolute.
- **Load path:** For each subject ID, the loader reads:
  - `{save_dir}/{subject_id}_eeg_dataset.pkl`
  - `{save_dir}/{subject_id}_fmri_dataset.pkl`
  using a custom unpickler so that classes saved as `__main__.EEGDataset` / `__main__.fMRIDataset` resolve to `preprocess.EEGDataset` / `preprocess.fMRIDataset`.

**Combined dataset (EEGfMRIDataset):**
- Pairs `eeg_dataset[i]` and `fmri_dataset[i]` for the same index `i`.
- **EEG:** Already `(30, 2000)`.
- **fMRI:** Each block `(H, W, D, T)` is given a leading channel dimension and optionally **resized** to `(96, 96, 96, T)` via trilinear interpolation so the model always sees spatial size (96, 96, 96) regardless of native NIfTI dimensions.

**Training subjects** (from `config.yaml`): e.g. `sub-xp101`, `sub-xp102`, `sub-xp104`, `sub-xp106`.  
**Eval subject:** e.g. `sub-xp103`.  
Data for these must exist under `processed_datasets/` after preprocessing.

---

## 5. Model Architecture (What the Code Trains)

**Scripts:** `src/model.py`, `src/fmri_encoder.py`, `src/eeg_encoder.py`, `src/decoder.py`.

- **fMRI encoder:** 4D fMRI `(B, 1, 96, 96, 96, 10)` → patch embedding (e.g. 16×16×16×1) → positional embedding → Transformer blocks → optional patch aggregation (e.g. attention) → single vector per sample.
- **EEG encoder:** EEG `(B, 30, 2000)` → chunking (e.g. 100 samples per chunk) → chunk embedding + channel/position embeddings → optional **random masking** of chunks (training) or no masking (eval) → Transformer blocks → token features and binary mask.
- **Decoder:** EEG self-attention, then **EEG–fMRI cross-attention** (fMRI as context), then projection back to EEG space → reconstructed EEG `(B, 30, 2000)`.
- **Loss:** MSE reconstruction loss with optional extra weight on **masked** chunks (training); when no masks are present (e.g. eval), loss is plain MSE over all chunks so eval loss stays finite.

Model hyperparameters (embed dims, depths, patch sizes, etc.) are read from `config.yaml` (sections `fmri`, `eeg`, `decoder`, `reconstruction`).

### 5.1 What the loss is optimizing

- **Training:** The model sees (fMRI, EEG) and outputs **reconstructed EEG**. The loss compares this reconstruction to the **target EEG** (the same EEG that was fed in, possibly with some chunks masked in the encoder). When **masked weight** &gt; 0, the loss down-weights unmasked chunks and up-weights masked ones, so the model is pushed to **rely on fMRI and unmasked EEG context** to reconstruct the masked parts. That way the decoder learns to use fMRI as context rather than just copying the input.
- **Evaluation:** Eval uses a fixed (deterministic) set of masked chunks per window. The same MSE (or bandpower MSE in pretrained pipelines) is computed against the full target EEG so that eval loss is comparable across runs and reflects how well the model reconstructs the whole window, including the masked region.

### 5.2 Role of masking

Random masking (MAE-style) during training ensures the model cannot succeed by simply copying the EEG input. To reconstruct masked chunks, it must use (1) the **unmasked EEG context** and (2) the **fMRI-derived context** from the decoder cross-attention. That encourages the fusion of both modalities and yields a representation that is useful for reconstruction (and, in the inject_noise variant, for denoising).

---

## 6. Training: Goals and Procedures

**Script:** `src/main.py` (run via `./run.sh train` or `sbatch sbatch_train.sh`).

**Goals:**
- Minimize EEG reconstruction loss (MSE, with higher weight on masked chunks when masking is used).
- Save **best** model (by eval loss) and **final** model; save **training and evaluation history**; optionally save periodic **reconstructions** and **decoder features**.
- Support **restart:** If `Results/train/best_model.pth` exists and its state dict matches the current model (same keys and shapes), load it and continue training; otherwise start from random initialization.

**Procedure:**
- Load `config.yaml` (from project root).
- Build model, optimizer (AdamW), scheduler (e.g. CosineAnnealingLR).
- Build train loaders (one per training subject) and one eval loader (eval subject).
- Optionally load `Results/train/best_model.pth` (see above).
- For each epoch: train one full pass over all training loaders; run evaluation on the eval loader; if eval loss improves, save `best_model.pth`; append to history and write `Results/train/training_history.json` after every epoch.
- At the end: save `Results/train/final_model.pth` and final `training_history.json`.
- If configured: every `output_save_every` epochs, save reconstructions (recon, masks, original EEG, fMRI) under `Results/train/reconstructions/epoch_*` and `Results/eval/reconstructions/epoch_*`; every `decoder_save_every` epochs, save decoder features under `Results/decoder_features/epoch_*`.

**Addresses (outputs):**
- `Results/train/best_model.pth` — Best weights (lowest eval loss).
- `Results/train/final_model.pth` — Last-epoch weights.
- `Results/train/training_history.json` — Per-epoch train/eval losses and best_eval_loss / best_epoch.
- `Results/train/reconstructions/epoch_{N}/` — Train reconstructions and related arrays.
- `Results/eval/reconstructions/epoch_{N}/` — Eval reconstructions.
- `Results/decoder_features/epoch_{N}/` — Decoder feature dumps when enabled.

---

## 7. Post-Training: What Exists and How It Is Used

**Artifacts:**
- **Best model:** `Results/train/best_model.pth` — Use for reporting or downstream inference (best validation performance).
- **Final model:** `Results/train/final_model.pth` — Last epoch; useful for debugging or comparison.
- **History:** `Results/train/training_history.json` — Plot learning curves, identify best epoch, compare runs.
- **Reconstructions:** NumPy arrays in `Results/train/reconstructions/` and `Results/eval/reconstructions/` (reconstructed_eeg, masks, original_eeg, fmri_data) for qualitative or quantitative analysis.
- **Decoder features:** If saved, for interpretability or further analysis.

**Restart behavior:** On the next run of `./run.sh train`, the script tries to load `Results/train/best_model.pth`. If the state dict matches the current model (same architecture/config), training continues from that checkpoint; otherwise training starts from scratch and no error is raised.

---

## 8. Extension: Noise Injection and Denoising (fFeature_plus_pretrain_inject_noise)

The subfolder **fFeature_plus_pretrain_inject_noise** extends the above pipeline for the case where **EEG is corrupted by simultaneous EEG–fMRI artifacts** (e.g. head motion + gradient artifact). The idea is to **inject synthetic artifacts** at training time and train the model to **reconstruct the clean EEG** from the noisy input and fMRI, so that at test time the model generalizes better to real corrupted data.

**Differences from the base pipeline:**

| Aspect | Base pipeline | Inject_noise pipeline |
|--------|----------------|------------------------|
| **Training input** | Clean EEG (optionally with random chunks masked in the encoder) | **Noisy EEG** (clean + synthetic artifacts) |
| **Loss target** | Same as input (reconstruct the given EEG) | **Clean EEG** (denoising target) |
| **Augmentation** | None (or only encoder masking) | EEG (and optionally fMRI) augmentation: Gaussian, drift, spikes, steps, channel dropout, **TR-locked gradient artifact** |
| **Pretrained parts** | Optional | LaBraM (EEG), fmri-fm MAE (fMRI) |

**Why this can help:**  
If the model only ever sees clean EEG, it may not learn to separate artifact from signal. By **adding synthetic artifact** that resembles real scanner/motion corruption (including TR-locked gradient-like deflections) and **supervising against the clean signal**, the model learns a mapping “noisy EEG + fMRI → clean EEG.” At inference, when real recordings contain similar artifacts, the model can exploit fMRI context and learned priors to produce a cleaner reconstruction.

**Config:**  
In `fFeature_plus_pretrain_inject_noise/config.yaml`, `augmentation.enabled: true` and `augmentation.denoising_target: true` turn on noise injection and the denoising objective. See that folder’s **METHODOLOGY.md** for details on gradient-artifact augmentation, motion-coupled scaling, and pretrained encoders.

---

## 9. Summary Table: What Works on What Data and Where

| Stage | What it uses | Addresses (inputs) | Addresses (outputs) |
|-------|----------------|---------------------|----------------------|
| **Preprocessing** | Raw EEG/fMRI for task-eegfmriNF | `Data/ds002336/.../eeg/`, `Data/ds002336/Myderivatives/.../func/` (or raw `.../func/`) | `processed_datasets/*.pkl`, `*_masked_indices.npy` |
| **Training** | Serialized EEG/fMRI datasets | `processed_datasets/` (from config `save_dir`), `config.yaml` | `Results/train/` (best/final, history, reconstructions), `Results/eval/`, `Results/decoder_features/` |
| **Restart** | Previous best weights | `Results/train/best_model.pth` | Same as training (overwrites/updates best and final) |

---

## 10. References (Dataset)

- Lioi et al. (2019). Simultaneous MRI-EEG during a motor imagery neurofeedback task: an open access brain imaging dataset. BioRxiv. https://doi.org/10.1101/862375  
- Perronnet et al. (2017). Unimodal versus bimodal EEG-fMRI neurofeedback of a motor imagery task. Frontiers in Human Neuroscience 11 (193).  
- Dataset: Open Neuro ds002336 (XP1).
