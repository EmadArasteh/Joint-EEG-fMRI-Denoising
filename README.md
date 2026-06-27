# EEG_fMRI_denoising

> Documentation mirrored from `Base Model/README.md` for GitHub display.

---

# EEG-fMRI Multimodal Denoising

This repository contains a multimodal Transformer pipeline that reconstructs EEG signals using concurrent fMRI context for denoising applications.

## Overview

The codebase implements a three-stage pipeline:
1. **Preprocessing**: Convert raw EEG/fMRI files into serialized per-subject datasets
2. **Encoding**: Extract features from EEG and fMRI using separate Transformer encoders
3. **Decoding**: Reconstruct EEG signals by fusing multimodal features

## Project Structure

```
├── config.yaml              # Configuration file
├── requirements.txt         # Python dependencies
├── src/
│   ├── __init__.py
│   ├── preprocess.py        # Data preprocessing and dataset creation
│   ├── create_loader.py     # PyTorch DataLoader creation
│   ├── fmri_encoder.py      # fMRI Transformer encoder
│   ├── eeg_encoder.py       # EEG Transformer encoder with masking
│   ├── decoder.py           # Cross-modal decoder
│   ├── model.py             # Main model composition
│   └── main.py              # Training and evaluation script
├── processed_datasets/      # Serialized datasets (created by preprocess.py)
├── Results/                 # Training outputs and checkpoints
└── tests/                   # Test scripts
```

## Data Requirements

The pipeline expects BIDS-formatted neuroimaging data:

- **EEG**: `{subject}/eeg/{subject}_task-eegfmriNF_eeg(final).set`
- **fMRI**: `{subject}/func/{subject}_task-eegfmriNF_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz`

Update the data paths in `src/preprocess.py` to point to your data location.

## Quick Start

1. **Setup environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Preprocess data**:
```bash
python src/preprocess.py
```

3. **Train model**:
```bash
python src/main.py
```

## Configuration

Modify `config.yaml` to adjust:
- Training parameters (learning rate, epochs, batch size)
- Model architecture (embedding dimensions, number of layers)
- Data paths and subject lists
- fMRI/EEG processing parameters

## Model Architecture

### fMRI Encoder
- 4D patch embedding with spatial-temporal patches
- Learned positional embeddings
- Transformer encoder with optional patch aggregation

### EEG Encoder
- Signal chunking with random masking during training
- Channel and positional embeddings
- Transformer encoder blocks

### Decoder
- Self-attention on EEG features
- Cross-attention with fMRI context
- Reconstruction head with masked loss weighting

## Outputs

- `processed_datasets/`: Serialized PyTorch datasets
- `Results/train/`: Training history, model checkpoints, reconstructions
- `Results/eval/`: Evaluation results and reconstructions
- `Results/decoder_features/`: Intermediate decoder features

## Testing

Run the masking logic test:
```bash
python tests/test_masking.py
```

## Notes

- The model uses masked reconstruction loss to focus learning on corrupted EEG segments
- fMRI provides contextual information for EEG denoising
- Supports both random masking (training) and deterministic masking (evaluation)