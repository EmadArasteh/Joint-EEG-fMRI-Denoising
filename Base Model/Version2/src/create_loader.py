import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import pickle
import os

# Expected fMRI spatial size from config (model is built for this)
FMRI_SPATIAL_SIZE = (96, 96, 96)

# Pickles were saved by preprocess.py run as __main__, so they reference __main__.EEGDataset
# and __main__.fMRIDataset. When loading from main.py we must resolve those to preprocess classes.
from . import preprocess as _preprocess_module


def _unpickle_preprocess_datasets(file_path):
    """Load a .pkl that may contain EEGDataset/fMRIDataset from preprocess (saved as __main__)."""
    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "__main__" and name in ("EEGDataset", "fMRIDataset"):
                return getattr(_preprocess_module, name)
            return super().find_class(module, name)
    with open(file_path, "rb") as f:
        return _Unpickler(f).load()


class EEGfMRIDataset(Dataset):
    """Combined EEG-fMRI dataset for paired training"""
    def __init__(self, eeg_dataset, fmri_dataset, include_eeg_mask: bool = False):
        self.eeg_dataset = eeg_dataset
        self.fmri_dataset = fmri_dataset
        self.include_eeg_mask = bool(include_eeg_mask)

        # Ensure datasets have compatible lengths
        self.length = min(len(eeg_dataset), len(fmri_dataset))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        eeg_data = self.eeg_dataset[idx]  # (num_channels, signal_length)
        fmri_data = self.fmri_dataset[idx]  # (H, W, D, T)
        # Add channel dim: (1, H, W, D, T)
        fmri_data = fmri_data.unsqueeze(0)
        # Resize to model expected spatial size (96, 96, 96) if needed
        H, W, D, T = fmri_data.shape[1], fmri_data.shape[2], fmri_data.shape[3], fmri_data.shape[4]
        if (H, W, D) != FMRI_SPATIAL_SIZE:
            # F.interpolate 5D expects (N, C, D, H, W)
            fmri_data = fmri_data.permute(0, 4, 1, 2, 3)  # (1, T, H, W, D)
            fmri_data = fmri_data.reshape(-1, 1, H, W, D)  # (T, 1, H, W, D)
            fmri_data = F.interpolate(fmri_data, size=FMRI_SPATIAL_SIZE, mode="trilinear", align_corners=False)
            fmri_data = fmri_data.reshape(1, T, *FMRI_SPATIAL_SIZE).permute(0, 2, 3, 4, 1)  # (1, 96, 96, 96, T)
        sample = {
            'eeg': eeg_data,
            'fmri': fmri_data,
        }
        # Provide per-subject EEG sampling rate so band-power computations use correct Hz.
        # This matters because preprocess.py resamples EEG based on subject TR.
        if hasattr(self.eeg_dataset, "fs"):
            sample["eeg_fs"] = torch.tensor(float(self.eeg_dataset.fs), dtype=torch.float32)
        # Only expose precomputed masks when a caller explicitly requests them.
        if (
            self.include_eeg_mask
            and hasattr(self.eeg_dataset, "masked_indices_per_window")
            and self.eeg_dataset.masked_indices_per_window is not None
        ):
            masked_indices = self.eeg_dataset.masked_indices_per_window[idx]
            num_chunks = self.eeg_dataset.num_chunks
            num_channels = eeg_data.shape[0]
            eeg_mask = torch.zeros(num_channels, num_chunks, dtype=torch.bool)
            eeg_mask[:, torch.as_tensor(masked_indices, dtype=torch.long)] = True
            sample["eeg_mask"] = eeg_mask
        return sample


def load_datasets(subject_id, save_dir, params, shuffle=True, include_eeg_mask: bool = False):
    """Load and combine EEG and fMRI datasets for a subject"""
    # Load pickled datasets
    eeg_path = os.path.join(save_dir, f"{subject_id}_eeg_dataset.pkl")
    fmri_path = os.path.join(save_dir, f"{subject_id}_fmri_dataset.pkl")

    eeg_dataset = _unpickle_preprocess_datasets(eeg_path)
    fmri_dataset = _unpickle_preprocess_datasets(fmri_path)

    # Create combined dataset
    combined_dataset = EEGfMRIDataset(
        eeg_dataset,
        fmri_dataset,
        include_eeg_mask=include_eeg_mask,
    )

    # Create data loader
    loader = DataLoader(
        combined_dataset,
        batch_size=params['batch_size'],
        shuffle=shuffle,
        num_workers=0,  # Set to 0 for debugging, increase for performance
        pin_memory=True
    )

    return loader


def load_test_datasets(subject_id, save_dir, params, masked_indices_path=None, include_eeg_mask: bool = True):
    """Load test datasets.

    Runtime masking is now controlled by the training/evaluation code, so any
    precomputed masked-indices artifact is ignored.
    """
    # Load pickled datasets
    eeg_path = os.path.join(save_dir, f"{subject_id}_eeg_dataset.pkl")
    fmri_path = os.path.join(save_dir, f"{subject_id}_fmri_dataset.pkl")

    eeg_dataset = _unpickle_preprocess_datasets(eeg_path)
    fmri_dataset = _unpickle_preprocess_datasets(fmri_path)

    # Create combined dataset
    combined_dataset = EEGfMRIDataset(
        eeg_dataset,
        fmri_dataset,
        include_eeg_mask=include_eeg_mask,
    )

    # Create data loader (no shuffling for evaluation)
    loader = DataLoader(
        combined_dataset,
        batch_size=params['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return loader
