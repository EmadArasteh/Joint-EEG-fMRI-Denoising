"""
Preprocess XP1/ds002336 simultaneous EEG-fMRI data for the bimodal NF run
(`task-eegfmriNF`).

Version2 uses a uniform source policy across the cohort:
- EEG: prefer the derivative `eeg_pp` recordings when available for all subjects.
- fMRI: pick one source type for everyone instead of mixing preprocessed and raw
  subject-by-subject.
- Markers: S 99 = Rest block start, S  2 = Task block start.
"""

import glob
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import mne
import nibabel as nib
import numpy as np
import torch
import yaml
from scipy.stats import zscore
from torch.utils.data import Dataset


def _first_match(patterns: List[str]) -> Optional[str]:
    """Return the first existing match among ordered glob patterns."""
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            return matches[0]
    return None


def _resolve_path(base_dir: str, maybe_rel: str) -> str:
    if os.path.isabs(maybe_rel):
        return maybe_rel
    return os.path.normpath(os.path.join(base_dir, maybe_rel))


def _load_task_schedule(data_root: str, task_name: str = "task-eegfmriNF") -> Dict[str, float]:
    """Load the canonical task schedule from the dataset-level events TSV."""
    events_path = os.path.join(data_root, f"{task_name}_events.tsv")
    if not os.path.isfile(events_path):
        raise FileNotFoundError(f"Missing task events file: {events_path}")

    with open(events_path, "r") as f:
        header = f.readline().strip().split("\t")
        rows = [dict(zip(header, line.strip().split("\t"))) for line in f if line.strip()]

    if not rows:
        raise ValueError(f"No rows found in task events file: {events_path}")

    onsets = [float(row["onset"]) for row in rows]
    durations = [float(row["duration"]) for row in rows]

    return {
        "events_path": events_path,
        "task_name": task_name,
        "first_onset_s": onsets[0],
        "block_duration_s": durations[0],
        "total_duration_s": (onsets[-1] + durations[-1]) - onsets[0],
        "num_blocks": len(rows),
    }


def _find_eeg_candidates(data_root: str, subject_id: str) -> Dict[str, Optional[str]]:
    derivative_vhdr = os.path.join(
        data_root,
        "derivatives",
        subject_id,
        "eeg_pp",
        f"{subject_id}_task-eegfmriNF_eeg_pp.vhdr",
    )
    raw_dir = os.path.join(data_root, subject_id, "eeg")
    final_set = os.path.join(raw_dir, f"{subject_id}_task-eegfmriNF_eeg(final).set")

    raw_file = _first_match(
        [
            os.path.join(raw_dir, f"{subject_id}_task-eegfmriNF_eeg.vhdr"),
            os.path.join(raw_dir, f"{subject_id}_task-eegfmriNF_eeg.set"),
            os.path.join(raw_dir, f"{subject_id}_task-eegfmriNF_eeg*.vhdr"),
            os.path.join(raw_dir, f"{subject_id}_task-eegfmriNF_eeg*.set"),
        ]
    )

    return {
        "preprocessed": derivative_vhdr if os.path.isfile(derivative_vhdr) else None,
        "final": final_set if os.path.isfile(final_set) else None,
        "raw": raw_file,
    }


def _find_fmri_candidates(data_root: str, subject_id: str) -> Dict[str, Optional[str]]:
    preprocessed = None
    for root_name in ("Myderivatives", "dMyerivatives"):
        candidate = os.path.join(
            data_root,
            root_name,
            subject_id,
            "func",
            f"{subject_id}_task-eegfmriNF_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
        )
        if os.path.isfile(candidate):
            preprocessed = candidate
            break

    raw = os.path.join(data_root, subject_id, "func", f"{subject_id}_task-eegfmriNF_bold.nii.gz")
    return {
        "preprocessed": preprocessed,
        "raw": raw if os.path.isfile(raw) else None,
    }


def _choose_uniform_source(
    *,
    availability: Dict[str, Dict[str, Optional[str]]],
    subjects_ids: List[str],
    preferred_order: List[str],
    requested: str,
    label: str,
) -> str:
    if requested == "auto_uniform":
        source_order = preferred_order
    else:
        if requested not in preferred_order:
            raise ValueError(
                f"Unsupported {label} source mode '{requested}'. "
                f"Expected one of {preferred_order + ['auto_uniform']}."
            )
        source_order = [requested]

    for source_name in source_order:
        missing = [sid for sid in subjects_ids if not availability[sid].get(source_name)]
        if not missing:
            print(f"Using uniform {label} source: {source_name}")
            return source_name
        if requested != "auto_uniform":
            raise FileNotFoundError(
                f"Requested uniform {label} source '{source_name}' is missing for subjects: {missing}"
            )

    missing_map = {
        source_name: [sid for sid in subjects_ids if not availability[sid].get(source_name)]
        for source_name in preferred_order
    }
    raise FileNotFoundError(f"Could not find a uniform {label} source across subjects. Missing map: {missing_map}")


def find_subject_paths(
    data_root: str,
    subjects_ids: List[str],
    eeg_source: str = "auto_uniform",
    fmri_source: str = "auto_uniform",
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str]]:
    """Find uniform EEG and fMRI file paths for the requested subjects."""
    eeg_availability = {subject_id: _find_eeg_candidates(data_root, subject_id) for subject_id in subjects_ids}
    fmri_availability = {subject_id: _find_fmri_candidates(data_root, subject_id) for subject_id in subjects_ids}

    resolved_eeg_source = _choose_uniform_source(
        availability=eeg_availability,
        subjects_ids=subjects_ids,
        preferred_order=["preprocessed", "final", "raw"],
        requested=eeg_source,
        label="EEG",
    )
    resolved_fmri_source = _choose_uniform_source(
        availability=fmri_availability,
        subjects_ids=subjects_ids,
        preferred_order=["preprocessed", "raw"],
        requested=fmri_source,
        label="fMRI",
    )

    subject_paths = {}
    for subject_id in subjects_ids:
        subject_paths[subject_id] = {
            "eeg": eeg_availability[subject_id][resolved_eeg_source],
            "fmri": fmri_availability[subject_id][resolved_fmri_source],
            "eeg_source": resolved_eeg_source,
            "fmri_source": resolved_fmri_source,
        }

    return subject_paths, {
        "eeg_source": resolved_eeg_source,
        "fmri_source": resolved_fmri_source,
    }


def extract_subject_info(subjects_paths: Dict, fixed_sampling_rate_hz: float) -> Dict[str, Dict[str, float]]:
    """Extract subject-specific information like TR and the common EEG sampling rate."""
    subject_dict: Dict[str, Dict[str, float]] = {}

    for subject_id, paths in subjects_paths.items():
        try:
            fmri_img = nib.load(paths["fmri"])
            zooms = fmri_img.header.get_zooms()
            tr = float(zooms[3])
            eeg_fs = float(fixed_sampling_rate_hz)
            subject_dict[subject_id] = {"TR": tr, "fs": eeg_fs}
            print(f"{subject_id}: TR={tr:.3f}s, EEG_fs={eeg_fs:.1f}Hz (fixed)")
        except Exception as exc:
            print(f"Error extracting TR for {subject_id}: {exc}")

    return subject_dict


def _extract_protocol_markers(raw) -> List[Tuple[float, str]]:
    """Return ordered protocol markers as (onset_seconds, kind)."""
    events, event_id = mne.events_from_annotations(raw)
    rest_event_ids = set()
    task_event_ids = set()
    for key, val in (event_id or {}).items():
        if key and isinstance(key, str):
            if "S 99" in key or "Stimulus/S 99" in key:
                rest_event_ids.add(val)
            if "S  2" in key or key.rstrip().endswith("S 2") or "Stimulus/S 2" in key:
                task_event_ids.add(val)

    markers: List[Tuple[float, str]] = []
    sfreq = raw.info["sfreq"]
    for event in events:
        if event[2] in rest_event_ids:
            markers.append((event[0] / sfreq, "rest"))
        elif event[2] in task_event_ids:
            markers.append((event[0] / sfreq, "task"))
    return markers


def load_crop_eeg(
    file_path: str,
    fs: float,
    task_duration: float = 20.0,
    expected_task_duration: Optional[float] = None,
):
    """Load an EEG file, crop to the task protocol, and resample to the target fs."""
    file_path_lower = file_path.lower()
    if file_path_lower.endswith(".set"):
        raw = mne.io.read_raw_eeglab(file_path, preload=True)
    elif file_path_lower.endswith(".vhdr"):
        raw = mne.io.read_raw_brainvision(file_path, preload=True)
    else:
        raise ValueError(f"Unsupported EEG file format for {file_path}")

    protocol_markers = _extract_protocol_markers(raw)
    if protocol_markers:
        start_time = protocol_markers[0][0]
        if protocol_markers[0][1] == "task":
            # Some recordings (e.g. sub-xp104 derivative EEG) are missing the first Rest marker
            # even though the data for that block is present. Recover the missing 20 s lead-in.
            start_time = max(0.0, start_time - task_duration)

        if expected_task_duration is not None:
            end_time = start_time + expected_task_duration
        else:
            end_time = protocol_markers[-1][0] + task_duration

        raw.crop(start_time, min(end_time, raw.times[-1]))

    if raw.info["sfreq"] != fs:
        raw.resample(fs)

    return raw


class fMRIDataset(Dataset):
    """Dataset for fMRI temporal blocks."""

    def __init__(self, fmri_path: str, num_slices: int, discard_initial_volumes: int = 0):
        self.fmri_path = fmri_path
        self.num_slices = num_slices
        self.fmri_data = nib.load(fmri_path).get_fdata()
        if discard_initial_volumes:
            if discard_initial_volumes >= self.fmri_data.shape[-1]:
                raise ValueError(
                    f"discard_initial_volumes={discard_initial_volumes} removes all timepoints for {fmri_path}"
                )
            self.fmri_data = self.fmri_data[..., discard_initial_volumes:]
        self.T = self.fmri_data.shape[-1]

    def __len__(self):
        return self.T - self.num_slices + 1

    def __getitem__(self, index: int):
        fmri_block = self.fmri_data[..., index:index + self.num_slices]
        return torch.tensor(fmri_block, dtype=torch.float32)


class EEGDataset(Dataset):
    """Dataset for fixed-length EEG windows."""

    def __init__(
        self,
        eeg_raw,
        fs: int,
        TR: float,
        chunk_len: int,
        signal_length_samples: int,
        fmri_window: int,
        stride: float = 1.0,
        num_channels: int = 30,
    ):
        self.fs = fs
        self.chunk_len = chunk_len
        self.TR = TR
        self.eeg_window = int(signal_length_samples)
        if self.eeg_window <= 0:
            raise ValueError(f"signal_length_samples must be positive, got {signal_length_samples}.")
        if self.eeg_window % self.chunk_len != 0:
            raise ValueError(
                f"signal_length_samples={self.eeg_window} must be divisible by chunk_len={self.chunk_len}."
            )
        self.fmri_window = fmri_window
        self.stride = int(round(stride * fs * TR))
        if self.stride <= 0:
            raise ValueError(f"Computed EEG stride must be positive, got {self.stride}.")

        full_data = eeg_raw.get_data()
        n_use = min(num_channels, full_data.shape[0])
        self.eeg_data = full_data[:n_use]
        self.n_channels, self.n_times = self.eeg_data.shape

        self.num_chunks = self.eeg_window // self.chunk_len
        if self.num_chunks % 2 != 0:
            raise ValueError(
                f"Number of chunks must be even for half-visible masking, got {self.num_chunks}."
            )
        self.num_windows = (self.n_times - self.eeg_window) // self.stride + 1

        self.masked_indices_per_window = None

    def __len__(self):
        return self.num_windows

    def __getitem__(self, index: int):
        start_sample = index * self.stride
        end_sample = start_sample + self.eeg_window
        eeg_window = self.eeg_data[:, start_sample:end_sample]
        eeg_window = zscore(eeg_window, axis=1)
        eeg_window = np.nan_to_num(eeg_window, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.tensor(eeg_window, dtype=torch.float32)


def load_subject_data(subjects_paths, subject_id, subject_info, test_subjects, **params):
    """Load EEG and fMRI datasets for a subject."""
    eeg_path = subjects_paths[subject_id]["eeg"]
    fmri_path = subjects_paths[subject_id]["fmri"]

    fs = subject_info[subject_id]["fs"]
    tr = subject_info[subject_id]["TR"]
    eeg_raw = load_crop_eeg(
        eeg_path,
        fs,
        task_duration=float(params.get("task_block_duration_s", 20.0)),
        expected_task_duration=params.get("expected_task_duration_s"),
    )

    eeg_params = {
        k: v for k, v in params.items()
        if k not in {
            "num_slices",
            "fmri_discard_initial_volumes",
            "task_block_duration_s",
            "expected_task_duration_s",
        }
    }
    eeg_dataset = EEGDataset(eeg_raw, fs, tr, **eeg_params)
    fmri_dataset = fMRIDataset(
        fmri_path,
        params["num_slices"],
        discard_initial_volumes=int(params.get("fmri_discard_initial_volumes", 0)),
    )
    if len(eeg_dataset) != len(fmri_dataset):
        raise ValueError(
            f"Alignment mismatch for {subject_id}: EEG windows={len(eeg_dataset)} "
            f"vs fMRI blocks={len(fmri_dataset)}"
        )
    return eeg_dataset, fmri_dataset


if __name__ == "__main__":
    feature_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(feature_root, "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    data_root = _resolve_path(feature_root, cfg.get("data_root", "Data/ds002336"))
    save_dir = _resolve_path(feature_root, cfg.get("save_dir", "processed_datasets"))

    subjects_ids = sorted(
        d for d in os.listdir(data_root)
        if d.startswith("sub-") and os.path.isdir(os.path.join(data_root, d))
    )
    task_schedule = _load_task_schedule(data_root)

    fixed_sampling_rate_hz = float(cfg.get("eeg", {}).get("fixed_sampling_rate_hz", 500.0))
    signal_length_samples = int(cfg.get("eeg", {}).get("signal_length", 2000))
    fmri_window_len = int(cfg.get("fmri", {}).get("time", 10))
    stride = 1

    params = {
        "num_slices": fmri_window_len,
        "chunk_len": int(cfg.get("eeg", {}).get("chunk_size", 100)),
        "signal_length_samples": signal_length_samples,
        "fmri_window": fmri_window_len,
        "stride": stride,
        "num_channels": int(cfg.get("eeg", {}).get("channels", 30)),
        "fmri_discard_initial_volumes": int(cfg.get("fmri_discard_initial_volumes", 0)),
        "task_block_duration_s": float(task_schedule["block_duration_s"]),
        "expected_task_duration_s": float(task_schedule["total_duration_s"]),
    }

    os.makedirs(save_dir, exist_ok=True)

    subjects_paths, source_info = find_subject_paths(
        data_root,
        subjects_ids,
        eeg_source=str(cfg.get("eeg_source", "auto_uniform")),
        fmri_source=str(cfg.get("fmri_source", "auto_uniform")),
    )
    print(f"Found {len(subjects_paths)} subjects with valid EEG and fMRI data.")

    if not subjects_paths:
        print("No valid subjects found. Please check your data paths and file structure.")
        print(f"Configured data_root: {data_root}")
        raise SystemExit(1)

    subject_info = extract_subject_info(subjects_paths, fixed_sampling_rate_hz)

    manifest = {
        "data_root": data_root,
        "save_dir": save_dir,
        "source_info": source_info,
        "task_schedule": task_schedule,
        "fixed_sampling_rate_hz": fixed_sampling_rate_hz,
        "signal_length_samples": signal_length_samples,
        "fmri_discard_initial_volumes": params["fmri_discard_initial_volumes"],
        "subjects": subjects_paths,
    }
    with open(os.path.join(save_dir, "preprocess_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    for sub_id in subjects_ids:
        if sub_id not in subject_info:
            print(f"Skipping {sub_id} due to missing information")
            continue

        print(f"Processing {sub_id}...")
        eeg_dataset, fmri_dataset = load_subject_data(subjects_paths, sub_id, subject_info, [], **params)

        eeg_path = os.path.join(save_dir, f"{sub_id}_eeg_dataset.pkl")
        fmri_path = os.path.join(save_dir, f"{sub_id}_fmri_dataset.pkl")

        with open(eeg_path, "wb") as f:
            pickle.dump(eeg_dataset, f)
        with open(fmri_path, "wb") as f:
            pickle.dump(fmri_dataset, f)

        print(f"Saved datasets for {sub_id}")

    print("Preprocessing complete!")
