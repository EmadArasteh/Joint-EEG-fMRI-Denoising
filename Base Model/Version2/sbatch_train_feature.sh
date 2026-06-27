#!/bin/bash
#SBATCH --job-name=eeg_fmri_feature_train0
#SBATCH --account=def-mmckeown_gpu
#SBATCH --partition=gpubase_bygpu_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --time=3-00:00:00
#SBATCH --chdir=/scratch/earasteh/EEG_fMRI_denoising/Base\ Model/Version2
#SBATCH --output=/scratch/earasteh/EEG_fMRI_denoising/Base\ Model/Version2/logs/train_feature_%j.out
#SBATCH --error=/scratch/earasteh/EEG_fMRI_denoising/Base\ Model/Version2/logs/train_feature_%j.err

PROJECT_DIR_DEFAULT="/scratch/earasteh/EEG_fMRI_denoising/Base Model/Version2"
LOG_DIR_DEFAULT="$PROJECT_DIR_DEFAULT/logs"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
SMOKE_TEST=0
BATCH_SIZE_SET=0
DEFAULT_BATCH_SIZE="${TRAIN_BATCH_SIZE:-80}"
PY_ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--smoke-test" ]; then
    SMOKE_TEST=1
    continue
  fi
  if [ "$arg" = "--batch-size" ]; then
    BATCH_SIZE_SET=1
  fi
  case "$arg" in
    --batch-size=*)
      BATCH_SIZE_SET=1
      ;;
  esac
  PY_ARGS+=("$arg")
done

if [ "$BATCH_SIZE_SET" -eq 0 ]; then
  PY_ARGS+=("--batch-size" "$DEFAULT_BATCH_SIZE")
fi

# If this wrapper is run directly (or via "bash ..."), submit it to Slurm
# instead of running the training on the login node.
if [ -z "${SLURM_JOB_ID:-}" ]; then
  mkdir -p "$LOG_DIR_DEFAULT"
  cd "$PROJECT_DIR_DEFAULT"
  export PROJECT_DIR="$PROJECT_DIR_DEFAULT"
  exec sbatch \
    --chdir="$PROJECT_DIR_DEFAULT" \
    --output="$LOG_DIR_DEFAULT/train_feature_%j.out" \
    --error="$LOG_DIR_DEFAULT/train_feature_%j.err" \
    "--export=ALL,PROJECT_DIR=$PROJECT_DIR_DEFAULT" \
    "$SCRIPT_PATH" "$@"
fi

set -e
# Jobs submitted with plain "sbatch /path/to/script.sh" run a Slurm spool copy,
# so BASH_SOURCE[0] is not a reliable way to find the project directory.
PROJECT_DIR="${PROJECT_DIR:-$PROJECT_DIR_DEFAULT}"
if [ ! -d "$PROJECT_DIR" ] || [ ! -w "$PROJECT_DIR" ]; then
  PROJECT_DIR="$PROJECT_DIR_DEFAULT"
fi
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
LOG_DIR="$PROJECT_DIR/logs"
cd "$PROJECT_DIR"
mkdir -p "$LOG_DIR"

EXPECTED_STDOUT="$LOG_DIR/train_feature_${SLURM_JOB_ID}.out"
EXPECTED_STDERR="$LOG_DIR/train_feature_${SLURM_JOB_ID}.err"
if [ ! -e "$EXPECTED_STDOUT" ] && [ ! -e "$EXPECTED_STDERR" ]; then
  exec > >(tee -a "$EXPECTED_STDOUT") 2> >(tee -a "$EXPECTED_STDERR" >&2)
fi

# Use writable dirs for matplotlib/fontconfig (compute node home may be read-only)
export MPLCONFIGDIR="${MPLCONFIGDIR:-$LOG_DIR/mpl_config}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOG_DIR/cache}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
# Reduce CUDA fragmentation to avoid OOM (see PyTorch memory management docs)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Job started at $(date)"
echo "Running on $(hostname)"
echo "Project dir: $PROJECT_DIR"
echo "Script path seen by shell: ${BASH_SOURCE[0]}"
echo "Slurm submit dir: ${SLURM_SUBMIT_DIR:-<unset>}"
if [ "$BATCH_SIZE_SET" -eq 0 ]; then
  echo "Using default train batch size override: $DEFAULT_BATCH_SIZE"
else
  echo "Using user-provided train batch size override."
fi
nvidia-smi || true

PYTHON_BIN="$PROJECT_DIR/venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "No venv found; creating $PROJECT_DIR/venv ..."
  python3 -m venv "$PROJECT_DIR/venv"
fi
PYTHON_BIN="$PROJECT_DIR/venv/bin/python"

if ! "$PYTHON_BIN" -c "import numpy, torch, yaml" 2>/dev/null; then
  echo "ERROR: $PYTHON_BIN is missing required packages."
  echo "Install dependencies into $PROJECT_DIR/venv before submitting this job."
  exit 1
fi

echo "Python: $PYTHON_BIN"
"$PYTHON_BIN" -c "import sys, numpy, torch, yaml; print('Executable:', sys.executable); print('numpy', numpy.__version__); print('torch', torch.__version__); print('yaml', yaml.__version__)"
if [ "$SMOKE_TEST" -eq 1 ]; then
  echo "Smoke test requested; verified log directory, runtime paths, venv, and Python imports."
  echo "Smoke test finished at $(date)"
  exit 0
fi

"$PYTHON_BIN" "$PROJECT_DIR/src/main.py" "${PY_ARGS[@]}"

echo "Job finished at $(date)"
