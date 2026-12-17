CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset VIRTUAL_ENV
export PYTHONNOUSERSITE=1
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}"
export HF_HOME="$CODE_ROOT/.cache/hf"
export TORCH_HOME="$CODE_ROOT/.cache/torch"
export XDG_CACHE_HOME="$CODE_ROOT/.cache/xdg"
export MPLCONFIGDIR="$CODE_ROOT/.cache/mpl"
export PIP_CACHE_DIR="$CODE_ROOT/.cache/pip"
export TOKENIZERS_PARALLELISM=false
PYTHON="$CODE_ROOT/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON="$CODE_ROOT/.venv/Scripts/python"

experiment_args() {
    case "$1" in
        exp1) ARGS=(--image-root "${ISIC_IMAGES:-}" --mask-root "${IMA_MASKS:-}" --ink-root "${INK_MASKS:-}") ;;
        exp2) ARGS=(--siim-root "${SIIM_ROOT:-}") ;;
        exp3) ARGS=(--image-root "${NIH_IMAGES:-}") ;;
    esac
    ARGS=(--experiment "$1" --device cuda --data-root "${DATA_ROOT:-$CODE_ROOT/data}" "${ARGS[@]}")
}
