set -e -o pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$CODE_ROOT"
mkdir -p results/logs
for exp in ${EXPERIMENTS:-exp1 exp2 exp3}; do
    experiment_args "$exp"
    if [ "$exp" = exp2 ]; then
        for rates in "0.9 0.1" "0.75 0.25" "0.5 0.5"; do
            name="exp2_${rates// /_}"
            "$PYTHON" main.py "${ARGS[@]}" --old-cue-rates $rates --output_dir "results/$name" "$@" 2>&1 | tee -a "results/logs/$name.log"
        done
    else
        "$PYTHON" main.py "${ARGS[@]}" --output_dir "results/$exp" "$@" 2>&1 | tee -a "results/logs/$exp.log"
    fi
done
