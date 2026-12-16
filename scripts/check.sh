set -o pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$CODE_ROOT"
mkdir -p results/logs
summary=""
status=0
for exp in ${EXPERIMENTS:-exp1 exp2 exp3}; do
    experiment_args "$exp"
    if "$PYTHON" main.py "${ARGS[@]}" --stage check "$@" 2>&1 | tee "results/logs/check_$exp.log"; then
        summary+="$exp: READY, estimated full run $(grep -o 'about [0-9.]* h' "results/logs/check_$exp.log" | tail -1)"$'\n'
    else
        summary+="$exp: NOT READY, see results/logs/check_$exp.log"$'\n'
        status=1
    fi
done
printf '\n%s' "$summary"
exit $status
