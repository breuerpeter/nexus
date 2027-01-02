#!/usr/bin/env bash
# Run the full Astro Max RL example end-to-end and emit the recordings + regression stats.
# Runner-agnostic (like evaluate_examples.py): needs a CUDA host with `uv` — no Docker, no Isaac Sim. The plant
# parity test, training and the recording run **kitless on the host** in the separate `nexus-rl` uv project (Isaac
# Lab on the Newton backend, its own venv, installed from its lock by `uv sync --locked --project nexus-rl`). The
# parity test runs beside training, and the fresh export deploys on standalone Newton in the core venv,
# concurrently with the recording. The gpu-rl workflow calls this via gpu-runner.yml; it runs check_rl_stats.py
# at the end.
#
# Env (all optional): REPO (repo root), VEHICLE_USD (auto-resolved if unset), OUT (artifact dir),
#   ENVS, ITERS, SEED, UPLOAD=1 (S3-upload .rrds).
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUT="${OUT:-$REPO/.rl-artifacts}"
# 500 iters: on the articulated plant, training first reaches hover success 0.9 at iterations 202 to 274
# over seeds 42 to 49, and at 300 one seed of the 8 stalled at 0.21. At 500 all 8 passed, at 0.99 to 1.0.
ENVS="${ENVS:-2048}"; ITERS="${ITERS:-500}"; SEED="${SEED:-42}"
mkdir -p "$OUT"

# Resolve the Astro Max USD into the asset cache if not supplied (so the GPU caller is a one-liner);
# passed to the RL scripts as --vehicle_usd (VEHICLE_USD pre-seeds it, e.g. a local unpublished asset).
if [ -z "${VEHICLE_USD:-}" ]; then
  VEHICLE_USD="$(cd "$REPO" && uv run --locked --extra policy python -c \
    "from nexus_uav._src.config import LaunchConfig, resolve; print(resolve(LaunchConfig().set_vehicle('astro_max_base').set_scene('empty')).vehicle_usd_path)")"
fi

echo "===== PLANT PARITY + TRAIN (concurrent, host, kitless, nexus-rl project) ====="
# `uv sync --locked --project nexus-rl` installs Isaac Lab on the Newton backend from nexus-rl/uv.lock
# (own venv, no container); a stale lock fails here instead of being re-locked. Both runs below then share
# that environment and neither syncs it.
( cd "$REPO" && uv sync --locked --project nexus-rl && (
  uv run --no-sync --project nexus-rl python -c "import usdex.core; from pxr import Plug, Sdf, Usd, UsdGeom, UsdPhysics, Vt" 2>/dev/null ||
  uv sync --locked --project nexus-rl --reinstall-package usd-exchange
) )
# The RL task and the core fly one plant: tests/examples/test_rl_plant_parity.py needs Isaac Lab, which only
# the nexus-rl environment holds, so the core's suites skip it and this leg runs it. It reads nothing training
# writes, so the two share the box.
( cd "$REPO" && uv run --no-sync --project nexus-rl \
    pytest -q -n 0 -p no:cacheprovider --require gpu \
    tests/examples/test_rl_plant_parity.py tests/examples/test_rl_forest_avoidance.py \
    tests/examples/test_rl_dr_curriculum_gpu.py tests/examples/test_rl_action_modes_gpu.py ) &
parity=$!
# The trained checkpoints land under --log_dir; record_demo replays them.
( cd "$REPO" && uv run --no-sync --project nexus-rl python nexus-rl/scripts/rsl_rl/train.py \
    --num_envs "$ENVS" --max_iterations "$ITERS" --seed "$SEED" --save_interval 10 \
    --vehicle_usd "$VEHICLE_USD" \
    --log_dir "$OUT/rl" --stats_json "$OUT/train_stats.json" ) &
train=$!
parity_rc=0; train_rc=0
wait "$parity" || parity_rc=$?
wait "$train" || train_rc=$?
if [ "$parity_rc" != 0 ] || [ "$train_rc" != 0 ]; then
  echo "plant parity exit $parity_rc, train exit $train_rc"
  exit 1
fi

echo "===== RECORD THE SWARM + DEPLOY THE FRESH POLICY (concurrent, host) ====="
# Both read only the checkpoints training wrote and neither waits on the other, so they share the
# box. The swarm recording replays the checkpoints on Isaac Lab. The examples evaluation harness
# flies the fresh export on standalone Newton as goto_policy_fresh, recording the .rrd and scoring
# it (pose APE, tracking error, RTF, control-loop throughput) with every number reported and none
# gated: the flight is one draw from a training that is not reproducible, so it fails only when the
# export does not fly. The hosted policy's flight, the exact deploy gate, rides the gpu-examples
# leg. --upload publishes the .rrd and the bench entries.
( cd "$REPO" && uv run --locked --project nexus-rl python nexus-rl/scripts/rsl_rl/record_demo.py \
    --log_dir "$OUT/rl" --out "$OUT/astromax_rl.rrd" --vehicle_usd "$VEHICLE_USD" ) &
record=$!
uv run --locked --group ci --extra policy \
  python "$REPO/scripts/ci/evaluate_examples.py" --only goto_policy_fresh --out "$OUT" \
  --policy "$OUT/rl/exported/policy.pt" \
  $([ "${UPLOAD:-0}" = 1 ] && echo --upload) &
deploy=$!
record_rc=0; deploy_rc=0
wait "$record" || record_rc=$?
wait "$deploy" || deploy_rc=$?
if [ "$record_rc" != 0 ] || [ "$deploy_rc" != 0 ]; then
  echo "record_demo exit $record_rc, goto_policy_fresh exit $deploy_rc"
  exit 1
fi

echo "===== REGRESSION CHECK (train) ====="
# The learning metrics gate with a margin; the wall-clock stats print and never gate.
python3 "$REPO/scripts/ci/check_rl_stats.py" --train-stats "$OUT/train_stats.json"

if [ "${UPLOAD:-0}" = 1 ]; then
  echo "===== UPLOAD (training swarm recording; via the runner's instance profile) ====="
  : "${NEXUS_BUCKET:?UPLOAD=1 needs NEXUS_BUCKET: the artifacts bucket to write to}"
  aws s3 cp "$OUT/astromax_rl.rrd" "s3://$NEXUS_BUCKET/public/ci/logs/astromax_rl.rrd" \
    --content-type application/octet-stream --cache-control max-age=300
fi

# Every check passed, so the swarm recording leaves the GitHub artifact: nothing reads a green run's
# there. A failed step exits above and keeps it, and the harness keeps goto_policy_fresh.rrd when
# that flight is red.
rm -f "$OUT/astromax_rl.rrd"

echo "artifacts in $OUT: train_stats.json, goto_policy_fresh/goto_policy.{json,npz}, benchmark.json"
