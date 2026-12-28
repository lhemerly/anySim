#!/usr/bin/env bash
# Stop before rendering if the study, baseline selection or claims have changed.
set -euo pipefail
cd "$(dirname "$0")/.."
jq -e '
  def compare($scene; $peer; $fast; $other; $multiple):
    [ .throughput[] | select(.worlds == 4096 and .scene == $scene)
      | select(.engine as $e | ["anysim", "mujoco", "mjwarp", "genesis", "genesis-perf"] | index($e)) ] as $rows |
    ($rows | map(select(.engine == "anysim")) | .[0].median_steps_s) as $rate |
    ($rows | map(select(.engine != "anysim")) | max_by(.median_steps_s)) as $base |
    ($rows | length) == 5 and
    ($rows | all(.intervals == 128 and .substeps == 4 and .iterations == 8 and .measured_samples == 9)) and
    $base.engine == $peer and ($rate | round) == $fast and ($base.median_steps_s | round) == $other and
    ((100 * $rate / $base.median_steps_s) | round) == $multiple;
  .complete and
  compare("stabilize"; "mjwarp"; 27382173; 4239751; 646) and
  compare("gait"; "genesis-perf"; 4980756; 327000; 1523)
' benchmarks/colab/results/summary.json >/dev/null
jq -e '
  .zero.worlds == 65536 and .trained.worlds == .zero.worlds and .zero.seed == .trained.seed and
  .zero.seed == 89173 and (.zero.mean_length * 100 | round) == 3971 and
  .trained.mean_length == 500 and .trained.timed_out == 65536 and .trained.terminated == 0
' results/ppo/eval-cartpole-42.json >/dev/null
jq -e '
  (.adapter.name | contains("RX 6600 XT")) and .control == "inline" and
  .last_rollout.worlds == 1048576 and .last_rollout.min_elapsed == 594 and
  .last_rollout.max_elapsed == 594 and .last_rollout.restarts_since_seed == 0 and
  .last_rollout.faulted_worlds_since_reset == 0
' results/scale/pace.json >/dev/null
printf 'Verified both T4 ratios, PPO evaluation and Radeon walker count.\n'
