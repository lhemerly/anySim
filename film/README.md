# Physics in parallel

[Watch on GitHub Pages](https://lhemerly.github.io/anySim/#film) · [Start at the speedups](https://lhemerly.github.io/anySim/#speedups) · [Download the film](https://lhemerly.github.io/anySim/media/anysim.mp4) · [English captions](../site/media/anysim.en.vtt)

This 102-second film uses [Bloodshot](https://github.com/anomalyco/bloodshot/tree/db07b3c6c721644742b607ff9e438999d1574cc8) to draw the scenes, animate the camera, lay out the charts and mix narration with procedural contact sounds. [The recorder](capture.blood) reads ordinary anySim buffers through the public Blood API. The [film](shot/main.blood) runs in its own Bloodshot checkout. The simulator has no video, speech or benchmark-adapter dependency.

## What you see

| Time | Data behind the picture |
| --- | --- |
| 0:00 | [Rack](../src/environments.blood) with velocity randomization. One break in detail, then eight of the 16 recorded worlds. |
| 0:14 | [Pace](../examples/pace/task.glsl) with eight commands and 26 inputs. The curves and bars show recorded speed, commands and reward. An episode can reset after a fall. |
| 0:29 | Three camera passes from the same push scene and viewpoint, with RGB, depth and body IDs. |
| 0:37 | One saved push state, 64 constant-action probes and a 32-step horizon. The fan traces the pusher. The sphere and box then follow the actual closed-loop planner, which commits one step at a time. |
| 0:52 | The same CartPole start with zero input and [a PPO policy](../results/ppo/cartpole-42.json), then [evaluation of that policy](../results/ppo/eval-cartpole-42.json) across 65,536 fresh starts. A single training seed, 42, is shown. |
| 1:10 | The formation illustrates 24 sampled worlds. The million-walker count comes from a [separate Radeon run](../results/scale/pace.json) with a programmed gait. |
| 1:21 | [Tesla T4 study](../benchmarks/colab/REPORT.md). The two animations use anySim’s saved world 0 from the study. The cart balance benchmark uses its own feedback controller, separate from the earlier PPO demonstration. |

The replay illustrations use recorded rigid transforms with interpolation between samples. The framing, materials, grid, UI and slow motion are for clarity. Rendering is outside the timed intervals. The speedups use the [unrounded median rates](../benchmarks/colab/results/throughput.csv) of the five primary configurations. The denominator is the fastest other primary configuration on each task. The numbers describe throughput under the study’s settings. They do not establish solver equivalence.

## Build the film on Linux

The video, captions and poster ship with the site. Building the site alone requires no film tooling. To regenerate, start at the anySim repository root with its normal [build prerequisites](../README.md#run-it), a Vulkan device, Bash, jq, FFmpeg with libx264 and ffprobe. Use the [Bloodshot Linux prerequisites](https://github.com/anomalyco/bloodshot/blob/db07b3c6c721644742b607ff9e438999d1574cc8/docs/setup.md#linux-headless), including wgpu-native 29.0.1.1. Set `WGPU_HOME` if that installation is outside the default location.

```sh
export BLOODSHOT_ROOT="$(mktemp -d)/bloodshot"
git clone https://github.com/anomalyco/bloodshot.git "$BLOODSHOT_ROOT"
git -C "$BLOODSHOT_ROOT" checkout --detach db07b3c6c721644742b607ff9e438999d1574cc8
(cd "$BLOODSHOT_ROOT" && ./scripts/bloodshot setup)
bash site/build.sh
bash film/capture.sh
bash film/stage.sh
(
  cd "$BLOODSHOT_ROOT"
  export BLOOD_BIN="$PWD/.toolchain/blood-0.0.23-f3fc22cb0/bin/blood"
  export BLOOD_STD_STORE="$(dirname "$BLOOD_BIN")/std-store"
  export BLOOD_TOOLCHAIN=local
  ./scripts/bloodshot verify anysim_intro --json
  ./target/anysim_intro --still target/anysim/poster.png --at f5990
  ./target/anysim_intro --render target/anysim/master.mp4 --backend ffmpeg --crf 14
  ./scripts/bloodshot qa --audio target/anysim/voiceover.wav --json
)
bash film/encode.sh
bash film/qa.sh
bash site/build.sh
```

The first site build extracts the original T4 frame data from the checked-in reports. The recorder uses Blood 0.0.25 in a temporary workspace. Staging copies only the film into the dedicated Bloodshot checkout, which uses its own 0.0.23 toolchain. The staged scene checks input sizes and rejects non-finite poses. [Evidence checks](evidence.sh) verify the displayed results before staging and delivery. The capture does no timing trials. Videos rebuilt on another GPU can vary slightly.

[Voice clips](voice/) are the original locally synthesized narration, saved as 24 kHz mono FLAC. The voice is Kokoro `af_heart` at 1.07 speed. [Pronunciation text](narration.json) spells out some acronyms. The staged film uses the recorded clips directly, so it needs no model download. [Encoding](encode.sh) adds streaming metadata, chapter timestamps and a selectable subtitle track. The site also serves WebVTT for browser captions.

The [delivery check](qa.sh) scans the actual MP4 with Bloodshot, including its small-patch flash check, and analyzes the decoded AAC. The full report is written to `build/film/delivery.json`. The close-up walk plays in slow motion so that each hip and knee movement is easier to follow. Explanatory holds and localized motion can appear in the scanner’s advisory list of low-motion spans.

## Transcript

**0:00** One shot. Change the starting velocity just a little, and the balls scatter differently.

**0:06** With anySim, all those worlds can run at once. Blood sets up the scene. Vulkan advances the physics on your GPU.

**0:14** Take this robot. Eight motors drive its hips and knees. At each step, it gets a reward for walking at the target speed.

**0:22** The simulator can read the state, apply a control, score the result, and reset a fallen robot, all on the same chip.

**0:29** An agent can also see the scene in three ways. Color, distance from the camera, and a separate label for each object.

**0:37** Now freeze the scene just before a push. From that exact state, the planner tries sixty-four actions in parallel, looking thirty-two steps ahead.

**0:46** It takes the first step of the best plan. Then it plans again, until the box reaches the target.

**0:52** For reinforcement learning, watch the angle of these poles. With no control, the pole on the left tips past the limit. On the right, a policy trained with PPO keeps it balanced.

**1:03** On more than sixty-five thousand fresh starts, this policy reached the full five hundred steps every time.

**1:10** How many robots fit on one GPU? In a separate test, one Radeon ran over a million walkers, each taking five hundred and ninety-four steps with a hand-coded gait.

**1:21** On a Tesla T4, we tested 4,096 worlds at once.

**1:26** For cart balance, anySim delivered over six times the throughput of MuJoCo Warp.

**1:32** For the walking robot, it ran over fifteen times as many steps per second as Genesis in performance mode.
