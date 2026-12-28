# The anySim benchmark explorer

[Open the site](https://lhemerly.github.io/anySim/) · [Tesla T4](https://lhemerly.github.io/anySim/?gpu=t4&scene=gait) · [Radeon](https://lhemerly.github.io/anySim/?gpu=radeon&scene=gait) · [Evidence archive](https://github.com/lhemerly/anySim/releases/tag/v0.1.0)

The page follows `blood guide ui` for web apps. [bench.blood](bench.blood) defines the Slab model, view and update function. The official [Blood Wasm wrapper](https://github.com/anomalyco/blood/blob/v0.0.25/tools/ui-preview/frame.blood) runs the app through `ui.web.Surface<Msg>`. The controller owns the device, environment, batch, metric, reference, probe, playback speed, play state and overlay visibility. These choices come from `ui.kit` radio groups and switches.

The [browser adapter](controls.mjs) reads the surface’s accessibility tree and forwards press events to Blood using 64-bit control IDs. The DOM handles responsive layout, URL state and accessible form inputs. [player.mjs](player.mjs) projects recorded world-space centers and quaternions onto a canvas. The floor grid, hardware details, highlights and shadows are visual aids. The native simulator stays in Blood and Vulkan.

## Local build

Run from the repository root with Blood 0.0.25, Git, rsync, a working Wasm linker and Node.js 22 or later.

```sh
bash site/build.sh
python3 -m http.server 8231 --bind 127.0.0.1 --directory build/pages
```

Open [localhost](http://127.0.0.1:8231/). Any static server with `.mjs` support works. The build checks out the pinned Blood source under the user cache for the Wasm host. To use an existing clean checkout of v0.0.25, supply the absolute path in `BLOOD_SOURCE`. The web view builds in Blood’s separate preview workspace. The site package boundary keeps browser dependencies out of the native simulator.

[pack.mjs](pack.mjs) checks the data embedded in each offline dashboard against its summary and validates the 70 primary 4,096-world results. It copies just the selected primary replay sets into 14 files. The browser loads one scene at a time. It does not run physics benchmarks. [test.mjs](test.mjs) exercises the compiled controller with both motion preferences. Both checks run automatically during the site build.

For the optional browser check, use a test environment containing `playwright-core` and set `CHROMIUM` to a Chromium executable. The check reads the local build to verify all displayed rates, peak times, distances, hardware switches, deep links and mobile layout.

```sh
node site/check-browser.cjs http://127.0.0.1:8231/
node site/check-browser.cjs https://lhemerly.github.io/anySim/
```

GitHub Pages serves the contents of `build/pages` from the root of the separate `gh-pages` branch. The distribution includes the Blood [MIT license](https://github.com/anomalyco/blood/blob/v0.0.25/LICENSE) and third-party notices. The local Latin fonts come from Fontsource 6.0.1 with the SIL Open Font License for [Inter](fonts/Inter-OFL.txt) and [IBM Plex Mono](fonts/Plex-OFL.txt).
