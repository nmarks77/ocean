# Ocean

Row an old man and his wooden boat through an endless storm. Every wave near you is simulated water, not an animated surface. The hull floats on the water pressure, the oar blades push the water, and that push is what moves the boat and leaves the wake.

![An old man in a flat cap and worn coat rows a wooden boat towards a breaking wave, with a lighthouse on a rock behind it.](docs/rowing.jpg)

*Path traced in real time on an RTX 4090.*

| | |
| --- | --- |
| ![The old man seen from the stern seat, leaning forward with both oar handles, while a wave breaks behind the bow.](docs/stern.jpg) | ![He rests with lifted oars and looks out over the sea.](docs/rest.jpg) |
| ![At night he is a dark shape against moonlit clouds. The full moon draws a silver path on the water.](docs/moon.jpg) | ![He rows through a downpour. A wave breaks in front of the boat and the lighthouse fades into the rain.](docs/rain.jpg) |
| ![The boat from above, with foam along the hull and a white swirl where each oar left the water.](docs/wake.jpg) | ![Thick fog at dusk. The lighthouse is a dim shape with a warm glow at the top.](docs/fog.jpg) |

Ocean grew out of [Dam Break](https://github.com/nmarks77/dam-break) and is a step towards a game about a lighthouse keeper in a storm.

## Build and run

This is a Windows x64 source project.

- Use an NVIDIA RTX GPU. The build targets compute capability 8.9 (RTX 40 series) with `sm_89` machine code and `compute_89` PTX. Older GPUs need a different target in [environment.cmd](src/environment.cmd) and are untested. The default settings use about 3.4 GB of GPU memory, or 4.9 GB with Optimization and clouds on. Only an RTX 4090 has been tested.
- Install Visual Studio 2022 Build Tools with **Desktop development with C++**, the Windows SDK and the CUDA Toolkit. Tested with CUDA 12.6. Set `CUDA_PATH` if the toolkit is outside the default location.
- Get the [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) separately, with its Git LFS files, and review its license. Keep it outside this repository. The build needs it, even if you play with DLSS off.

From the repository root in **Command Prompt**:

```bat
set "DLSS_SDK=C:\SDKs\DLSS"
src\build.cmd
src\build\Ocean.exe
```

The build puts the models and the DLSS runtime files beside `Ocean.exe`.

## Controls

| Key | Action |
| --- | --- |
| **W A S D** | Row: ahead (where the bow points), turn, back. **W** with **A** or **D** rows on one side only. In the free camera, move over the water |
| **1** to **5** | Calm, Swell, Rough, Storm, Monster storm |
| **L** | Gray day, Dusk, Night |
| **K** | Volumetric clouds on or off |
| **M** | Moon at dusk and night: off, moon, big moon |
| **G** | Sea fog: off, light, thick |
| **V** | Rain: off, light, downpour |
| **O** | Optimization on or off. Much faster path tracing, see [Speed](#speed) |
| **C** | Camera: follow the boat, sit in the stern, look through the old man's eyes, free |
| Drag, scroll | Look around, change distance or height |
| **T**, **R** | Drop the boat again, start a new sea |
| **Space**, **Right arrow** | Pause, advance one step |
| **F** | Fine water around the boat: 8.3, 6.3 or 5 cm cells, or off |
| **Q** | Water quality everywhere: High, Ultra, Medium |
| **P** | Path tracing on or off |
| **N**, **B** | Samples per pixel (1 to 32), bounces (2 to 12) |
| **U**, **Y** | DLSS mode, Ray Reconstruction |
| **[** / **]** | Murkier or clearer water |
| **F11**, **F12**, **H** | Fullscreen, screenshot to Pictures, hide the text |

Hold **Shift** with **N**, **B** or **U** to step backwards.

## Speed

Measured on an RTX 4090 at 2560 x 1440 while rowing in the Rough setting. Path tracing uses DLSS Quality and Ray Reconstruction. Expect a few fps of difference between runs.

| Lighting | Fine water | Optimization off | Optimization on |
| --- | --- | ---: | ---: |
| Path tracing | 6.3 cm (default) | 24 fps | 38 fps |
| Path tracing, clouds | 6.3 cm | 26 fps | 38 fps |
| Path tracing | 5 cm | 21 fps | 34 fps |
| Path tracing off, DLSS off | 6.3 cm | 58 fps | 68 fps |

The first row was measured with version 1.9, the others with 1.6. The old man costs 1 to 3 fps while the camera follows the boat. The view through his eyes is slower, about 31 fps with Optimization. Clouds take about 0.5 ms per frame, rain about 0.5 ms and fog about 0.3 ms. The moon costs too little to tell apart from the difference between runs.

Optimization starts off. Press **O** to switch it on. It keeps the fine water only near the surface, skips empty air and models that a ray cannot hit, and runs the path tracer as a row of small programs instead of a big one. The light is the same, but the waves and spray around the boat do not match exactly.

## How it works

- **The sea** is the Dam Break FLIP solver rebuilt so that X and Z wrap. The simulated patch is about 40 x 40 m with 8.3 million particles. Farther out you see copies of the same patch fading into the weather. Wind waves push the water gently to keep a storm going.
- **The boat** is a solid inside the simulation. Pressure on the wood is all that lifts, tilts and slows it, and the same pressure pushes the water aside.
- **The old man** rows with the real stroke. Each frame his hands go to the oar handles, and his arms, back and legs follow. The graphics card bends his 467,000 triangles over 49 bones and refits the bounding boxes that rays search, so he is lit and mirrored like everything else.
- **The fine water** is a second, finer solver in an 8 m square that travels with the boat. Its rim is refilled from the sea on every step and its motion is handed back, so waves roll in and the wake rolls out.
- **The foam** near the boat is bubbles inside the water that light passes through.
- **The clouds** are a ray-marched layer between about 600 and 2200 m, lit by the sun or moon. Stronger storms close the sky. They are painted into a map of the whole sky, a sixteenth of it per frame. Water reflections and daylight read the same map, so clouds cost little.
- **The fog** lies on the water and drifts in banks. The lighthouse beams show up where they cross it.
- **The moon** stands to the left of the lighthouse. Clouds drift across it, glow at their edges and dim its light on the sea. It lights the foam, wood, fog and rain, and leaves a glittering path on the waves.
- **The rain** follows the wind, which gusts, turns and swirls. It crosses the sea in sheets and blows harder in a stronger storm. Wood and stone get dark and glossy when wet.
- **The renderer** marches rays through the 3-D water. The optional path tracer reuses samples between pixels and frames. See Lin et al., [Generalized Resampled Importance Sampling](https://research.nvidia.com/labs/rtr/publication/lin2022generalized/).

### Known limits

- The hull counts as closed up to the rail, so the boat cannot fill with water or sink.
- The wake fades when it leaves the 8 m square.
- The old man's face does not move, and his coat follows his bones instead of the wind.
- The torn pattern in thin foam and the finest wind ripples are drawn on top of the simulation.
- The lighthouse stays on the horizon. You cannot reach it, and waves pass through its shore.
- The moon does not move across the sky or change its phase.
- Rain does not push the water or fill the boat, and the wind does not push the boat.
- There is no sound.
- Reflections see a smooth fog without its banks.

This is a visual simulation, not a tool for engineering or navigation.

## Models

The boat, lighthouse and island are in [models](models) as `.glb` files with their Blender sources. The old man is a `.glb` only, with his skeleton and in his seated coat. To change one, export it from Blender under the same name and build again. The boat needs a closed mesh with `Physics` in its name, the lighthouse needs an empty called `Lamp_Centre`, and the old man needs his bones under their present names. Textures must be square, 4096 or smaller, in powers of two.

## Source guide

- [sea.cu](src/sea.cu), [relax.cuh](src/relax.cuh): the water solver and its pressure solve.
- [zone.cuh](src/zone.cuh): the fine water that travels with the boat.
- [coupling.cuh](src/coupling.cuh), [hull.h](src/hull.h), [boat.h](src/boat.h): the hull, the oars and how they trade forces with the water.
- [keeper.h](src/keeper.h): the old man's skeleton, worked out from the oars.
- [view.cu](src/view.cu), [surface.cuh](src/surface.cuh), [shade.cuh](src/shade.cuh): the water surface and the fast renderer.
- [clouds.cuh](src/clouds.cuh), [weather.h](src/weather.h): clouds, fog and their light.
- [moon.cuh](src/moon.cuh): the moon, its halo and the stars.
- [rain.cuh](src/rain.cuh), [drops.cuh](src/drops.cuh): the wind, the rain and the drops on the lens.
- [path.cuh](src/path.cuh), [scene.cuh](src/scene.cuh): the path tracer and the models.
- [dlss.cpp](src/dlss.cpp), [ngx.cpp](src/ngx.cpp): the DLSS adapter.
- [timing.h](src/timing.h): times each stage for `--bench --profile`.

`src\build\Ocean.exe --check --report check.txt` runs the built-in checks for every storm level, water quality and light setting. It takes a few minutes.

## License

The original project code, models and documentation use the [MIT License](LICENSE). This repository contains no third-party SDKs, runtime DLLs or prebuilt executables. External dependencies retain their own licenses. The old man's body started from the base mesh of [MakeHuman](http://www.makehumancommunity.org), which is CC0. Before distributing a compiled build, review NVIDIA's redistribution, notice and attribution terms.
