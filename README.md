# Ocean

Row an old man and his wooden boat through an endless storm to his lighthouse, tie up at the landing, and walk up the steps to the door. Every wave near you is simulated water, not an animated surface. The hull floats on the water pressure, the oar blades push the water, and that push is what moves the boat and leaves the wake.

**Engine: none. It's CUDA.** The water, the boat physics, the light and the sound are written from scratch. NVIDIA's DLSS sharpens the picture.

![An old man rows his boat to a stone landing at golden hour. Two ropes pull it alongside, below the steps that lead up to the lighthouse.](docs/landing.webp)

*Home at last ([watch it in full](docs/landing.mp4)). The water really flows around the rock, and the ropes hold a boat that floats on it. A small autopilot steers here, with the same oars you get. Filmed frame by frame on an RTX 4090.*

**Turn your sound on:** [the storm, with sound](docs/storm_sound.mp4). There is no recording in this game, not even a wave. Everything you hear is worked out while it happens. This one was rendered slowly on a processor, so listen more than you look: the game itself is sharper. The other films are silent.

![A lighthouse on a rocky island in a storm at golden hour. Waves break on the cliff below it, throw spray up the rock and pour back between the boulders.](docs/surf.webp)

*56 million simulated particles breaking on a photoscanned rock ([watch it in full](docs/surf.mp4)). This is the finest of the five surf settings, filmed frame by frame on an RTX 4090. It plays at about 11 fps there. The cheap setting plays at about 29.*

![An old man rows a wooden boat over storm waves at dusk. Under a dark ceiling of cloud, towers of cloud glow red at the horizon behind a lighthouse, and lightning goes off inside one of them.](docs/storm.webp)

*Path traced in real time on an RTX 4090, with Extreme clouds. Watch it in full: [dusk](docs/storm.mp4), [moonlit night](docs/night.mp4). These two films and some of the pictures below are from before version 2.1 and show the old island.*

| | |
| --- | --- |
| ![The old man stands on the landing in the sun, between worn stone steps and his green rowboat. White cloud towers line the horizon.](docs/ashore.jpg) | ![Wide stone steps in the rain, seen from up close. Water stands in the hollows of the top step and the stone is dark and glossy.](docs/wet_steps.jpg) |
| ![The boat lies tied up at the landing by day. The old man sits in it below a long flight of steps, the cottage and the foot of the lighthouse.](docs/landing_day.jpg) | ![Tied up at golden hour. A wave bends around the rocks behind the bow, in front of glowing cloud towers.](docs/landing_dusk.jpg) |
| ![In a storm the boat lies in calm water behind the rock while waves break white on the boulders to the left.](docs/landing_storm.jpg) | ![He rests with lifted oars and looks out over the sea.](docs/rest.jpg) |
| ![Golden light from the side falls on the cliff, the cottage and the landing steps. Surf breaks against the wall below.](docs/surf_dusk.jpg) | ![He rows in golden light towards a breaking wave. The lit lighthouse stands on its island behind it.](docs/rowing_dusk.jpg) |
| ![The lighthouse and cottage on their cliff at dusk, dark against glowing clouds. The lamp is lit and stone steps lead down to the water.](docs/island_dusk.jpg) | ![The island by day through a long lens: a rocky cliff with grass on top, boulders around it, and steps that end in the waves.](docs/island_day.jpg) |
| ![The old man from the stern seat at dusk, dark against an orange horizon with red cloud towers.](docs/dusk.jpg) | ![By day the sun lights the lighthouse. White cloud towers stand along the horizon below a layer of low cloud.](docs/day.jpg) |
| ![At night the moon stands between low clouds and cloud towers with bright rims, and draws a silver path on the sea.](docs/night.jpg) | ![He rows through a downpour. A wave breaks in front of the boat and the lighthouse fades into the rain.](docs/rain.jpg) |
| ![He rows towards a breaking wave on a gray day, with the lighthouse on its rock behind it.](docs/rowing.jpg) | ![The old man seen from the stern seat, leaning forward with both oar handles, while a wave breaks behind the bow.](docs/stern.jpg) |
| ![The boat from above, with foam along the hull and a white swirl where each oar left the water.](docs/wake.jpg) | ![Thick fog at dusk. The lighthouse is a dim shape with a warm glow at the top.](docs/fog.jpg) |
| ![At night he is a dark shape against moonlit clouds. The big moon draws a silver path on the water.](docs/moon.jpg) | |

Ocean grew out of [Dam Break](https://github.com/nmarks77/dam-break) and is a step towards a game about a lighthouse keeper in a storm.

## Build and run

This is a Windows x64 source project.

- Use an NVIDIA RTX GPU. The build targets compute capability 8.9 (RTX 40 series) with `sm_89` machine code and `compute_89` PTX. Older GPUs need a different target in [environment.cmd](src/environment.cmd) and are untested. The default settings use about 4.7 GB of GPU memory, or 6.7 GB with Optimization and Extreme clouds on. Close to the island add about 1.5 GB. Only an RTX 4090 has been tested.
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
| **W A S D** | Row: ahead (where the bow points), turn, back. **W** with **A** or **D** rows on one side only. Hold **Shift** to pull as hard as he can. On foot, walk where the camera looks, faster with **Shift**. In the free camera, move over the water, right up to the island |
| **E** | Tie up when you are close to the landing. Once the boat lies at the stones, climb out. Back at the boat, get in again. Rowing casts off |
| **1** to **5** | Calm, Swell, Rough, Storm, Monster storm |
| **L** | Gray day, Dusk, Night |
| **K** | Clouds: off, a layer of clouds, or Extreme: cloud towers on the horizon, a real sun and lightning |
| **J** | Sun and moon behind the lighthouse, or off to the side so that they light the front of the island |
| **X** | Surf at the island: off, on, or real water in cells of 17, 12.5 or 8.3 cm. See [Surf](#surf). Close to the island there is always real water |
| **M** | Moon at dusk and night: off, moon, big moon. With Extreme clouds it comes out at night only |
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
| **Z**, **-** / **+** | Sound on or off, volume |
| **I** | Gulls on or off |
| **F11**, **F12**, **H** | Fullscreen, screenshot to Pictures, hide the text |

Hold **Shift** with **N**, **B** or **U** to step backwards.

## Speed

Measured on an RTX 4090 at 2560 x 1440 while rowing in the Rough setting. Path tracing uses DLSS Quality and Ray Reconstruction. Expect a few fps of difference between runs.

| Lighting | Fine water | Optimization off | Optimization on |
| --- | --- | ---: | ---: |
| Path tracing | 6.3 cm (default) | 24 fps | 38 fps |
| Path tracing, clouds | 6.3 cm | 26 fps | 38 fps |
| Path tracing, Extreme clouds | 6.3 cm | 21 fps | 35 fps |
| Path tracing | 5 cm | 21 fps | 34 fps |
| Path tracing off, DLSS off | 6.3 cm | 58 fps | 68 fps |

The first row was measured with version 1.9, Extreme clouds with 2.0 and the others with 1.6. The scanned island in 2.1 adds about 0.3 ms per frame to path tracing while it is in the distance. The old man costs 1 to 3 fps while the camera follows the boat. The view through his eyes is slower, about 31 fps with Optimization. Clouds take about 0.5 ms per frame, Extreme clouds 1.4 ms, rain about 0.5 ms and fog about 0.3 ms. The moon costs too little to tell apart from the difference between runs.

### Surf

| Surf | Particles added | Speed | GPU memory |
| --- | ---: | ---: | ---: |
| Off | 0 | 33 fps | 6.7 GB |
| On (default) | 0 | 29 fps | 6.7 GB |
| Real water, 17 cm cells | 7 million | 25 fps | 8.2 GB |
| Real water, 12.5 cm cells | 17 million | 19 to 20 fps | 10.4 GB |
| Real water, 8.3 cm cells | 56 million | 11 fps | 17.9 GB |
| Tied up at the landing, surf on | 7 million | 17 fps | 8.2 GB |
| Tied up at the landing, 8.3 cm cells | 56 million | 10 fps | 17.9 GB |

Path tracing with Extreme clouds and Optimization on, version 2.3, except for the 12.5 cm row, which is from 2.2. These runs had the stage timers on, so compare them with each other and not with the table above. At the landing the picture is full of rock and close water, which costs more than the water itself. The simple surf is the one to play with. The finest one is there because it can be, and for faster graphics cards to come.

### Optimization

Optimization starts off. Press **O** to switch it on. It keeps the fine water only near the surface, skips empty air and models that a ray cannot hit, and runs the path tracer as a row of small programs instead of a big one. The light is the same, but the waves and spray around the boat do not match exactly.

## How it works

- **The sea** is the Dam Break FLIP solver rebuilt so that X and Z wrap. The simulated patch is about 40 x 40 m with 8.3 million particles. Farther out you see copies of the same patch fading into the weather. Wind waves push the water gently to keep a storm going.
- **The boat** is a solid inside the simulation. Pressure on the wood is all that lifts, tilts and slows it, and the same pressure pushes the water aside.
- **The old man** rows with the real stroke. Each frame his hands go to the oar handles, and his arms, back and legs follow. The graphics card bends his 467,000 triangles over 49 bones and refits the bounding boxes that rays search, so he is lit and mirrored like everything else.
- **The fine water** is a second, finer solver in an 8 m square that travels with the boat. Its rim is refilled from the sea on every step and its motion is handed back, so waves roll in and the wake rolls out.
- **The foam** near the boat is bubbles inside the water that light passes through.
- **The clouds** are a ray-marched layer between about 600 and 2200 m, lit by the sun or moon. Stronger storms close the sky. They are painted into a map of the whole sky, a sixteenth of it per frame. Water reflections and daylight read the same map, so clouds cost little.
- **The Extreme clouds** are towers up to 10 km high, 25 to 45 km away. They are piled up once from about 400,000 balls, and billows are carved out of them while rays walk through. The air has its own colour: blue light scatters out of it first, so a low sun turns red and the tops still glow after it has set. By day the sun lights the boat directly. From a rough sea upwards a dark ceiling moves in overhead, open towards the lighthouse, and from dusk on lightning goes off inside the towers. See Schneider and Vos, [The Real-time Volumetric Cloudscapes of Horizon Zero Dawn](https://www.guerrilla-games.com/read/the-real-time-volumetric-cloudscapes-of-horizon-zero-dawn), and Hillaire, [A Scalable and Production Ready Sky and Atmosphere Rendering Technique](https://doi.org/10.1111/cgf.14050).
- **The island** is photoscanned rock: a real sea cliff, bent into a closed shore. The boulders take their shape and surface from the same scan. The tide line, barnacles, seaweed and grass are generated on top, and so are the steps and the landing: cut stone, block by block, with worn edges, chisel marks and moss in the joints. The lighthouse and cottage are modelled and weathered in code.
- **The surf** comes in two kinds. The simple one runs a small flat wave solver around the outline of the rock: waves pile up in the bays, slap against the cliff and lie calmer behind it, with foam, spray and wet stone on top. The real one puts the same particle water as the rest of the sea around the island, with the scanned rock standing in it. Waves bend around the boulders, run up the stone and fall back into the next one. The landing is on the sheltered side, so the big hits are at the back.
- **The landing** is in reach. About 50 m out the water around the island wakes up, whatever the surf setting. Once the boat is well inside, that water carries it and feeds the fine water around it, because the open sea knows nothing of the rock. Wood and stone touch at some two hundred points of the hull, where they push apart and rub. He pulls an oar in where there is no room for it, and two lines haul the boat alongside and hold it while it rises and falls.
- **On foot** he stands up, turns round and steps over the bench and the rail onto the stones. From there you can walk up the steps and across the grass to the door. Each boot looks for a spot where the whole sole finds stone, and his knees and hips follow the boots. Rock, walls and water stop him.
- **The fog** lies on the water and drifts in banks. The lighthouse beams show up where they cross it.
- **The moon** stands to the left of the lighthouse, or off to the side. Clouds drift across it, glow at their edges and dim its light on the sea. It lights the foam, wood, fog and rain, and leaves a glittering path on the waves.
- **The rain** follows the wind, which gusts, turns and swirls. It crosses the sea in sheets and blows harder in a stronger storm.
- **Wet things** soak up rain and spray, each in its own way. Rough stone and plaster turn darker, slate and paint begin to shine, grass gets glossy, and wool goes dark and stays dull. Water collects in the worn hollows of the steps, where drops draw rings, and runs down walls in threads. Drops that hit something hard splash, and each splash is found with its own ray. When the rain stops, the joints and hollows dry last.
- **The sound** listens to the simulation. The water solver reports where water breaks into spray and how hard, and you hear that from sixteen directions around your ears. Bubbles ring at the pitch their size gives them. Oars splash when a blade really meets the water, the hull slaps and creaks, ropes groan while they stretch, and the wind follows the gusts that bend the rain. In a rough sea or worse, thunder follows each flash, as late as its distance asks for. Rain and thunder are shaped after measurements of real recordings, but none is played. It takes about a twentieth of one processor core and about 0.1 ms per frame on the graphics card.
- **The gulls** circle the lighthouse, and you hear them from about 90 m away. Pitch, overtones and rhythm follow measurements of real herring gulls. They are busy by day, sleep at night and sit out a storm.
- **The renderer** marches rays through the 3-D water. The optional path tracer reuses samples between pixels and frames. See Lin et al., [Generalized Resampled Importance Sampling](https://research.nvidia.com/labs/rtr/publication/lin2022generalized/).

### Known limits

- The hull counts as closed up to the rail, so the boat cannot fill with water or sink.
- The wake fades when it leaves the 8 m square.
- The old man's face does not move, and his coat follows his bones instead of the wind.
- The torn pattern in thin foam and the finest wind ripples are drawn on top of the simulation.
- His walk is a first version and still a little stiff. In a sharp turn his legs can pass through each other.
- He cannot open the door, fall or swim yet, and waves do not reach for him on land.
- Puddles do not run over or flow, and he leaves no wet footprints.
- When you row more than about 80 m away, the island comes along so that you can always find it.
- In a full storm the waves can carry him off faster than he rows.
- The boat never breaks on the rock and the lines never tear.
- With the surf off, waves pass through the island until the boat gets close. Spray from the surf does not reach the boat.
- The moon does not move across the sky or change its phase.
- Rain does not push the water or fill the boat, and the wind does not push the boat.
- The cloud towers billow slowly but do not grow or fall apart. Lightning shows as a glow inside them, without bolts.
- You can hear the gulls but not see them yet.
- The cloud towers are too far away to hear, so thunder sounds as if the storm were 1 to 3 km off. The cliff gives no echo.
- A storm is louder than a calm sea, but by less than it really would be.
- Reflections see a smooth fog without its banks.

This is a visual simulation, not a tool for engineering or navigation.

## Models

The game loads the `.glb` files in [models](models). They open in Blender with their textures. The boat and lighthouse also have a `.blend` with the separate parts, without textures. `Island.blend` is still the old rock from before 2.1. The old man has his skeleton and wears his seated coat. How it hangs when he stands is stored in the same file. To change one, export it from Blender under the same name and build again. The boat needs a closed mesh with `Physics` in its name, the lighthouse needs an empty called `Lamp_Centre`, and the old man needs his bones under their present names. Textures must be square, 4096 or smaller, in powers of two.

## Source guide

- [sea.cu](src/sea.cu), [relax.cuh](src/relax.cuh): the water solver and its pressure solve.
- [zone.cuh](src/zone.cuh): the fine water that travels with the boat.
- [surf.h](src/surf.h), [surf.cuh](src/surf.cuh): the simple surf, its spray and the wet rock.
- [rock.h](src/rock.h), [rock.cuh](src/rock.cuh): the real surf. Turns the island model into a solid that the water solver can hit.
- [harbour.h](src/harbour.h): the landing: which water carries the boat, and the lines that hold it.
- [coupling.cuh](src/coupling.cuh), [hull.h](src/hull.h), [boat.h](src/boat.h): the hull, the oars, how they trade forces with the water, and wood on rock.
- [keeper.h](src/keeper.h): the old man's skeleton, worked out from the oars.
- [walk.h](src/walk.h): the old man on foot: the ground he can stand on, where his boots go, and the way out of the boat and back.
- [view.cu](src/view.cu), [surface.cuh](src/surface.cuh), [shade.cuh](src/shade.cuh): the water surface and the fast renderer.
- [clouds.cuh](src/clouds.cuh), [weather.h](src/weather.h): clouds, fog and their light.
- [towers.h](src/towers.h), [towers.cuh](src/towers.cuh), [extreme.h](src/extreme.h): the Extreme clouds, their air and the lightning.
- [moon.cuh](src/moon.cuh): the moon, its halo and the stars.
- [rain.cuh](src/rain.cuh), [drops.cuh](src/drops.cuh): the wind, the rain and the drops on the lens.
- [path.cuh](src/path.cuh), [scene.cuh](src/scene.cuh): the path tracer and the models.
- [listen.h](src/listen.h), [sound.h](src/sound.h), [gull.h](src/gull.h), [tone.h](src/tone.h): what there is to hear, and the voices of the sea, the boat, the weather and the gulls.
- [speaker.h](src/speaker.h), [speaker.cpp](src/speaker.cpp): sends the sound to Windows.
- [dlss.cpp](src/dlss.cpp), [ngx.cpp](src/ngx.cpp): the DLSS adapter.
- [timing.h](src/timing.h): times each stage for `--bench --profile`.

`src\build\Ocean.exe --check --report check.txt` runs the built-in checks for every storm level, water quality and light setting, rows into the landing and ties up there, then sends him to the door and back into the boat. Allow at least 15 minutes. Add `--late` for the island alone.

`src\build\Ocean.exe --bench --width 1920 --height 1080 --warmup 600 --frames 480 --film clip.mjpeg` films 8 seconds at 60 frames per second. The other options, such as `--extreme`, `--hour 1`, `--storm 4`, `--surf 1`, `--side` for light from the side or `--lens 2` for a longer lens, set the scene. `--view 3 --behind --ahead 130 --yaw .283` starts close to the side of the island where the waves hit. `--near 40` starts 10 m out from the landing, `--tied` starts tied up there, `--visit` lets him row in by himself, and `--stroll 8` lets him climb out and walk to the door. The file is a row of JPEG pictures with the sound in a `.wav` beside it, which FFmpeg can turn into a video. `--silent` starts without sound, `--volume 0.5` at half volume and `--no-gulls` without gulls.

## License

The original project code, models and documentation use the [MIT License](LICENSE). This repository contains no third-party SDKs, runtime DLLs or prebuilt executables. External dependencies retain their own licenses. The old man's body started from the base mesh of [MakeHuman](http://www.makehumancommunity.org), which is CC0. The island's rock is [Coastal Cliff 02](https://polyhaven.com/a/coastal_cliff_02) from Poly Haven, also CC0. Before distributing a compiled build, review NVIDIA's redistribution, notice and attribution terms.
