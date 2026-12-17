# cortao.js

[CORTAO](https://github.com/theagentd/CORTAO) (Circular Occluder Ray-Traced Ambient Occlusion, by Daniel Isheden) for three.js: screen-space ambient occlusion that treats each depth sample as a circular occluder and tests it against 32 rays through a precomputed lookup table, instead of tracking horizons.

```bash
pnpm add github:nilo-technologies/cortao.js#v0.6.0
```

| Import | Renderer |
|--------|----------|
| `cortao.js` | `WebGPURenderer` (TSL node, WebGPU and WebGL2 backends) |
| `cortao.js/webgl` | `WebGLRenderer` (WebGL2 render pass) |
| `cortao.js/lookup-table` | The occluder lookup table generator alone |

Peer dependency: `three` r187 or later.

## WebGPURenderer

```js
import * as THREE from 'three/webgpu';
import { pass, vec4 } from 'three/tsl';
import { CortaoNode } from 'cortao.js';

const scenePass = pass(scene, camera);
const cortao = new CortaoNode(scenePass.getTextureNode('depth'), () => camera);
cortao.radius.value = 1; // world units
cortao.sampleCount = 16; // 4, 8, 16 or 32; a change rebuilds one shader
cortao.intensity.value = 1; // exponent on the result; above 1 darkens
cortao.thinOcclusion.value = 1; // how much occlusion grass, stems and small far things keep; 0 leaves them unshaded
cortao.resolutionScale = 0.5; // of the picture's size; 0.5 draws a quarter of the pixels
cortao.temporal = true; // accumulate frames; false leaves each frame on its own

const pipeline = new THREE.RenderPipeline(renderer);
pipeline.outputNode = vec4(scenePass.getTextureNode().rgb.mul(cortao.occlusion()), 1);
```

`cortao.occlusion()` brings the half-size result to full size in the shader that uses it, which costs no pass. `cortao.getTextureNode().r` does the same in one more pass and gives a full-size texture, for a host that reads it in several places.

`cortao.enabled = false` skips all its passes. Samples and radius can change at run time, so quality can follow a frame-time budget.

The node takes any depth texture `WebGPURenderer` draws: perspective or orthographic camera, standard or reversed depth, WebGPU or WebGL2 backend, and a multisampled scene pass. A scene pass drawn below the picture's size (dynamic resolution) is not made smaller again: the occlusion is `resolutionScale` of the picture it is drawn for, and never above the depth texture's size.

### How the node gets a clean picture

One frame is clean without a host TAA:

1. Depth and a normal rebuilt from it are packed at half size.
2. The occlusion pass takes the reference's samples. The 16 pixels of each 4x4 block use 16 different sample patterns, which together cover the disc and the ray directions evenly.
3. A 4x4 box sums one block's patterns, then a 3x3 tent two pixels apart smooths what is left. Both weigh a pixel by its distance from the centre pixel's surface plane, so they stop at edges and steps and do not blur across them.
4. With `temporal`, the result is blended with last frame's, reprojected through the camera's movement. History is dropped where the surface is not the one seen before, and where the occlusion changed, so a moving object leaves no trail. The patterns shift every frame, which makes the settled picture finer than one frame.
5. The result is brought to full size from the four nearest half-size pixels, each weighed by how close the full-size pixel lies to its surface plane.

## WebGLRenderer

```js
import { CortaoPass } from 'cortao.js/webgl';

const cortao = new CortaoPass(width, height);
cortao.params.maxRadius = 1;
cortao.params.sampleCount = 16;
// Each frame, after drawing linear depth and view-space normals into a G-buffer:
const occlusion = cortao.render(renderer, camera, depthTexture, normalTexture, { filter: true });
```

## Quality and cost

### WebGPU node against three.js GTAO

`pnpm --filter @cortao/examples evaluate` draws each method headless and compares it with a ray-traced reference (512 rays per pixel, three-mesh-bvh) at 960×540, radius 1. Error is the mean squared difference from the reference. Grain is the root mean square of what a 5x5 high-pass keeps where the reference is smooth. Flicker is the mean squared difference between consecutive frames of a still camera. Lower is better in each.

The times below are **wall clock milliseconds per frame on a software rasterizer** (SwiftShader, 4 cores), on top of the scene alone. They compare how much shader work the methods do, and vary by about 20% between runs. They are not GPU times; measure on your own hardware with `examples/webgpu.html`.

| Village scene | Error, first frame | Error, settled | Error, orbiting | Grain | Flicker | ms (software, wall) |
|---------------|-------------------:|---------------:|----------------:|------:|--------:|--------------------:|
| three.js GTAONode 32 samples + DenoiseNode | 0.0089 | 0.0089 | 0.0077 | 0.0051 | 0 | 624 |
| CortaoNode 8 samples | 0.0049 | 0.0046 | 0.0042 | 0.0030 | 0.0008 | 122 |
| CortaoNode 16 samples | 0.0042 | 0.0041 | 0.0037 | 0.0029 | 0.0005 | 107 |
| CortaoNode 16 samples, `temporal` off | 0.0043 | 0.0043 | 0.0035 | 0.0040 | 0 | 103 |
| CortaoNode 32 samples | 0.0042 | 0.0041 | 0.0038 | 0.0027 | 0.0003 | 179 |
| CortaoNode 16 samples, `resolutionScale` 1 | 0.0038 | 0.0037 | 0.0034 | 0.0023 | 0.0004 | 437 |

`evaluate --backend webgl`, `--reversed`, `--ortho` and `--samples 4` run the same comparison on the WebGL2 backend, with a reversed depth buffer, with an orthographic camera and with a multisampled scene pass; the node's error is the same within 5% in each. `--pass-scale 0.5` draws the scene pass at half the picture's size. `eval.html?lazy=5` leaves out each new pipeline's draws for a few frames, as a host does that compiles pipelines in the background.

### WebGL pass

1280×720, Apple M1 Pro, WebGL2. Error is mean squared difference from a ray-traced reference (1024 rays per pixel, three-mesh-bvh); lower is better. Times are milliseconds per frame, measured on the wall clock with the GPU drained before and after, so they include driver overhead.

| Sponza | Error | ms |
|--------|------:|---:|
| CORTAO 4 samples, filtered | 0.0232 | 1.08 |
| CORTAO 8 samples, filtered | 0.0171 | 1.34 |
| CORTAO 16 samples, filtered | 0.0132 | 2.16 |
| CORTAO 32 samples, filtered | 0.0110 | 3.71 |
| three.js GTAOPass 16 samples, denoised | 0.0271 | 4.32 |
| three.js GTAOPass 32 samples, denoised | 0.0249 | 7.94 |

![Sponza: reference, CORTAO and GTAOPass](docs/images/sponza-grid-overview.jpg)

The comparison page times passes with `EXT_disjoint_timer_query_webgl2` when the browser exposes it, and labels each time `gpu` or `wall`. The WebGPU example reads GPU milliseconds per frame from timestamp queries.

## Differences from the reference

- Normals are rebuilt from depth in the WebGPU node; the WebGL pass takes a normal texture.
- The packed depth and normal buffer has no mip chain.
- The WebGPU node does not rely on a host TAA. In place of the reference's per-pixel random numbers and sparse filter it interleaves 16 sample patterns over each 4x4 block and filters with plane-weighted passes, and it can accumulate frames itself (see above). The WebGL pass keeps the reference's noise and filter and has no temporal filter.
- The WebGPU node rounds packed normals instead of dithering them, and rebuilds the centre pixel's normal from the smoother of its two depth slopes on each axis.
- The WebGPU node draws at half the picture's size by default (`resolutionScale`) and brings the result to full size with plane weights, so occlusion does not bleed across edges.
- In the WebGPU node, a sample on the background or off the screen occludes nothing. The reference places it at the camera, where it darkens geometry within one radius of the camera.
- The lookup table is generated at start-up (a few milliseconds) instead of loaded from a file; `pnpm test` checks it equals the reference's table bit for bit.

## Examples

```bash
pnpm install
pnpm fetch-sponza   # optional: Sponza geometry from Khronos glTF-Sample-Assets
pnpm dev            # http://127.0.0.1:4791/ comparison, /webgpu.html live demo
```

- `examples/index.html` renders CORTAO, GTAOPass and the ray-traced reference from one G-buffer; **Capture comparison set** writes PNGs and metrics to `examples/out/`. The reference is heavy: expect the GPU to be busy for a minute or more.
- `examples/webgpu.html` orbits the scene with `CortaoNode`, buttons for sample counts, and a GPU ms readout.
- `pnpm --filter @cortao/examples capture` and `video` drive the comparison headless with Playwright.
- `pnpm --filter @cortao/examples evaluate` measures `CortaoNode` and three's `GTAONode` against a ray-traced reference traced on the CPU, still and moving: `--scene simple,village,sponza --config cortao-16,gtao-32 --size 960x540 --backend webgl --reversed --ortho --samples 4 --pass-scale 0.5`. It writes pictures and metrics to `examples/out/eval/`.

## License

MIT, see [LICENSE](LICENSE). The CORTAO reference is MIT, Copyright (c) 2026 Daniel Isheden, see [LICENSE-cortao](LICENSE-cortao). Sponza is not redistributed.
