# Changelog

## 0.6.0

`CortaoNode` no longer speckles and flickers on geometry thinner than its filter, and can leave such geometry unshaded.

- Where a pixel's 4x4 box finds too few neighbors on the pixel's own surface to average the sampling patterns (a blade of grass, a gap between leaves), it takes the neighbors off that surface as well. Before, such a pixel kept one pattern's noise: black specks over a distant meadow, and a different picture every frame.
- The accumulation dropped its history wherever a frame's occlusion differed from it by 0.2, which on those pixels the change of pattern alone did every frame, so foliage flickered under a still camera. It now allows five times the difference where the smoothing found none of its taps on the pixel's surface. Flicker of a still meadow falls 69% (0.0076 to 0.0023).
- `thinOcclusion` (1 by default, the physically based result) is how much of its occlusion thin geometry keeps. At 0, grass, stems, wires and whatever is small in the distance neither darken what is behind them nor are darkened, and what is large keeps its occlusion at any distance. Geometry is thin where its surface stops within `thinSize` (0.006 of the picture's height) on both sides along the picture's rows or columns; the pack pass finds it from twelve more depth reads and stores it in the packed depth's sign.
- Examples: a meadow scene (260,000 blades of grass, flowers, a keep in the distance) joins the evaluation.

On the village scene nothing changes: error, grain and cost are as in 0.5.0 (software rasterizer, wall clock; not yet timed on a GPU).

## 0.5.0

`CortaoNode` is rewritten around a clean single frame, and works wherever `WebGPURenderer` draws depth.

- The 16 pixels of each 4x4 block take 16 sample patterns that cover the disc and the ray directions evenly. A 4x4 box and a 3x3 tent, weighted by distance from the centre pixel's surface plane, turn them into a picture with no grain on the first frame. 0.4.0's first frame was mottled until its history settled (grain 0.0074 against 0.0030 here, simple scene, 8 samples).
- Accumulation is optional (`temporal`, on by default) and reprojects through the camera's movement, by matrices, not by depth alone. It drops history where the occlusion changed, so moving objects leave no trail. Against a ray-traced reference, error while the camera orbits falls 14 to 17% and flicker of a still camera 7 to 38%.
- Orthographic cameras, reversed depth buffers and the WebGL2 backend are supported; 0.4.0 assumed a perspective camera with standard depth.
- A sample on the background or off the screen no longer occludes geometry near the camera.
- The centre normal blends its two depth slopes by how well each continues the surface, which removes streaks on curved surfaces.
- The upsample weighs half-size pixels by surface plane instead of depth, so silhouettes and steep surfaces stay clean.
- `resolutionScale` is a share of the picture's size, the target the occlusion is drawn for or the canvas, and never above the depth texture's. A scene pass drawn at half the picture's size (dynamic resolution) was halved again and came out blocky; its error falls 22%.
- A host that compiles pipelines in the background leaves out the draws of a pipeline that is not ready. Until all the node's passes draw, the node shows no occlusion, and its history starts from the first frame they all drew. Before, the passes that drew alone left a blocky picture that took the history some frames to lose.
- The occlusion shader loops over its samples, reading each one's ring from a uniform array, where it repeated its code for every sample. It compiles in about a third of the time on WebGPU and half on WebGL2 (16 samples, software rasterizer, wall clock: 260 ms from 860 ms, and 445 ms from 930 ms), whatever the sample count, and draws the same picture at the same cost a frame.
- `occlusion()` returns the occlusion upsampled in the consumer's shader, with no pass of its own. `getTextureNode()` still gives a full-size texture.
- `intensity` is an exponent on the result.
- Removed: `temporalBlend` and `filterNormalSensitivity`.
- Examples: `pnpm --filter @cortao/examples evaluate` compares the node and three's `GTAONode` with a ray-traced reference traced on the CPU, still, orbiting and with a moving object, on either backend. A village scene joins the simple scene and Sponza.

A settled still picture has 5 to 10% more error than 0.4.0's: the price of the wider filter that cleans the first frame. On a software rasterizer the node costs about the same as 0.4.0 and a fifth of three's `GTAONode` with 32 samples and `DenoiseNode` (wall clock). It is not yet timed on a GPU.

## 0.4.0

`CortaoNode` no longer looks grainy. Against a ray-traced reference at 1280×720 with 16 samples, a single frame's flicker falls by about half (Sponza) to 60% (simple scene) and its error falls 12 to 15%.

- Packed normals are rounded, not dithered: the filter read the dither as edges and stopped blurring.
- Per-pixel random numbers are interleaved gradient noise, which the filter averages better than white noise.
- A 3x3 depth-weighted tent follows the sparse filter, whose taps are three pixels apart.
- The occlusion is upsampled to the depth texture's size with depth weights instead of the sampler's bilinear filter, so half-resolution occlusion no longer bleeds across edges. `getTextureNode()` is now full size.
- `filterNormalSensitivity` is a uniform on the node.
- Examples: `webgpu.html?manual&scene=` and `demo.snap` for judged captures, `lab.reference` to save the ray-traced reference alone.

Costs about 0.05 to 0.1 ms more per frame on an Apple M1 Pro at 1280×720 (wall clock, vsync off).

## 0.3.0

Follows the CORTAO reference v1.0.3.

- `backfaceBoost` defaults to 0 instead of 0.5: back-facing occluders no longer grow with slope, so thin geometry darkens less.
- `filterNormalSensitivity` defaults to 128 instead of 16: the filter blurs less across pixels whose normals differ, so creases stay sharper.
- The reference's v1.0.2 fix to `unprojectParamsW` with `flipY` changes nothing here: neither port takes that branch.

## 0.2.0

- `CortaoNode` accumulates frames with a reprojected, depth-checked history (`temporalBlend`), and its noise changes every frame, so it stops crawling as the camera moves.
- `CortaoNode` draws at `resolutionScale` of the depth texture's size, 0.5 by default, instead of the drawing buffer's, so it follows a scene pass drawn below the canvas size.
- Each pass has its own quad, so a draw no longer sets up its pipeline again.

## 0.1.0

- `CortaoNode` for `WebGPURenderer`, `CortaoPass` for `WebGLRenderer`.
- Occluder lookup table generated at run time, equal to the reference's 24x24x16 table.
- Examples: comparison harness against GTAOPass and a ray-traced reference, WebGPU demo with GPU ms readout.
