# bevy_dof: depth of field for Bevy

**Work in progress.** Checked against a ground truth, but not yet timed on a GPU.

A standalone Bevy plugin for depth of field, built the way current game engines do it: a gather at half resolution that
keeps what is nearer than the focus apart from the rest. It follows Jimenez, *Next Generation Post Processing in Call of
Duty: Advanced Warfare* (SIGGRAPH 2014), and Abadie, *A Life of a Bokeh* (SIGGRAPH 2018). Next to Bevy's own depth of
field:

- blurred things in the foreground blur past their outlines, over what is behind them;
- things in focus don't bleed into the blurred background;
- the aperture can be round or have any number of blades, and turns upside down beyond the focus, as in a lens.

![Crops of the ground truth, this crate and Bevy's bokeh mode](report/images/edges.jpg)

## Use

```toml
[dependencies]
bevy_dof = { git = "https://github.com/aevyrie/bevy_dof" }
```

```rust
use bevy::prelude::*;
use bevy_dof::{DepthOfField, DepthOfFieldPlugin};

App::new().add_plugins((DefaultPlugins, DepthOfFieldPlugin))
    // ...
```

Then add `bevy_dof::DepthOfField` to a camera, instead of Bevy's own `DepthOfField`. Don't use both on one camera. The
same focal distance, f-number and sensor height give the same amount of blur in both.

Bevy is pinned to `main` at `277894e17`, the same commit as `bevy_lens_flare`; your app must use the same Bevy.

It runs before temporal antialiasing, motion blur and bloom. After temporal antialiasing, which makes small bright
things flicker as they move, the whole disc that each blurs into would flicker. With motion vectors, which temporal
antialiasing requires, it averages what it blurs over the last frames itself, but for lasting lights, which that would
smear.

## Results

The ground truth is the average of 256 views from points across the lens (2048 for `night`), each a full render. Errors are the root mean
square difference of the tonemapped images, on a scale of 0 to 255, at 1280x720 with 48 samples. The worst tenth is over
the tenth of the image's 16x16 blocks with the most error.

| Scene | This crate | Worst tenth | Bevy (bokeh) | Worst tenth |
|---|---|---|---|---|
| `portrait` | 3.9 | 10.1 | 7.8 | 22.3 |
| `portrait`, with TAA | 5.7 | 13.0 | 8.5 | 22.1 |
| `night` | 7.1 | 22.3 | 12.2 | 38.1 |

These were rendered with a software Vulkan driver (llvmpipe), whose timings say nothing about a GPU's.

## Limitations

- Small bright things are each drawn as an image of the aperture, up to 32768 half size pixels of them. Past that, the
  rest are sampled like everything else, which is grainy. What many of them cost on a GPU hasn't been measured.
- What a blurred thing in the foreground hides is guessed from what is around it. So that no line shows at its edge, the
  background just outside the edge fades to the guess too, and loses some detail there.
- Without motion vectors, or with MSAA, glints smaller than a pixel flicker, each as a whole disc. With them, small
  lights get dimmer while they move: by about a quarter in one test.
- Transparent things blur like what is behind them.
- Custom projections get no blur, and WebGL2 isn't supported.
- `bevy_lens_flare` recognizes only Bevy's own depth of field, so with this one, and no temporal antialiasing or motion
  blur of Bevy's, it adds its flares before the blur.

## Example

```
cargo run --release --example dof_eval --features timing
```

Space switches between this crate, Bevy's and none, up and down move the focus, and left and right change the f-number.
The scenes and settings are in `examples/dof_eval.rs`. To compare with the ground truth (Python needs numpy and pillow):

```
DOF_OUT=truth DOF_IMPL=truth cargo run --release --example dof_eval --features timing
DOF_OUT=new cargo run --release --example dof_eval --features timing
DOF_OUT=old DOF_IMPL=old cargo run --release --example dof_eval --features timing
python3 report/compare.py out/truth.hdr16 out/new.hdr16 out/old.hdr16 --png out/compare.png
```

The `courtyard` and `courtyard_night` scenes, flight helmets in Sponza, need their models downloaded first:

```
python3 report/fetch_assets.py
DOF_SCENE=courtyard_night cargo run --release --example dof_eval --features timing
```

To log the GPU time of each:

```
DOF_TIMING=1 DOF_SIZE=2560x1440 cargo run --release --example dof_eval --features timing
DOF_TIMING=1 DOF_SIZE=2560x1440 DOF_IMPL=old cargo run --release --example dof_eval --features timing
```

## License

MIT or Apache-2.0, like Bevy.
