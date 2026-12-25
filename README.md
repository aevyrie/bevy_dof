# bevy_dof: depth of field for Bevy

**Work in progress.** Checked against a ground truth, but not yet timed on a GPU.

A standalone Bevy plugin for depth of field, built the way current game engines do it: a gather at low resolution that
keeps what is nearer than the focus apart from the rest. It follows Jimenez, *Next Generation Post Processing in Call of
Duty: Advanced Warfare* (SIGGRAPH 2014), and Abadie, *A Life of a Bokeh* (SIGGRAPH 2018). Next to Bevy's own depth of
field:

- blurred things in the foreground blur past their outlines, over what is behind them;
- things in focus don't bleed into the blurred background;
- the aperture can be round or have any number of blades, and turns upside down nearer than the focus, as in a lens.

![Crops of the ground truth, this crate and Bevy's bokeh mode](report/images/edges.jpg)

## Use

```toml
[dependencies]
bevy = { git = "https://github.com/bevyengine/bevy", rev = "277894e176939340d808f8e277536874b20c7229" }
bevy_dof = { git = "https://github.com/aevyrie/bevy_dof" }
```

That is a commit of Bevy's `main`, the same as `bevy_lens_flare` uses. Write its `rev` exactly like this: Cargo takes a
shortened one for a different crate.

```rust
use bevy::{core_pipeline::prepass::MotionVectorPrepass, prelude::*};
use bevy_dof::{DepthOfField, DepthOfFieldPlugin};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, DepthOfFieldPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        DepthOfField { focal_distance: 4.0, aperture_f_stops: 1.4, ..default() },
        // Optional: without these two, small bright things flicker.
        MotionVectorPrepass,
        Msaa::Off,
    ));
}
```

This is instead of Bevy's own `DepthOfField`; don't use both on one camera. The same focal distance, f-number and sensor
height give the same amount of blur in both, up to the largest blur of each. When the camera cuts to another view, set
`reset` for that frame.

The image is blurred at a quarter of its width and height. For finer detail in slight blurs, set `resolution` to
`DepthOfFieldResolution::Half`, which takes about 1.8 times as long.

It runs before temporal antialiasing, motion blur and bloom. Temporal antialiasing makes small bright things flicker as
they move, and blurring them afterward would make whole discs flicker. With motion vectors and without MSAA, this
averages the image over the last frames itself. Lights that last are left out of that average, which would smear them.

## Results

The ground truth is the average of 256 views from points across the lens (2048 for `night`), each a full render. Errors
are the root mean square difference of the tonemapped images, on a scale of 0 to 255, at 1280x720 with the default settings. The
worst tenth is over the tenth of the image's 16x16 blocks with the most error. The aperture is round, but for Bevy's,
which always has six blades, and is compared with a ground truth that has them too.

| Scene | This crate | Worst tenth | At half size | Worst tenth | Bevy (bokeh) | Worst tenth |
|---|---|---|---|---|---|---|
| `portrait` | 6.1 | 13.5 | 3.9 | 10.7 | 7.8 | 22.3 |
| `portrait`, with TAA | 6.4 | 13.4 | 4.9 | 12.1 | 8.1 | 21.1 |
| `night` | 5.2 | 15.8 | 3.2 | 9.7 | 11.6 | 36.3 |

These were rendered with a software Vulkan driver (llvmpipe), whose timings say nothing about a GPU's.

## Limitations

- Small bright things are each drawn as an image of the aperture, up to an eighth of the blurred image's pixels. Past
  that, the rest are sampled like everything else, which is grainy. What many of them cost on a GPU hasn't been
  measured.
- What a blurred thing in the foreground hides is guessed from what is around it. So that no line shows at its edge, the
  background just outside the edge fades to the guess too, and loses some detail there.
- Without motion vectors, or with MSAA, glints smaller than a pixel flicker, each as a whole disc. With motion vectors
  and without MSAA, small lights get dimmer while they move: by about a tenth in one test.
- Transparent things blur like what is behind them.
- The image comes out opaque, so it can't be used on a camera that is drawn over another's image.
- Custom projections get no blur. WebGL2 and DLSS aren't supported.
- `bevy_lens_flare` adds its flares after the blur, but may make them from the image before or after it, as the order
  isn't set.

## Examples

```
cargo run --release --example depth_of_field
```

Up and down move the focus, left and right change the f-number, and Space changes the shape of the aperture.

`dof_eval` compares this crate, Bevy's own and the ground truth. Its scenes and settings are listed in
`examples/dof_eval/main.rs`. Without `DOF_OUT` or `DOF_TIMING` it opens a window, where Space switches between
implementations. To compare images (Python needs numpy and pillow):

```
cargo build --release --example dof_eval
DOF_OUT=truth DOF_IMPL=truth target/release/examples/dof_eval
DOF_OUT=new target/release/examples/dof_eval
DOF_OUT=truth_old DOF_IMPL=truth DOF_BLADES=6 DOF_ROTATION=30 target/release/examples/dof_eval
DOF_OUT=old DOF_IMPL=old target/release/examples/dof_eval
python3 report/compare.py out/truth.hdr16 out/new.hdr16 --png out/new.png
python3 report/compare.py out/truth_old.hdr16 out/old.hdr16 --png out/old.png
```

Images are saved in `out/`. For the other rows of the table, add `DOF_TAA=1` or `DOF_SCENE=night` to all four renders.
The `courtyard` and `courtyard_night` scenes, flight helmets in Sponza, need their models downloaded first, with
`python3 report/fetch_assets.py`, which says where they are from.

To log the GPU time of each, by day and by night:

```
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_IMPL=old target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_SCENE=night target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_SCENE=night DOF_IMPL=old target/release/examples/dof_eval
```

## License

MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)), at your option, like Bevy.
