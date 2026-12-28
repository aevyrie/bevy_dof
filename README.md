# bevy_dof: depth of field for Bevy

A standalone Bevy plugin for depth of field, using the techniques of current game engines: a low-resolution gather with
separate layers for the background and the foreground. It is based on published work (see [Credits](#credits)). Compared
to Bevy's built-in depth of field:

- Blurry foreground objects spread over whatever is behind them, instead of being cut off at their silhouette.
- Objects in focus don't bleed into the blurry background.
- The aperture can be round or have any number of blades, and is flipped in front of the focal plane, like in a real
  lens.

![Comparison of the ground truth, this crate and Bevy's bokeh mode](report/images/edges.jpg)

## Use

```toml
[dependencies]
bevy = { git = "https://github.com/bevyengine/bevy", rev = "277894e176939340d808f8e277536874b20c7229" }
bevy_dof = { git = "https://github.com/aevyrie/bevy_dof" }
```

This is a commit of Bevy's `main` branch. Use the full `rev`, because Cargo treats a shortened one as a different crate.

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
        // Optional: these two components reduce the flickering of small highlights.
        MotionVectorPrepass,
        Msaa::Off,
    ));
}
```

Don't add Bevy's own `DepthOfField` to the same camera. The same focal distance, f-number and sensor height result in
the same amount of blur in both. Set `reset` to true for the first frame after a camera cut.

By default, the blur is calculated at a quarter of the width and height of the view. Set `resolution` to
`DepthOfFieldResolution::Half` for finer detail in slightly blurry areas, at a higher cost.

The effect runs before temporal anti-aliasing (TAA), motion blur and bloom. Small lights flicker in the output of TAA
when they move, and blurring them would make entire discs flicker. With motion vectors and without MSAA, the effect
instead accumulates its own input over multiple frames, except for small lights, which that would smear.

## Results

The ground truth is the average of 256 full renders from different points on the lens (2048 for `night`). The error is
the root mean square difference of the tonemapped images, from 0 to 255, at 1280x720 with the default settings. "Worst"
is the error of the worst tenth of the image's 16x16 blocks. The aperture is round, except for Bevy's, which always has
six blades and is compared to a ground truth with the same shape.

| Scene | This crate | Worst | Half resolution | Worst | Bevy (bokeh) | Worst |
|---|---|---|---|---|---|---|
| `portrait` | 4.4 | 11.5 | 3.2 | 8.6 | 7.8 | 22.3 |
| `portrait`, with TAA | 4.3 | 11.0 | 3.3 | 8.9 | 7.4 | 21.3 |
| `night` | 5.0 | 15.3 | 3.2 | 9.9 | 11.6 | 36.3 |

## Limitations

- Small bright lights are drawn as sprites, up to one for every eight pixels of the downsampled image. Any more are left
  to the gather, which is grainy.
- The background behind a blurry foreground object isn't in the image, so it is guessed from the object's surroundings.
- Without motion vectors, or with MSAA, subpixel highlights flicker as entire discs.
- Transparent objects don't write depth, so they are blurred like whatever is behind them.
- The output is opaque, so this can't be used on a camera that is composited over another one.
- Custom projections, WebGL2 and DLSS aren't supported.

## Credits

- Jorge Jimenez, [Next Generation Post Processing in Call of Duty: Advanced
  Warfare](http://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare), SIGGRAPH 2014: the
  gather, its separate layers, the dilated tiles and the noise.
- Guillaume Abadie, [A Life of a Bokeh](https://advances.realtimerendering.com/s2018/), SIGGRAPH 2018: drawing small
  bright lights as sprites, the full-size pass for slight blurs and filling in the background behind the foreground.
- Brian Karis, [High Quality Temporal
  Supersampling](https://advances.realtimerendering.com/s2014/#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING), SIGGRAPH 2014:
  limiting the history to the colors around each pixel, and weighting by inverse brightness.

The shaders credit the sources of smaller parts.

## Examples

```
cargo run --release --example depth_of_field
```

Up and down move the focal plane, left and right change the f-number, and Space changes the shape of the aperture.

`dof_eval` compares this crate, Bevy's built-in depth of field and the ground truth. Its scenes and settings are listed
in `examples/dof_eval/main.rs`. Without `DOF_OUT` or `DOF_TIMING` it opens a window, where Space switches between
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
`python3 report/fetch_assets.py`, which also lists their sources.

To log the GPU time of each implementation, in the day and night scenes:

```
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_IMPL=old target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_SCENE=night target/release/examples/dof_eval
DOF_TIMING=1 DOF_TAA=1 DOF_SIZE=2560x1440 DOF_SCENE=night DOF_IMPL=old target/release/examples/dof_eval
```

## License

MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)), at your option, like Bevy.
