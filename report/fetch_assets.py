#!/usr/bin/env python3
"""Downloads the models that the `courtyard` scenes of `dof_eval` use into `assets/`.

Standard library only. Files that already exist are skipped, so it is safe to rerun.

- Sponza is from Khronos' glTF sample assets, under the Cryengine Limited License Agreement:
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza
- The flight helmet and the environment maps are from Bevy's example assets:
  https://github.com/bevyengine/bevy/tree/main/assets
  Both are originally from Khronos, the helmet under CC0:
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet
  https://github.com/KhronosGroup/glTF-Sample-Environments
"""
import concurrent.futures
import json
import pathlib
import urllib.request

ASSETS = pathlib.Path(__file__).resolve().parent.parent / "assets"
RAW = "https://raw.githubusercontent.com"
# The commit that `Cargo.toml` pins.
BEVY = f"{RAW}/bevyengine/bevy/277894e176939340d808f8e277536874b20c7229/assets"
KHRONOS = f"{RAW}/KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2"


def fetch(path, url):
    destination = (ASSETS / path).resolve()
    if not destination.is_relative_to(ASSETS):
        raise ValueError(f"{path} is outside {ASSETS}")
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "asset-fetch"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            part.write_bytes(response.read())
        part.rename(destination)
    finally:
        part.unlink(missing_ok=True)
    print("fetched", path, flush=True)


def files_of(folder, url, name):
    """Fetches a glTF file, and returns the files it refers to."""
    fetch(f"{folder}/{name}", f"{url}/{name}")
    gltf = json.loads((ASSETS / folder / name).read_text())
    uris = [entry["uri"] for entry in gltf["buffers"] + gltf["images"]]
    return [(f"{folder}/{uri}", f"{url}/{uri}") for uri in uris]


def main():
    files = files_of("models/Sponza", f"{KHRONOS}/Models/Sponza/glTF", "Sponza.gltf")
    files += files_of("models/FlightHelmet", f"{BEVY}/models/FlightHelmet", "FlightHelmet.gltf")
    for name in ("pisa_diffuse_rgb9e5_zstd.ktx2", "pisa_specular_rgb9e5_zstd.ktx2"):
        files.append((f"environment_maps/{name}", f"{BEVY}/environment_maps/{name}"))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda file: fetch(*file), files))


if __name__ == "__main__":
    main()
