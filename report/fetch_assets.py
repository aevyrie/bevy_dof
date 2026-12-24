#!/usr/bin/env python3
"""Download the models the `courtyard` scenes of `dof_eval` use into `assets/`.

Standard library only. Files that already exist are skipped, so it is safe to rerun.
"""
import concurrent.futures
import json
import pathlib
import urllib.request

ASSETS = pathlib.Path(__file__).resolve().parent.parent / 'assets'
# The Bevy commit that `Cargo.toml` pins, for Bevy's own example assets.
BEVY = 'https://raw.githubusercontent.com/bevyengine/bevy/277894e176939340d808f8e277536874b20c7229/assets'
SPONZA = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF'


def fetch(path, url):
    dest = ASSETS / path
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'asset-fetch'})
    with urllib.request.urlopen(request) as response:
        part.write_bytes(response.read())
    part.rename(dest)
    print('fetched', path, flush=True)


def files_of(folder, url, name):
    """A glTF file, and what it refers to."""
    fetch(f'{folder}/{name}', f'{url}/{name}')
    gltf = json.loads((ASSETS / folder / name).read_text())
    uris = [x['uri'] for x in gltf['buffers'] + gltf['images']]
    return [(f'{folder}/{uri}', f'{url}/{uri}') for uri in uris]


def main():
    files = files_of('models/Sponza', SPONZA, 'Sponza.gltf')
    files += files_of('models/FlightHelmet', f'{BEVY}/models/FlightHelmet', 'FlightHelmet.gltf')
    for name in ('pisa_diffuse_rgb9e5_zstd.ktx2', 'pisa_specular_rgb9e5_zstd.ktx2'):
        files.append((f'environment_maps/{name}', f'{BEVY}/environment_maps/{name}'))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda file: fetch(*file), files))


if __name__ == '__main__':
    main()
