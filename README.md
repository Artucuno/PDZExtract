# PDZExtract

Command-line extractor for Perfect Dark Zero (Xbox 360). Point it at a disc
image, a Map Pack download or a folder of game files, and it pulls out:

- **models** as OBJ, each in its own folder with its textures and a material file
- **textures** as PNG
- **audio** as WAV (or FLAC/Ogg), named after the game's sound cues where possible
- **video** (Bink, can be converted to MP4)
- **text** string tables as UTF-8
- everything else (config files, fonts, cue lists...) copied as is

This extractor works on Retail, Prototype and DLC builds

No game files are included. You need your own copy.

## Install

Python 3.9 or newer.

```
pip install .
```

or run it without installing: `python -m pdzextract ...` from this folder
(needs `numpy` and `Pillow`).

[ffmpeg](https://ffmpeg.org/) is optional but recommended. Most of the game's
audio is XMA, which only ffmpeg decodes. Without it, those sounds are saved as
`.xma` files, which [vgmstream](https://vgmstream.org/) and foobar2000 (with
the vgmstream plugin) can play. pdzextract looks for ffmpeg on your PATH, in
the `PDZEXTRACT_FFMPEG` environment variable, or wherever `--ffmpeg` points.

## Usage

```
pdzextract "Perfect Dark Zero (USA).iso"
pdzextract path/to/game/folder -o out
pdzextract <Map Pack STFS file> --only audio,text
pdzextract game.iso --info          # just say which build it is
pdzextract game.iso --list          # list the files on the disc
```

Options:

| option | |
|---|---|
| `-o, --out DIR` | output folder (default `./<build id>`) |
| `--only KINDS` / `--skip KINDS` | any of `models,textures,audio,video,text,fonts,files` |
| `-j, --jobs N` | worker processes (default: CPU count - 1, at most 16) |
| `--audio-format` | `wav` (default), `flac` or `ogg` |
| `--convert-video` | convert Bink videos to MP4 with ffmpeg |
| `--ffmpeg PATH` | ffmpeg to use |
| `-q, --quiet` | no per-file progress |


## Output

```
out/
  models/<package>/<model>/<model>.obj, .mtl, .glb, textures
  animations/<package>/<clip>.glb   clips whose model is in another package
  textures/<package>/<texture>.png
  audio/<language>/<bank>/<cue>.wav
  video/...
  text/...
  fonts/...          .ttf (plus a .png sheet of the original glyphs)
  files/...
  manifest.jsonl     one line per extracted item (source file, size, format, errors)
  summary.txt
```

Packages on the disc are numbered (`1062324379.pkg`). Folders get the number
plus a hint of what's inside, e.g. `1062324379_guns_explosives_fp_explosives`.

## How good is it

- **Audio names.** Wave banks store no names. Names come from the sound banks
  (`.xsb`): each cue lists the waves it plays. About 99% of retail sounds get
  a name. A cue that picks randomly between several waves gives them `_01`,
  `_02`... suffixes. Waves no cue uses keep their index (`0042.wav`).
- **Textures and models** are located with the package's symbol table, which
  gives the exact place of every texture and mesh in the GPU data. Damaged
  packages (some Map Pack dumps fail their checksum) are handled by checking a
  byte or two either side.
- **Models.** Everything with a mesh is exported, only bone-only assets
  (skeletons, ragdoll rigs) are skipped. A few vertex buffers (mostly skydomes and parts of levels) use a
  layout that isn't known, for those the texture coordinates are found by
  testing each slot of the vertex for coordinates that follow the surface.
- **Materials.** Each model's `.mtl` has one material per game material
  (named as the artists named them, e.g. `skin`, `GLASS_trans`), each with
  its own colour map and normal map, so the model imports fully textured.
  The game picks which of a material's textures is the colour map in its
  shaders; PDZExtract guesses it (first real-colour image, skipping masks,
  normal maps and tiny detail maps). Some materials only have mask textures
  and get their colour from shader values, so they show the mask instead.
- **Skeletons.** Each model is also written as a `.glb` (binary glTF) with
  its textures embedded. Models with joints get an armature and skin
  weights there, so they can be posed in Blender (File > Import > glTF).
  The `.glb` is in metres; the OBJ stays in centimetres.
- **Animations.** Every animation clip is decoded (named from its source
  path, e.g. `guns/magnum/reload`). Clips go into the `.glb` of each model in
  the same package whose skeleton they fit, so a gun's file carries its
  raise, fire and reload clips (Blender: Dope Sheet > Action Editor).
  Character clips mostly sit in packages without a body; those are written
  to `animations/` on a matching skeleton from elsewhere on the disc. Bone
  names are the same across characters, so any character's armature can
  play them: import both files and give the clip's action to the character.
  Clips with no matching skeleton (camera and vehicle-seat channels) are
  listed in the manifest as `animation-unmatched`. A handful of prototype
  camera clips use an uncompressed Euler format that isn't read yet.
- **Fonts.** The prototypes' fonts are real TrueType fonts and are
  extracted as they are. Later builds only ship pre-rendered glyphs at fixed
  sizes (`HandelGotDLig-24` is 24 px); these are traced into TrueType fonts
  made of square pixels, exact at that size, with a PNG sheet of the
  original anti-aliased glyphs.
- **Blender:** File > Import > Wavefront (.obj), then use Material Preview.
  Blender loads normal maps as sRGB; set each normal map image node's Color
  Space to Non-Color for correct shading.

## Formats in short

- Disc: XDVDFS. Map Packs: STFS (LIVE) packages.
- `.pkg`: Rare's CAFF container (version 28.01.05.0031), zlib-compressed in
  release builds. `.data` holds records, `.gpu` holds textures and
  vertex/index buffers in Xenos layout (tiled, big-endian). A symbol table at
  the end of `.data` names every block in both sections by its source file.
- Models: a `rendergraph` record holds the skeleton, vertex buffer
  descriptions, mesh nodes and one block per material. Material blocks list
  sampler records whose first field is the texture number; mesh nodes point
  up through their parents to the material they use.
- Animations: `r1anim.anm` blocks after each `.rba` (timed sound events).
  Bit-packed quaternion tracks (`QUAT_BITSTREAM`, `QUAT_BITSTREAM32`): a
  per-joint channel mask, a base value and bit width per channel, then
  fixed-size frames. See `pdzextract/anims.py` for the layout.
- `.xwb` / `.xsb`: XACT wave and sound banks, big-endian, early XACT version.
- `.vid`: Bink 1 video.
- `.str`: string table, UTF-16.

