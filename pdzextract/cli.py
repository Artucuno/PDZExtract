import argparse
import os
import sys

from . import __version__
from .audio import find_ffmpeg
from .detect import detect
from .extract import KINDS, run
from .sources import open_source


def _kinds(s):
    out = [k.strip() for k in s.split(",") if k.strip()]
    bad = [k for k in out if k not in KINDS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown kind {', '.join(bad)} (choose from {', '.join(KINDS)})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="pdzextract",
        description="Extract models, textures, audio, video and text from Perfect Dark Zero.",
        epilog="INPUT can be a disc image (.iso), a Marketplace download (STFS) or a folder of game files.")
    ap.add_argument("input")
    ap.add_argument("-o", "--out", help="output folder (default: ./<build id>)")
    ap.add_argument("--only", type=_kinds, metavar="KINDS", help=f"comma list of: {','.join(KINDS)}")
    ap.add_argument("--skip", type=_kinds, metavar="KINDS", default=[], help="kinds to leave out")
    ap.add_argument("--info", action="store_true", help="just print what the input is")
    ap.add_argument("--list", action="store_true", help="list the files in the input and exit")
    ap.add_argument("-j", "--jobs", type=int, help="worker processes (default: CPU count - 1, at most 16)")
    ap.add_argument("--ffmpeg", help="path to ffmpeg (otherwise PDZEXTRACT_FFMPEG or PATH)")
    ap.add_argument("--audio-format", choices=("wav", "flac", "ogg"), default="wav")
    ap.add_argument("--convert-video", action="store_true", help="convert Bink videos to MP4 (needs ffmpeg)")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"pdzextract {__version__}")
    a = ap.parse_args(argv)

    if not os.path.exists(a.input):
        ap.error(f"{a.input}: no such file or folder")
    try:
        src = open_source(a.input)
    except (ValueError, OSError) as e:
        ap.error(f"{a.input}: {e}")

    if a.list:
        for p, size in sorted(src.files.items()):
            print(f"{size:>12}  {p}")
        return

    build = detect(src)
    total = sum(src.files.values())
    src.close()
    print(f"{build.name} [{build.id}]{'' if build.exact else ' (best guess)'}")
    print(f"{len(src.files)} files, {total / 2**20:.0f} MiB ({src.kind})")
    if a.info:
        return
    if build.id == "not-pdz":
        sys.exit("no game packages found, is this the right input?")

    kinds = [k for k in (a.only or KINDS) if k not in a.skip]
    ffmpeg = find_ffmpeg(a.ffmpeg)
    if "audio" in kinds and not ffmpeg:
        print("ffmpeg not found: XMA sounds will be saved as .xma instead of decoded audio")
    if a.convert_video and not ffmpeg:
        print("ffmpeg not found: videos will be copied as they are")

    out = a.out or os.path.join(".", build.id)
    print(f"writing to {out}")
    log = (lambda s: None) if a.quiet else (lambda s: print(s, flush=True))
    try:
        counts, took = run(a.input, out, kinds, a.jobs, ffmpeg, a.audio_format, a.convert_video, build, log)
    except KeyboardInterrupt:
        sys.exit("stopped")

    print(f"done in {took:.0f}s")
    for k in sorted(counts):
        print(f"  {k:16} {counts[k]}")


if __name__ == "__main__":
    main()
