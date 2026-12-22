"""Plans and runs an extraction. Work is split into one job per file and run
in worker processes; each worker opens the source itself.

Reading is done one worker at a time (a shared lock). On a hard drive, many
processes reading big files at once spend all their time seeking; this way
reads stay sequential and the decoding still runs in parallel."""
import json
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from . import anims, audio, gltf, models, text, textures
from .package import Package
from .sources import open_source

KINDS = ("models", "textures", "audio", "video", "text", "fonts", "files")
VIDEO_EXT = {".vid", ".bik", ".wmv"}
CONVERTED = {".pkg", ".xwb", ".str"} | VIDEO_EXT
SKIP_EXT = {".xex", ".exe"}  # game code, not assets

_src = None
_opts = None


class _LockedSource:
    def __init__(self, src, lock):
        self.src, self.lock = src, lock

    def read(self, path):
        with self.lock:
            return self.src.read(path)

    def copy(self, path, dst):
        with self.lock:
            self.src.copy(path, dst)


def _init(path, opts, lock):
    global _src, _opts
    _src = _LockedSource(open_source(path), lock)
    _opts = opts


def _clean(s):
    return re.sub(r"[^A-Za-z0-9_\-. ]+", "_", s).strip(" .") or "_"


def _out_rel(rel):
    """Output path for a source file, without the pdz/ASSETS prefix."""
    parts = rel.split("/")
    low = [p.lower() for p in parts]
    if "assets" in low:
        parts = parts[low.index("assets") + 1:]
    return "/".join(parts)


def package_dir(rel, label):
    parts = [p for p in _out_rel(rel).split("/") if p.lower() not in ("packagedata", "loc")]
    stem = os.path.splitext(parts[-1])[0]
    parts[-1] = f"{stem}_{_clean(label)}" if label else stem
    return "/".join(parts)


# --- jobs ------------------------------------------------------------------

def _clips_for(m, clips):
    """Clips whose joints (nearly) all exist in the model's skeleton."""
    names = {j["name"].lower() for j in m.get("skeleton") or []}
    if not names:
        return []
    out = []
    for cname, an in clips:
        hits = sum(j.lower() in names for j in an["joints"])
        if hits >= max(1, 0.8 * len(an["joints"])):
            out.append((cname, an))
    return out


def job_clips(rel, items):
    """Clips whose model is in another package: items = [(offset, name, skeleton)]."""
    pkg = Package(_src.read(rel), rel)
    pdir = package_dir(rel, pkg.label())
    recs = []
    for off, cname, skel in items:
        try:
            an = anims.read(pkg, off)
            dst = os.path.join(_opts["out"], "animations", pdir, _clean(cname.replace("/", "_")) + ".glb")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            gltf.write_skeleton_glb(dst, cname, skel["joints"], [(cname, an)], 0.01)
            recs.append(dict(kind="animation", source=rel, name=cname, skeleton=skel["name"], path=dst))
        except Exception as e:
            recs.append(dict(kind="animation-error", source=rel, name=cname, error=f"{type(e).__name__}: {e}"[:200]))
    return recs


def _match_clips(pending, skeletons):
    """Pick, for each leftover clip, the skeleton that has the most of its
    joints (at least 80%), preferring smaller skeletons on ties."""
    index = []
    for sk in skeletons.values():
        index.append((set(j["name"].lower() for j in sk["joints"]), sk))
    by_pkg, missing = {}, []
    for c in pending:
        want = [j.lower() for j in c["joints"]]
        best, score = None, 0
        for names, sk in index:
            hits = sum(j in names for j in want)
            key = (hits, -len(names))
            if hits >= max(1, 0.8 * len(want)) and (best is None or key > score):
                best, score = sk, key
        if best is None:
            missing.append(c)
        else:
            by_pkg.setdefault(c["source"], []).append((c["offset"], c["name"], best))
    return by_pkg, missing


def job_package(rel):
    from PIL import Image

    out, kinds = _opts["out"], _opts["kinds"]
    recs = []
    try:
        pkg = Package(_src.read(rel), rel)
    except Exception as e:
        return [dict(kind="package-error", source=rel, error=str(e)[:200])]
    label = pkg.label()
    pdir = package_dir(rel, label)
    recs.append(dict(kind="package", source=rel, label=label, damaged=pkg.damaged, entries=len(pkg.entry_names())))

    texs = textures.read(pkg) if ("textures" in kinds or "models" in kinds) else []
    decoded = {}

    def image(t):
        # models and the textures folder often want the same texture
        key = (t["offset"], t["fmt"], t["width"], t["height"])
        if key not in decoded:
            try:
                decoded[key] = textures.decode(t, pkg)
            except Exception:
                decoded[key] = None
        return decoded[key]

    clips, offsets, used = [], {}, set()
    if "models" in kinds:
        for cname, off in anims.find(pkg):
            try:
                clips.append((cname, anims.read(pkg, off)))
                offsets[cname] = off
            except Exception as e:
                recs.append(dict(kind="animation-error", source=rel, name=cname, error=str(e)[:200]))
        try:
            found = models.load(pkg)
        except Exception as e:
            found = []
            recs.append(dict(kind="model-error", source=rel, error=str(e)[:200]))
        seen = set()
        for m in found:
            if m.get("skeleton"):
                recs.append(dict(kind="_skeleton", name=m["name"], joints=[
                    dict(name=j["name"], parent=j["parent"], local=list(j["local"]), world=list(j["world"]))
                    for j in m["skeleton"]]))
            name = _clean(m["name"])
            if name in seen:
                name = f"{name}_{len(seen)}"
            seen.add(name)
            if not m["vbs"] or not m["pieces"]:
                continue  # skeleton or other mesh-less rendergraph
            if m["base"] is None:
                recs.append(dict(kind="model-error", source=rel, name=m["name"], error="geometry not found"))
                continue
            mdir = os.path.join(out, "models", pdir, name)
            os.makedirs(mdir, exist_ok=True)
            imgs, files = [], []
            for k, t in enumerate(m["textures"]):
                im = image(t)
                imgs.append(im)
                tname = _clean(t["name"].replace("aid_texture_", "")) if t["name"] else f"{name}_tex{k}"
                fname = f"{tname}.png"
                if im is not None:
                    Image.fromarray(im, "RGBA").save(os.path.join(mdir, fname), compress_level=1)
                files.append(fname if im is not None else None)
            mats = models.obj_materials(m, imgs, files, name)
            try:
                r = models.mesh(m, pkg)
            except Exception as e:
                recs.append(dict(kind="model-error", source=rel, name=m["name"], error=str(e)[:200]))
                continue
            if not len(r["t"]):
                recs.append(dict(kind="model-error", source=rel, name=m["name"], error="no readable mesh pieces"))
                continue
            path = os.path.join(mdir, name + ".obj")
            models.write_obj(path, name, r, mats)
            pngs = {}
            for mt in mats:
                for f in (mt.get("diffuse"), mt.get("normal")):
                    if f and f not in pngs:
                        with open(os.path.join(mdir, f), "rb") as fh:
                            pngs[f] = fh.read()
            # centimetres -> metres when the model's scale is known
            mine = _clips_for(m, clips)
            gltf.write_glb(path[:-4] + ".glb", name, r, mats, pngs, m, 0.01 if m.get("pos_scale") else 1.0, mine)
            for cname, _ in mine:
                used.add(cname)
                recs.append(dict(kind="animation", source=rel, name=cname, model=m["name"], path=path[:-4] + ".glb"))
            recs.append(dict(kind="model", source=rel, name=m["name"], path=path, vertices=len(r["v"]),
                             triangles=len(r["t"]), joints=len(m.get("skeleton") or []),
                             textures=[f for f in files if f]))

    for cname, an in clips:
        if cname not in used:
            recs.append(dict(kind="_clip", source=rel, label=label, name=cname, offset=offsets[cname],
                             joints=an["joints"]))

    if "textures" in kinds and texs:
        tdir = os.path.join(out, "textures", pdir)
        os.makedirs(tdir, exist_ok=True)
        used = set()
        for t in texs:
            stem = _clean(t["name"].replace("aid_texture_", "")) if t["name"] else f"texture_{t['index']:03d}"
            if stem.lower() in used:
                stem = f"{stem}_{t['index']:03d}"
            used.add(stem.lower())
            rec = dict(kind="texture", source=rel, name=t["name"], format=textures.format_name(t["fmt"]),
                       width=t["width"], height=t["height"], placement=t.get("placement"))
            if t.get("error"):
                rec.update(kind="texture-error", error=t["error"])
                recs.append(rec)
                break
            im = image(t)
            if im is None:
                rec.update(kind="texture-error", error="decode failed")
            else:
                rec["path"] = os.path.join(tdir, stem + ".png")
                Image.fromarray(im, "RGBA").save(rec["path"], compress_level=1)
            recs.append(rec)
    return recs


def job_bank(rel):
    out = _opts["out"]
    d = _src.read(rel)
    try:
        bank, _ = audio.parse_xwb(d)
    except Exception as e:
        return [dict(kind="audio-error", source=rel, error=str(e)[:200])]
    parent = os.path.dirname(_out_rel(rel))
    # keep language folders apart (english/, french/ ...) but drop the audio/ level
    sub = [p for p in parent.split("/") if p and p.lower() != "audio"]
    bdir = os.path.join(out, "audio", *sub, _clean(bank))
    recs = audio.write_bank(d, bdir, _opts["names"].get(bank.lower(), {}), _opts["ffmpeg"], _opts["audio_format"])
    for r in recs:
        r["source"] = rel
    return recs


def job_text(rel):
    dst = os.path.join(_opts["out"], "text", os.path.splitext(_out_rel(rel))[0] + ".txt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        body = text.to_text(_src.read(rel))
    except Exception as e:
        return [dict(kind="text-error", source=rel, error=str(e)[:200])]
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    return [dict(kind="text", source=rel, path=dst)]


def job_video(rel):
    import subprocess
    base = os.path.join(_opts["out"], "video", _out_rel(rel))
    ext = os.path.splitext(rel)[1].lower()
    os.makedirs(os.path.dirname(base), exist_ok=True)
    ff = _opts["ffmpeg"]
    # .vid files are plain Bink videos
    dst = os.path.splitext(base)[0] + (".bik" if ext == ".vid" else ext)
    _src.copy(rel, dst)
    if _opts["convert_video"] and ff:
        mp4 = os.path.splitext(base)[0] + ".mp4"
        r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", dst, "-c:v", "libx264",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", mp4], capture_output=True)
        if r.returncode == 0:
            os.remove(dst)
            return [dict(kind="video", source=rel, path=mp4)]
    return [dict(kind="video", source=rel, path=dst)]


def job_file(rel):
    dst = os.path.join(_opts["out"], "files", rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    _src.copy(rel, dst)
    return [dict(kind="file", source=rel, path=dst)]


def job_font(rel):
    from . import fonts
    family, stem = fonts.family_for(rel)
    sub = os.path.dirname(_out_rel(rel))
    if fonts.kind(rel) == "fnt":
        sub = os.path.dirname(sub)  # .../darkxuifont/<name>/default.fnt -> one file per name
    dst = os.path.join(_opts["out"], "fonts", sub, stem + ".ttf")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    d = _src.read(rel)
    try:
        if fonts.kind(rel) == "fnt":
            ttf, info = fonts.fnt_to_ttf(d, family)
        else:
            font = fonts.read_cache(d)
            ttf = fonts.cache_to_ttf(font, family)
            fonts.cache_sheet(font).save(dst[:-4] + ".png")
            info = dict(glyphs=len(font["glyphs"]), size=font["size"])
    except Exception as e:
        return [dict(kind="font-error", source=rel, error=f"{type(e).__name__}: {e}"[:200])]
    with open(dst, "wb") as f:
        f.write(ttf)
    return [dict(kind="font", source=rel, name=family, path=dst, **info)]


JOBS = {"package": job_package, "bank": job_bank, "text": job_text, "video": job_video, "font": job_font,
        "file": job_file}


# --- planning --------------------------------------------------------------

def fonts_kind(rel):
    from .fonts import kind
    return kind(rel)


def plan(src, kinds):
    jobs = []
    for rel, size in sorted(src.files.items(), key=lambda x: -x[1]):
        ext = os.path.splitext(rel)[1].lower()
        if ext == ".pkg" and ({"models", "textures"} & kinds):
            jobs.append(("package", rel, size))
        elif ext == ".xwb" and "audio" in kinds:
            jobs.append(("bank", rel, size))
        elif ext == ".str" and "text" in kinds:
            jobs.append(("text", rel, size))
        elif ext in VIDEO_EXT and "video" in kinds:
            jobs.append(("video", rel, size))
        elif "fonts" in kinds and fonts_kind(rel):
            jobs.append(("font", rel, size))
        elif "files" in kinds and ext not in CONVERTED and ext not in SKIP_EXT:
            jobs.append(("file", rel, size))
    return jobs


def run(path, out, kinds, jobs_n=None, ffmpeg=None, audio_format="wav", convert_video=False,
        build=None, log=print):
    src = open_source(path)
    kinds = set(kinds)
    names = {}
    if "audio" in kinds:
        xsb = [src.read(p) for p in src.files if p.lower().endswith(".xsb")]
        names = audio.wave_names(xsb)
    todo = plan(src, kinds)
    src.close()
    os.makedirs(out, exist_ok=True)
    opts = dict(out=out, kinds=kinds, names=names, ffmpeg=ffmpeg, audio_format=audio_format,
                convert_video=convert_video)

    counts = {}
    skeletons, pending = {}, []
    start = time.time()
    manifest_path = os.path.join(out, "manifest.jsonl")
    n = len(todo)
    workers = jobs_n or max(1, min(16, (os.cpu_count() or 2) - 1))
    ctx = multiprocessing.get_context("spawn")
    lock = ctx.Lock()
    with open(manifest_path, "w", encoding="utf-8") as man, \
            ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(path, opts, lock)) as pool:
        futures = {pool.submit(JOBS[kind], rel): (kind, rel) for kind, rel, _ in todo}
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                kind, rel = futures[fut]
                try:
                    recs = fut.result()
                except Exception as e:
                    recs = [dict(kind=f"{kind}-error", source=rel, error=f"{type(e).__name__}: {e}"[:300])]
                for r in recs:
                    if r["kind"] == "_skeleton":
                        skeletons.setdefault(tuple(j["name"] for j in r["joints"]), r)
                        continue
                    if r["kind"] == "_clip":
                        pending.append(r)
                        continue
                    if "path" in r:
                        r["path"] = os.path.relpath(r["path"], out).replace(os.sep, "/")
                    counts[r["kind"]] = counts.get(r["kind"], 0) + 1
                    man.write(json.dumps(r) + "\n")
                log(f"[{i:>{len(str(n))}}/{n}] {rel}")
            # animations whose model is in another package
            by_pkg, missing = _match_clips(pending, skeletons)
            for c in missing:
                counts["animation-unmatched"] = counts.get("animation-unmatched", 0) + 1
                man.write(json.dumps(dict(kind="animation-unmatched", source=c["source"], name=c["name"])) + "\n")
            if by_pkg:
                log(f"writing {sum(len(v) for v in by_pkg.values())} animations for models in other packages")
            futs = [pool.submit(job_clips, rel, items) for rel, items in by_pkg.items()]
            for fut in as_completed(futs):
                for r in fut.result():
                    if "path" in r:
                        r["path"] = os.path.relpath(r["path"], out).replace(os.sep, "/")
                    counts[r["kind"]] = counts.get(r["kind"], 0) + 1
                    man.write(json.dumps(r) + "\n")
        except KeyboardInterrupt:
            # don't wait for the running jobs, end the workers now
            procs = list((getattr(pool, "_processes", None) or {}).values())
            for proc in procs:
                proc.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    took = time.time() - start
    _write_summary(out, path, build, counts, took)
    return counts, took


def _write_summary(out, path, build, counts, took):
    lines = [f"source: {os.path.abspath(path)}"]
    if build:
        lines.append(f"build:  {build.name} ({build.id})")
    lines.append(f"time:   {took:.0f}s")
    lines.append("")
    for k in sorted(counts):
        lines.append(f"{k:16} {counts[k]}")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
