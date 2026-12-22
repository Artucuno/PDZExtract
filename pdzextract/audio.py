"""XACT audio: wave banks (.xwb) hold the sounds, sound banks (.xsb) hold the
cue names the game plays them by. The wave banks carry no names of their own,
so names come from matching the two up.

Both are big-endian. PDZ uses an early XACT version: wave bank version 0x16
(prototypes) / 0x17, sound bank tool version 31.
"""
import os
import re
import shutil
import struct
import subprocess
import tempfile


# --- wave banks ------------------------------------------------------------

def parse_xwb(d):
    """-> (bank name, entries). Entry fields: index, codec (0 PCM, 1 XMA),
    channels, rate, bits, data."""
    sig, ver = struct.unpack_from(">4sI", d, 0)
    if sig != b"DNBW":
        raise ValueError("not a big-endian wave bank")
    segs = [struct.unpack_from(">II", d, 8 + i * 8) for i in range(5)]
    bo = segs[0][0]
    _, count = struct.unpack_from(">II", d, bo)
    name = d[bo + 8:bo + 72].split(b"\0")[0].decode("ascii", "replace")
    esz, nsz, _, compact = struct.unpack_from(">IIII", d, bo + 72)
    if compact:
        raise ValueError("compact wave banks aren't supported")
    names = []
    # From version 23 segment 3 holds entry names. In older banks it's the
    # XMA seek table instead. (No PDZ bank actually fills it in.)
    if ver >= 23 and segs[3][1] and nsz:
        for i in range(count):
            raw = d[segs[3][0] + i * nsz:segs[3][0] + (i + 1) * nsz]
            names.append(raw.split(b"\0")[0].decode("ascii", "replace"))
    entries = []
    for i in range(count):
        mo = segs[1][0] + i * esz
        _, fmt, po, pl, _, _ = struct.unpack_from(">6I", d, mo)
        entries.append(dict(
            index=i, name=names[i] if i < len(names) and names[i] else None,
            codec=fmt & 1, channels=(fmt >> 1) & 7, rate=(fmt >> 4) & 0x3FFFF, bits=fmt >> 31,
            data=d[segs[4][0] + po:segs[4][0] + po + pl]))
    return name, entries


def _riff(fmt_chunk, data):
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
            + b"data" + struct.pack("<I", len(data)) + data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def pcm_wav(e):
    bits = 16 if e["bits"] else 8
    data = e["data"]
    if bits == 16:  # stored big-endian
        a = bytearray(data[:len(data) & ~1])
        a[0::2], a[1::2] = data[1:len(a):2], data[0:len(a):2]
        data = bytes(a)
    ch, rate = e["channels"], e["rate"]
    fmt = struct.pack("<HHIIHH", 1, ch, rate, rate * ch * bits // 8, ch * bits // 8, bits)
    return _riff(fmt, data)


def xma_wav(e):
    """Raw XMA packets in a RIFF with an XMA2WAVEFORMATEX header. ffmpeg and
    vgmstream both read this."""
    ch, rate = e["channels"], e["rate"]
    blocks = max(1, (len(e["data"]) + 0xFFFF) // 0x10000)
    mask = {1: 0x4, 2: 0x3}.get(ch, 0)
    fmt = struct.pack("<HHIIHHH", 0x166, ch, rate, rate * ch * 2, 4 * ch, 16, 34)
    fmt += struct.pack("<HIIIIIIIBBH", 1 if ch <= 2 else (ch + 1) // 2, mask, 0, 0x10000,
                       0, 0, 0, 0, 0, 3, blocks)
    return _riff(fmt, e["data"])


# --- sound banks -----------------------------------------------------------

def parse_xsb(d):
    """-> (wave bank names, [(cue name, [(bank index, wave index), ...])])"""
    if d[:4] not in (b"KBDS", b"SDBK"):
        raise ValueError("not a sound bank")
    H = lambda o: struct.unpack_from(">H", d, o)[0]
    I = lambda o: struct.unpack_from(">I", d, o)[0]
    n_simple, n_complex = H(0x09), H(0x0B)
    n_banks = d[0x11]
    simple, complex_, bank_names, name_vals = I(0x1A), I(0x1E), I(0x32), I(0x3A)

    banks = [d[bank_names + i * 64:bank_names + (i + 1) * 64].split(b"\0")[0].decode("ascii", "replace")
             for i in range(n_banks)]

    names = []
    if name_vals not in (0, 0xFFFFFFFF):
        for i in range(n_simple + n_complex):
            o = I(name_vals + i * 6)
            names.append(d[o:d.find(b"\0", o)].decode("ascii", "replace") if o < len(d) else None)

    cues = []
    for i in range(n_simple):
        _, sound = struct.unpack_from(">BI", d, simple + i * 5)
        name = names[i] if i < len(names) else None
        try:
            waves = _sound_waves(d, sound)
        except (struct.error, IndexError):
            waves = []
        cues.append((name or f"cue{i:04d}", waves))
    # PDZ doesn't use complex cues (variation tables at cue level); none of
    # the banks in any build have them, so they're just listed without waves.
    for i in range(n_complex if complex_ != 0xFFFFFFFF else 0):
        k = n_simple + i
        cues.append((names[k] if k < len(names) and names[k] else f"cue{k:04d}", []))
    return banks, cues


def _sound_waves(d, so):
    H = lambda o: struct.unpack_from(">H", d, o)[0]
    I = lambda o: struct.unpack_from(">I", d, o)[0]
    flags = d[so]
    out = []
    p = so + 9  # flags, category, volume, pitch, priority, entry length
    if flags & 1:
        n_clips = d[p]
        p += 1
    else:
        out.append((d[p + 2], H(p)))
        p += 3
    if flags & 0x1E:  # RPC / DSP data
        p += H(p)
    if not flags & 1:
        return out
    for _ in range(n_clips):
        clip = I(p + 1)
        p += 5
        q = clip + 1
        for _ in range(d[clip]):
            kind = I(q) & 0x1F
            q += 7  # event header + 3 common bytes
            if kind == 1:  # play wave
                out.append((d[q + 2], H(q)))
                q += 4
            elif kind == 3:  # play one of several waves
                vtype, n = H(q + 1), H(q + 3)
                q += 9
                if vtype & 0x38:
                    break
                for _ in range(n):
                    out.append((d[q + 2], H(q)))
                    q += 5
            elif kind == 9:  # marker
                q += 4
            else:
                break  # other events don't play anything and vary in size
    return out


SAFE = re.compile(r"[^A-Za-z0-9_\-. ]+")


def safe_name(s):
    return SAFE.sub("_", s).strip(" .")[:96] or "_"


def wave_names(sound_banks):
    """sound_banks: iterable of raw .xsb bytes.
    -> {wave bank name (lower case): {wave index: name}}"""
    out = {}
    for d in sound_banks:
        try:
            banks, cues = parse_xsb(d)
        except (ValueError, struct.error, IndexError):
            continue
        for cue, waves in cues:
            per_bank = {}
            for b, w in waves:
                if b < len(banks):
                    per_bank.setdefault(banks[b].lower(), [])
                    if w not in per_bank[banks[b].lower()]:
                        per_bank[banks[b].lower()].append(w)
            for bank, ws in per_bank.items():
                table = out.setdefault(bank, {})
                for k, w in enumerate(ws):
                    label = cue if len(ws) == 1 else f"{cue}_{k + 1:02d}"
                    table.setdefault(w, label)
    return out


# --- output ----------------------------------------------------------------

def find_ffmpeg(hint=None):
    for c in (hint, os.environ.get("PDZEXTRACT_FFMPEG"), shutil.which("ffmpeg")):
        if c and os.path.isfile(c):
            return c
    return None


def write_bank(d, out_dir, names, ffmpeg=None, fmt="wav"):
    """Write every sound of a wave bank. Returns manifest records.

    PCM is written straight to WAV. XMA needs ffmpeg to decode; without it
    the sound is saved as a playable .xma file instead."""
    bank, entries = parse_xwb(d)
    os.makedirs(out_dir, exist_ok=True)
    used, records, todo = set(), [], []
    for e in entries:
        label = names.get(e["index"]) or e["name"]
        stem = f"{e['index']:04d}"
        if label:
            stem = safe_name(label)
            if stem.lower() in used:
                stem = f"{stem}_{e['index']:04d}"
        used.add(stem.lower())
        rec = dict(kind="audio", bank=bank, index=e["index"], name=label, channels=e["channels"],
                   rate=e["rate"], codec="xma" if e["codec"] else "pcm")
        records.append(rec)
        if not e["data"]:
            rec["kind"] = "audio-empty"
            continue
        src = xma_wav(e) if e["codec"] else pcm_wav(e)
        if ffmpeg and (e["codec"] or fmt != "wav"):
            todo.append((src, stem, rec))
        elif e["codec"]:
            rec["path"] = os.path.join(out_dir, stem + ".xma")
            with open(rec["path"], "wb") as f:
                f.write(src)
        else:
            rec["path"] = os.path.join(out_dir, stem + ".wav")
            with open(rec["path"], "wb") as f:
                f.write(src)
    if todo:
        _convert(todo, out_dir, ffmpeg, fmt)
    return records


CODECS = {"wav": ["-c:a", "pcm_s16le"], "flac": ["-c:a", "flac"], "ogg": ["-c:a", "libvorbis", "-q:a", "6"]}


def _convert(todo, out_dir, ffmpeg, fmt):
    tmp = tempfile.mkdtemp(prefix="pdzx_")
    try:
        # one ffmpeg run per batch of sounds, it's far quicker than one each
        for i in range(0, len(todo), 48):
            chunk = todo[i:i + 48]
            args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
            for k, (src, _, _) in enumerate(chunk):
                p = os.path.join(tmp, f"{k}.wav")
                with open(p, "wb") as f:
                    f.write(src)
                args += ["-i", p]
            for k, (_, stem, rec) in enumerate(chunk):
                rec["path"] = os.path.join(out_dir, f"{stem}.{fmt}")
                args += ["-map", f"{k}:a", *CODECS[fmt], rec["path"]]
            if subprocess.run(args, capture_output=True).returncode:
                for k, (_, stem, rec) in enumerate(chunk):
                    r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i",
                                        os.path.join(tmp, f"{k}.wav"), *CODECS[fmt], rec["path"]],
                                       capture_output=True, text=True)
                    if r.returncode:
                        rec["kind"] = "audio-error"
                        rec["error"] = r.stderr.strip()[:200]
                        rec.pop("path", None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
