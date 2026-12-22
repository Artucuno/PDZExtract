"""Fonts, converted to TrueType.

Two formats:

  aid/darkxuifont/<name>/default.fnt (July-September prototypes)
      a CAFF package holding a subset TrueType font. It is missing tables
      Windows wants (maxp, OS/2, post), so those are added and the name table
      is rewritten.

  fonts/<Face>-<size> (September 2 onwards, retail)
      a glyph cache: pre-rendered anti-aliased glyphs. Each glyph is traced
      into square pixels, so the font looks exact at its original size.
      A PNG sheet of the real anti-aliased glyphs is written next to it.

Glyph cache layout (big-endian):
  0x400  u32 version (3), UTF-16 face name, +0x44 float point size,
         +0x64 record table offset, +0x68 last character, +0x70 glyph count
  char map: u32 glyph number per character code, right before the records
  records (16 bytes): u16 advance, packed size, width, height, s16 x offset,
         u16 rows above the baseline, u32 file offset
  pixels: 4-bit alpha, run-length packed (see _unpack)
"""
import os
import re
import struct
import time

FACE_NAMES = {"zerotwos": "Zero Twos", "handgotl": "Handel Gothic D Light",
              "ZeroTwos": "Zero Twos", "HandelGotDLig": "Handel Gothic D Light"}

CACHE_RE = re.compile(r"^(.+)-(\d+)$")


def kind(rel):
    """"fnt", "cache" or None for a file path from the disc."""
    parts = rel.replace("\\", "/").split("/")
    if rel.lower().endswith(".fnt") and any(p.lower() == "darkxuifont" for p in parts):
        return "fnt"
    if len(parts) >= 2 and parts[-2].lower().startswith("fonts") and CACHE_RE.match(parts[-1]):
        return "cache"
    return None


# --- writing TrueType -------------------------------------------------------

def _checksum(data):
    data += b"\0" * (-len(data) % 4)
    return sum(struct.unpack(f">{len(data) // 4}I", data)) & 0xFFFFFFFF


def _sfnt(tables):
    tags = sorted(tables)
    n = len(tags)
    es = 1
    while es * 2 <= n:
        es *= 2
    header = struct.pack(">IHHHH", 0x00010000, n, es * 16, es.bit_length() - 1, n * 16 - es * 16)
    tables["head"] = tables["head"][:8] + b"\0\0\0\0" + tables["head"][12:]
    offset = 12 + 16 * n
    directory, body = b"", b""
    for tag in tags:
        data = tables[tag]
        directory += struct.pack(">4sIII", tag.encode(), _checksum(data), offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    font = bytearray(header + directory + body)
    head_at = offset + sum(len(tables[t]) + (-len(tables[t]) % 4) for t in tags[:tags.index("head")])
    struct.pack_into(">I", font, head_at + 8, (0xB1B0AFBA - _checksum(bytes(font))) & 0xFFFFFFFF)
    return bytes(font)


def _name_table(family, note=""):
    recs = [(1, family), (2, "Regular"), (3, f"{family} Regular"), (4, family), (5, "Version 1.0"),
            (6, re.sub(r"[^A-Za-z0-9-]", "", family) or "PDZFont")]
    if note:
        recs.append((10, note))
    strings, records = b"", b""
    for nid, text in recs:
        raw = text.encode("utf-16-be")
        records += struct.pack(">HHHHHH", 3, 1, 0x409, nid, len(raw), len(strings))
        strings += raw
    return struct.pack(">HHH", 0, len(recs), 6 + 12 * len(recs)) + records + strings


def _post():
    return struct.pack(">IiHhIIIII", 0x00030000, 0, 0, 0, 0, 0, 0, 0, 0)


def _os2(ascent, descent, avg_width, first, last):
    return (struct.pack(">HhHHHhhhhhhhhhhh", 3, avg_width, 400, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + b"\0" * 10 + struct.pack(">IIII", 1, 0, 0, 0) + b"PDZ "
            + struct.pack(">HHHhhhHH", 0x40, max(0, min(first, 0xFFFF)), min(last, 0xFFFF),
                          ascent, -descent, 0, ascent, descent)
            + struct.pack(">II", 1, 0) + struct.pack(">hhHHH", 0, 0, 0, 32, 0))


def _cmap(char_to_gid):
    codes = sorted(c for c in char_to_gid if c <= 0xFFFE)
    segs = []
    for c in codes:
        if segs and segs[-1][1] == c - 1:
            segs[-1][1] = c
        else:
            segs.append([c, c])
    segs.append([0xFFFF, 0xFFFF])
    n = len(segs)
    ends = starts = deltas = ranges = b""
    ids = []
    for i, (s, e) in enumerate(segs):
        ends += struct.pack(">H", e)
        starts += struct.pack(">H", s)
        if s == 0xFFFF:
            deltas += struct.pack(">h", 1)
            ranges += struct.pack(">H", 0)
            continue
        deltas += struct.pack(">h", 0)
        ranges += struct.pack(">H", 2 * (n - i) + 2 * len(ids))
        ids += [char_to_gid[c] for c in range(s, e + 1)]
    es = 1
    while es * 2 <= n:
        es *= 2
    body = (struct.pack(">HHHH", 2 * n, 2 * es, es.bit_length() - 1, 2 * n - 2 * es)
            + ends + b"\0\0" + starts + deltas + ranges + struct.pack(f">{len(ids)}H", *ids))
    return struct.pack(">HHHHI", 0, 1, 3, 1, 12) + struct.pack(">HHH", 4, 6 + len(body), 0) + body


# --- .fnt -------------------------------------------------------------------

def _cmap_codes(cmap):
    codes = set()
    n = struct.unpack_from(">H", cmap, 2)[0]
    for i in range(n):
        off = struct.unpack_from(">I", cmap, 8 + 8 * i)[0]
        if struct.unpack_from(">H", cmap, off)[0] != 4:
            continue
        segx2 = struct.unpack_from(">H", cmap, off + 6)[0]
        ends = struct.unpack_from(f">{segx2 // 2}H", cmap, off + 14)
        starts = struct.unpack_from(f">{segx2 // 2}H", cmap, off + 16 + segx2)
        for s, e in zip(starts, ends):
            if s != 0xFFFF:
                codes.update(range(s, e + 1))
    return sorted(codes)


def fnt_to_ttf(data, family):
    # the sfnt header sits inside the package; find it by its table tags
    start = data.find(b"\x00\x01\x00\x00", 0x100)
    while start >= 0 and data[start + 12:start + 16] not in (b"cmap", b"glyf", b"head", b"OS/2"):
        start = data.find(b"\x00\x01\x00\x00", start + 1)
    if start < 0:
        raise ValueError("no TrueType data")
    n = struct.unpack_from(">H", data, start + 4)[0]
    tables = {}
    for i in range(n):
        tag, _, off, length = struct.unpack_from(">4sIII", data, start + 12 + 16 * i)
        tables[tag.decode("latin-1")] = data[start + off:start + off + length]
    head, hhea, loca = tables["head"], tables["hhea"], tables["loca"]
    if struct.unpack_from(">h", head, 50)[0]:
        offs = list(struct.unpack(f">{len(loca) // 4}I", loca))
    else:
        offs = [o * 2 for o in struct.unpack(f">{len(loca) // 2}H", loca)]
    count = min(struct.unpack_from(">H", hhea, 34)[0], len(offs) - 1)
    ascent, descent = struct.unpack_from(">hh", hhea, 4)
    hmtx = tables["hmtx"]
    widths = [struct.unpack_from(">H", hmtx, 4 * i)[0] for i in range(min(count, len(hmtx) // 4))]
    max_pts = max_contours = 0
    for i in range(count):
        a, b = offs[i], offs[i + 1]
        if b - a >= 10:
            nc = struct.unpack_from(">h", tables["glyf"], a)[0]
            if nc > 0:
                last = struct.unpack_from(f">{nc}H", tables["glyf"], a + 10)[-1]
                max_pts, max_contours = max(max_pts, last + 1), max(max_contours, nc)
    codes = _cmap_codes(tables["cmap"]) or [32, 126]
    tables["maxp"] = struct.pack(">IHHHHHHHHHHHHHH", 0x00010000, count, max_pts, max_contours,
                                 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0)
    tables["post"] = _post()
    tables["OS/2"] = _os2(ascent, -descent, int(sum(widths) / max(1, len(widths))), min(codes), max(codes))
    tables["name"] = _name_table(family, "Extracted from Perfect Dark Zero")
    return _sfnt(tables), dict(glyphs=count, characters=len(codes))


# --- glyph caches -----------------------------------------------------------

# packed run lengths for mode-2 bytes: low 3 bits -> (alpha level, count)
_RUN = {1: (7, 4), 2: (7, 3), 3: (7, 2), 4: (0, 5), 5: (0, 4), 6: (0, 3), 7: (0, 2)}


def _unpack(data, count):
    """Alpha values 0-15, one per pixel. Top two bits of each byte: 0/1 = run of
    transparent/solid pixels (0 with length 0 = one literal 16-bit pixel),
    2 = one 3-bit alpha level plus an optional short run, 3 = two levels."""
    out, i = [], 0
    while len(out) < count and i < len(data):
        b = data[i]
        mode = b >> 6
        if mode < 2:
            run = b & 0x3F
            if run == 0 and mode == 0:
                out.append(((data[i + 1] << 8) | data[i + 2]) >> 12)
                i += 3
                continue
            out.extend([0 if mode == 0 else 15] * run)
        elif mode == 2:
            q = (b >> 3) & 7
            out.append(q * 2 + (q & 1))
            if b & 7:
                q2, n = _RUN[b & 7]
                out.extend([q2 * 2 + (q2 & 1)] * n)
        else:
            for q in ((b >> 3) & 7, b & 7):
                out.append(q * 2 + (q & 1))
        i += 1
    return out[:count] + [0] * (count - len(out))


def read_cache(d):
    h = 0x400
    if struct.unpack_from(">I", d, h)[0] != 3:
        raise ValueError("not a glyph cache")
    name = d[h + 4:h + 0x44].decode("utf-16-be", "replace").split("\0")[0]
    size = struct.unpack_from(">f", d, h + 0x44)[0]
    f = struct.unpack_from(">16I", d, h + 0x48)
    rec_off, last_char, count = f[7], f[8], f[10]
    map_off = rec_off - 4 * (last_char + 1)
    cmap = {c: struct.unpack_from(">I", d, map_off + 4 * c)[0] for c in range(last_char + 1)}
    glyphs = []
    for g in range(count):
        adv, psize, w, ht, xoff, yoff, off = struct.unpack_from(">HHHHhHI", d, rec_off + 16 * g)
        glyphs.append(dict(advance=adv, w=w, h=ht, xoff=xoff, yoff=yoff, alpha=_unpack(d[off:off + psize], w * ht)))
    return dict(name=name, size=size, cmap=cmap, glyphs=glyphs)


def _outline(alpha, w, h, yoff, xoff, unit, threshold=8):
    """Pixels at or above the threshold as rectangles (equal runs on
    consecutive rows merged). Returns glyf data and its bounding box."""
    rows = []
    for r in range(h):
        runs, x = [], 0
        while x < w:
            if alpha[r * w + x] >= threshold:
                x0 = x
                while x < w and alpha[r * w + x] >= threshold:
                    x += 1
                runs.append((x0, x))
            else:
                x += 1
        rows.append(runs)
    rects, open_ = [], {}
    for r, runs in enumerate(rows + [[]]):
        nxt = {run: open_.pop(run, r) for run in runs}
        rects += [(x0, x1, r0, r) for (x0, x1), r0 in open_.items()]
        open_ = nxt
    if not rects:
        return b"", None
    pts = []
    for x0, x1, r0, r1 in rects:
        top, bottom = (yoff - r0) * unit, (yoff - r1) * unit
        left, right = (x0 + xoff) * unit, (x1 + xoff) * unit
        pts += [(left, top), (right, top), (right, bottom), (left, bottom)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    ends = [4 * i + 3 for i in range(len(rects))]
    data = struct.pack(">hhhhh", len(rects), *bbox) + struct.pack(f">{len(ends)}H", *ends) + b"\0\0"
    data += b"\x01" * len(pts)
    dx = dy = b""
    px = py = 0
    for x, y in pts:
        dx += struct.pack(">h", x - px)
        dy += struct.pack(">h", y - py)
        px, py = x, y
    data += dx + dy
    return data + b"\0" * (-len(data) % 4), bbox


def cache_to_ttf(font, family):
    unit = 64
    glyphs = font["glyphs"]
    ascent = max([g["yoff"] for g in glyphs] + [1])
    descent = max([g["h"] - g["yoff"] for g in glyphs] + [0])
    glyf, loca = b"", [0, 0]
    hmtx = struct.pack(">Hh", unit * 4, 0)  # empty .notdef
    box = [10 ** 6, 10 ** 6, -10 ** 6, -10 ** 6]
    max_pts = max_cont = 0
    for g in glyphs:
        data, bbox = _outline(g["alpha"], g["w"], g["h"], g["yoff"], g["xoff"], unit)
        glyf += data
        loca.append(len(glyf))
        hmtx += struct.pack(">Hh", g["advance"] * unit, bbox[0] if bbox else 0)
        if bbox:
            box = [min(box[0], bbox[0]), min(box[1], bbox[1]), max(box[2], bbox[2]), max(box[3], bbox[3])]
            nc = struct.unpack_from(">h", data, 0)[0]
            max_cont, max_pts = max(max_cont, nc), max(max_pts, 4 * nc)
    if box[0] > box[2]:
        box = [0, 0, 0, 0]
    n = len(glyphs) + 1
    char_to_gid = {c: gid + 1 for c, gid in font["cmap"].items() if gid < len(glyphs) and (gid or c == 32)}
    char_to_gid.setdefault(32, font["cmap"].get(32, 0) + 1)
    now = int(time.time()) + 2082844800  # seconds since 1904
    head = struct.pack(">IIIIHHqqhhhhHHhhh", 0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0x000B,
                       unit * max(1, round(font["size"])), now, now, *box, 0, 8, 2, 1, 0)
    adv_max = max((g["advance"] for g in glyphs), default=1) * unit
    hhea = struct.pack(">IhhhHhhhhhhhhhhhH", 0x00010000, ascent * unit, -descent * unit, 0, adv_max,
                       0, 0, box[2], 1, 0, 0, 0, 0, 0, 0, 0, n)
    tables = {
        "head": head, "hhea": hhea, "hmtx": hmtx, "glyf": glyf, "post": _post(),
        "maxp": struct.pack(">IHHHHHHHHHHHHHH", 0x00010000, n, max_pts, max_cont, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0),
        "loca": struct.pack(f">{len(loca)}I", *loca), "cmap": _cmap(char_to_gid),
        "name": _name_table(family, f"Traced from Perfect Dark Zero's pre-rendered glyphs; "
                                    f"exact at {round(font['size'])} px"),
        "OS/2": _os2(ascent * unit, descent * unit,
                     int(sum(g["advance"] for g in glyphs) / max(1, len(glyphs))) * unit,
                     min(char_to_gid), max(c for c in char_to_gid if c <= 0xFFFF)),
    }
    return _sfnt(tables)


def cache_sheet(font, cols=32):
    """The glyphs with their real anti-aliasing, white on transparent."""
    import numpy as np
    from PIL import Image
    glyphs = font["glyphs"]
    cw = max(g["w"] + max(0, g["xoff"]) for g in glyphs) + 2
    ch = max(g["h"] for g in glyphs) + 2
    rows = (len(glyphs) + cols - 1) // cols
    a = np.zeros((rows * ch, cols * cw), np.uint8)
    for i, g in enumerate(glyphs):
        if not g["w"] or not g["h"]:
            continue
        ox, oy = (i % cols) * cw + 1 + max(0, g["xoff"]), (i // cols) * ch + 1
        a[oy:oy + g["h"], ox:ox + g["w"]] = np.array(g["alpha"], np.uint8).reshape(g["h"], g["w"]) * 17
    img = np.dstack([np.full_like(a, 255), a])
    return Image.fromarray(img, "LA")


def family_for(rel):
    parts = rel.replace("\\", "/").split("/")
    if kind(rel) == "fnt":
        face = parts[-2]
        return f"PDZ {FACE_NAMES.get(face, face)}", face
    m = CACHE_RE.match(parts[-1])
    face, size = m.group(1), m.group(2)
    extra = parts[-2][5:]  # fontsjapanese -> japanese
    name = f"PDZ {FACE_NAMES.get(face, face)} {size}" + (f" {extra.title()}" if extra else "")
    return name, parts[-1]
