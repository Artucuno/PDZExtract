"""Textures stored in packages.

Every texture has a 96-byte record in .data that starts with "texture\\0" and a
version string. The parts we use:
  +0x18  fetch constant dword 1: format (low 6 bits), endian swap (bits 6-7),
         tiled (bit 8)
  +0x24  width, height (u16)
  +0x2C  mip level count
The pixels sit back to back in .gpu in Xenos layout: tiled base level, then the
mips at power-of-two pitches with a packed tail for the small ones. The
records don't store their .gpu offsets, so those are rebuilt from the sizes.
Packages that also hold geometry interleave it with the textures; that part
is a best guess (see place()).
"""
import re
import struct

import numpy as np

# format -> (block width, block height, bytes per block, name)
FORMATS = {
    0x02: (1, 1, 1, "8"), 0x03: (1, 1, 2, "1_5_5_5"), 0x04: (1, 1, 2, "5_6_5"), 0x05: (1, 1, 2, "6_5_5"),
    0x06: (1, 1, 4, "8_8_8_8"), 0x07: (1, 1, 4, "2_10_10_10"), 0x0A: (1, 1, 2, "8_8"),
    0x0F: (1, 1, 2, "4_4_4_4"), 0x12: (4, 4, 8, "DXT1"), 0x13: (4, 4, 16, "DXT3"),
    0x14: (4, 4, 16, "DXT5"), 0x31: (4, 4, 16, "DXN"), 0x3A: (4, 4, 8, "DXT3A"), 0x3B: (4, 4, 8, "DXT5A"),
}
TEX_RE = re.compile(rb"texture\x00\d\d\.\d\d\.\d\d\.\d{4}\x00")
REC_RE = re.compile(rb"([a-z_]{3,24})\x00(\d\d\.\d\d\.\d\d\.\d{4})\x00")
# records that take space in .gpu we can't size up front
GEOMETRY = {b"rendergraph", b"lighting", b"visibility", b"pvisibility"}
_NAME_BEFORE = re.compile(rb"(aid_texture_[A-Za-z0-9_\-\.]{1,120})\x00+$")


def _p2(x):
    n = 1
    while n < x:
        n <<= 1
    return n


def _log2c(x):
    n = 0
    while (1 << n) < x:
        n += 1
    return n


def _stride(w, h, fmt):
    bw, bh, bpb, _ = FORMATS[fmt]
    xb = ((w + bw - 1) // bw + 31) & ~31
    yb = ((h + bh - 1) // bh + 31) & ~31
    return (xb * yb * bpb + 4095) & ~4095


def footprint(fmt, w, h, levels):
    """Bytes the texture takes in .gpu, mips included."""
    base = _stride((w + 31) & ~31, h, fmt)
    if levels <= 1:
        return base
    packed = max(0, _log2c(min(w, h)) - 4)
    if packed == 0:  # whole chain fits in the base level's tile
        return base
    mips = 0
    for lv in range(1, min(levels - 1, packed) + 1):
        mips += _stride(max(1, _p2(w) >> lv), max(1, _p2(h) >> lv), fmt)
    return base + mips


def _record_name(data, r):
    m = _NAME_BEFORE.search(data[max(0, r - 200):r])
    return m.group(1).decode("ascii") if m else None


def read(pkg, place_textures=True):
    """List of texture dicts in .gpu order with offsets filled in."""
    data = pkg.data
    recs = [m.start() for m in TEX_RE.finditer(data)]
    # Only textures defined in this package have their name right before the
    # record. The entry table also lists ones borrowed from other packages,
    # so it can't be used to name records in order.
    names = [_record_name(data, r) for r in recs]
    kinds = [(m.start(), m.group(1)) for m in REC_RE.finditer(data)]
    geo_before, pending = {}, 0
    for pos, kind in kinds:
        if kind == b"texture":
            geo_before[pos] = pending
            pending = 0
        elif kind in GEOMETRY:
            pending += 1

    out, off = [], 0
    for i, r in enumerate(recs):
        dw1 = struct.unpack_from(">I", data, r + 0x18)[0]
        fmt = dw1 & 0x3F
        w, h = struct.unpack_from(">HH", data, r + 0x24)
        t = dict(index=i, record=r, name=names[i], fmt=fmt, width=w, height=h, levels=data[r + 0x2C],
                 endian=(dw1 >> 6) & 3, tiled=bool((dw1 >> 8) & 1), offset=off, size=None,
                 geometry_before=geo_before.get(r, 0), placement="exact")
        if fmt not in FORMATS:
            t["error"] = f"unknown format {fmt:#x}"
            out.append(t)
            break  # can't size it, so nothing after it can be placed
        t["size"] = footprint(fmt, w, h, t["levels"])
        off += t["size"]
        out.append(t)

    if _place_from_symbols(out, pkg) or not place_textures:
        return out
    if place_textures:
        if any(kind == b"rendergraph" for _, kind in kinds):
            from . import models
            offs = models.texture_offsets(pkg)
            for t in out:
                if t["index"] in offs:
                    t["offset"], t["placement"] = offs[t["index"]], "model"
                else:
                    t["placement"] = "guessed"
        else:
            place(out, pkg)
    return out


def _place_from_symbols(texs, pkg):
    """Exact offsets from the package's symbol table. True if every texture
    got one."""
    from .package import gpu_partner
    if not pkg.symbols:
        return False
    cursor = {}
    all_found = True
    for t in texs:
        if t.get("error"):
            continue
        g = gpu_partner(pkg, t["record"])
        if g is None:
            all_found = False
            continue
        # several records can share one .gpu block; they're stored in order
        off = cursor.get(g.index, g.offset)
        t["offset"], t["placement"] = off, "exact"
        cursor[g.index] = off + t["size"]
    return all_found


def smoothness(img):
    """Higher for image-like data. A texture read from the wrong offset decodes
    as noise, which scores low."""
    a = img[..., :3].astype(np.float32)
    if a.shape[0] < 2 or a.shape[1] < 2:
        return 0.0
    dx = np.abs(np.diff(a, axis=1)).mean()
    dy = np.abs(np.diff(a, axis=0)).mean()
    flat_black = a.max() < 4
    return -((dx + dy) / (a.std() + 1.0)) - (5.0 if flat_black else 0.0)


def place(texs, pkg):
    """Spread the leftover .gpu space (geometry) over the gaps marked by
    geometry records, picking for each gap the page count that makes the next
    texture look most like an image."""
    if not texs or any(t.get("error") for t in texs):
        return
    budget = pkg.gpu_size - sum(t["size"] for t in texs)
    if budget < 0:
        for t in texs:
            t["placement"] = "guessed"
        return
    pages_left = budget // 4096
    gaps = [i for i, t in enumerate(texs) if t["geometry_before"]]
    cursor = 0
    for i, t in enumerate(texs):
        if i in gaps and pages_left:
            cands = [pages_left] if i == gaps[-1] else range(pages_left + 1)
            best, best_k = None, 0
            for k in cands:
                try:
                    sc = smoothness(decode(dict(t, offset=cursor + k * 4096), pkg, crop=SEARCH_CROP))
                except Exception:
                    continue
                if best is None or sc > best:
                    best, best_k = sc, k
            cursor += best_k * 4096
            pages_left -= best_k
            t["placement"] = "searched" if len(cands) > 1 else "exact"
        t["offset"] = cursor
        cursor += t["size"]


# --- decoding --------------------------------------------------------------

# formats Pillow's "bcn" decoder handles: DXT1, DXT3, DXT5, DXN (BC5)
_PIL_BCN = {0x12: 1, 0x13: 2, 0x14: 3, 0x31: 5}
_OFFS_CACHE = {}
SEARCH_CROP = 64


def _tiled_offsets(bw, bh, log2_bpp, pitch_w=None):
    """Byte offset of each element of a (bh, bw) grid in Xenos 2D tiled
    memory. Same maths as Xenia's TiledOffset2D. pitch_w is the full width
    when only the top-left part of a texture is wanted."""
    key = (bw, bh, log2_bpp, pitch_w)
    if key in _OFFS_CACHE:
        return _OFFS_CACHE[key]
    pitch = ((pitch_w or bw) + 31) & ~31
    y, x = np.mgrid[0:bh, 0:bw].astype(np.int64)
    macro = ((x >> 5) + (y >> 5) * (pitch >> 5)) << (log2_bpp + 7)
    micro = ((x & 7) + ((y & 0xE) << 2)) << log2_bpp
    offset = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + ((y & 1) << 4)
    offs = (((offset & ~0x1FF) << 3) + ((y & 16) << 7) + ((offset & 0x1C0) << 2)
            + ((((y & 8) >> 2) + (x >> 3)) & 3) * 0x40 + (offset & 0x3F))
    if len(_OFFS_CACHE) < 64:
        _OFFS_CACHE[key] = offs
    return offs


def _untile(raw, bw, bh, bpb, pitch_w=None):
    log2 = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}[bpb]
    offs = _tiled_offsets(bw, bh, log2, pitch_w)
    buf = np.frombuffer(raw, dtype=np.uint8)
    if not len(buf):
        return np.zeros(offs.shape + (bpb,), np.uint8)
    idx = np.clip(offs[..., None] + np.arange(bpb), 0, len(buf) - 1)
    return buf[idx]


def _swap(arr, endian):
    """Undo the GPU endian swap (1 = 8in16, 2 = 8in32, 3 = 16in32)."""
    a = arr.reshape(*arr.shape[:-1], -1, 2 if endian == 1 else 4)
    if endian in (1, 2):
        a = a[..., ::-1]
    elif endian == 3:
        a = a[..., [2, 3, 0, 1]]
    return a.reshape(arr.shape)


def _565(c):
    r = ((c >> 11) & 31) * 255 // 31
    g = ((c >> 5) & 63) * 255 // 63
    b = (c & 31) * 255 // 31
    return np.stack([r, g, b], -1)


def _bc1(blk, force4=False):
    c0 = blk[..., 0].astype(np.int32) | (blk[..., 1].astype(np.int32) << 8)
    c1 = blk[..., 2].astype(np.int32) | (blk[..., 3].astype(np.int32) << 8)
    p0, p1 = _565(c0), _565(c1)
    four = (c0 > c1)[..., None] | force4
    p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(four, (p0 + 2 * p1) // 3, 0)
    pal = np.stack([p0, p1, p2, p3], -2)
    alpha3 = np.where(four[..., 0], 255, 0)
    idx = (blk[..., 4].astype(np.int64) | (blk[..., 5].astype(np.int64) << 8)
           | (blk[..., 6].astype(np.int64) << 16) | (blk[..., 7].astype(np.int64) << 24))
    sel = np.stack([(idx >> (2 * i)) & 3 for i in range(16)], -1)
    rgb = np.take_along_axis(pal, sel[..., None], -2)
    a = np.where(sel == 3, alpha3[..., None], 255)
    return rgb, a


def _bc_alpha(blk):
    a0, a1 = blk[..., 0].astype(np.int32), blk[..., 1].astype(np.int32)
    bits = np.zeros(blk.shape[:-1], dtype=np.int64)
    for i in range(6):
        bits |= blk[..., 2 + i].astype(np.int64) << (8 * i)
    sel = np.stack([(bits >> (3 * i)) & 7 for i in range(16)], -1)
    big = a0 > a1
    pal = [a0, a1]
    for i in range(1, 7):
        pal.append(np.where(big, ((7 - i) * a0 + i * a1) // 7, 0))
    for i in range(1, 5):
        pal[1 + i] = np.where(big, pal[1 + i], ((5 - i) * a0 + i * a1) // 5)
    pal[6] = np.where(big, pal[6], 0)
    pal[7] = np.where(big, pal[7], 255)
    return np.take_along_axis(np.stack(pal, -1), sel, -1)


def _alpha4(blk):
    bits = np.zeros(blk.shape[:-1], dtype=np.int64)
    for i in range(8):
        bits |= blk[..., i].astype(np.int64) << (8 * i)
    return np.stack([((bits >> (4 * i)) & 15) * 17 for i in range(16)], -1)


def _blocks_to_image(px, bw, bh, w, h):
    c = px.shape[-1]
    img = px.reshape(bh, bw, 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, c)
    return img[:h, :w]


def _u16(el, t):
    if t["endian"] == 1:  # already swapped into little-endian order
        return (el[..., 1].astype(np.int32) << 8) | el[..., 0]
    return (el[..., 0].astype(np.int32) << 8) | el[..., 1]


def _packed_base(t):
    """Where the base level sits inside its tile when the whole mip chain is
    packed together (mipped textures 16 texels or smaller on one side)."""
    w, h = t["width"], t["height"]
    if t["levels"] <= 1 or _log2c(min(w, h)) > 4:
        return 0, 0
    bw, bh = FORMATS[t["fmt"]][:2]
    if _log2c(w) > _log2c(h):
        return 0, 16 // bh
    return 16 // bw, 0


def decode(t, pkg, crop=None):
    """Base level as an RGBA uint8 array. With crop, only the top-left
    crop x crop texels (much faster, used when searching for offsets)."""
    bw_, bh_, bpb, _ = FORMATS[t["fmt"]]
    w, h = t["width"], t["height"]
    bw, bh = (w + bw_ - 1) // bw_, (h + bh_ - 1) // bh_
    full_bw = bw
    if crop:
        w, h = min(w, crop), min(h, crop)
        bw, bh = (w + bw_ - 1) // bw_, (h + bh_ - 1) // bh_
    start = pkg.gpu_offset + t["offset"]
    raw = pkg.d[start:start + t["size"]]
    ox, oy = _packed_base(t)
    if t["tiled"]:
        el = _untile(raw, ox + bw, oy + bh, bpb, ox + full_bw)[oy:, ox:]
    else:
        pitch = (full_bw + 31) & ~31
        raw = raw[:pitch * bh * bpb].ljust(pitch * bh * bpb, b"\0")
        el = np.frombuffer(raw, np.uint8).reshape(bh, pitch, bpb)[:, :bw]
    if t["endian"]:
        el = _swap(el, t["endian"])
    fmt = t["fmt"]
    if fmt in _PIL_BCN:
        # once untiled and swapped it's plain DXT data; Pillow decodes that in C
        from PIL import Image
        n = _PIL_BCN[fmt]
        im = Image.frombytes("RGB" if n == 5 else "RGBA", (bw * 4, bh * 4),
                             np.ascontiguousarray(el).tobytes(), "bcn", n)
        px = np.asarray(im)[:h, :w]
        if n != 5:
            return px
        x, y = px[..., 0].astype(np.float32), px[..., 1].astype(np.float32)
        nx, ny = x / 127.5 - 1, y / 127.5 - 1
        z = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)) * 127.5 + 127.5
        return np.stack([x, y, z, np.full_like(x, 255)], -1).astype(np.uint8)
    if fmt == 0x12:
        rgb, a = _bc1(el)
        px = np.concatenate([rgb, a[..., None]], -1)
    elif fmt == 0x13:
        rgb, _ = _bc1(el[..., 8:], force4=True)
        px = np.concatenate([rgb, _alpha4(el[..., :8])[..., None]], -1)
    elif fmt == 0x14:
        rgb, _ = _bc1(el[..., 8:], force4=True)
        px = np.concatenate([rgb, _bc_alpha(el[..., :8])[..., None]], -1)
    elif fmt == 0x31:  # two-channel normal map, rebuild Z
        x = _bc_alpha(el[..., :8]).astype(np.float32)
        y = _bc_alpha(el[..., 8:]).astype(np.float32)
        nx, ny = x / 127.5 - 1, y / 127.5 - 1
        z = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)) * 127.5 + 127.5
        px = np.stack([x, y, z, np.full_like(x, 255)], -1)
    elif fmt in (0x3A, 0x3B):
        a = _bc_alpha(el) if fmt == 0x3B else _alpha4(el)
        px = np.stack([a, a, a, np.full_like(a, 255)], -1)
    elif fmt == 0x06:
        if t["endian"] == 2:
            b, g, r, a = el[..., 0], el[..., 1], el[..., 2], el[..., 3]
        else:
            a, r, g, b = el[..., 0], el[..., 1], el[..., 2], el[..., 3]
        return np.stack([r, g, b, a], -1).astype(np.uint8)
    elif fmt == 0x02:
        v = el[..., 0]
        return np.stack([v, v, v, np.full_like(v, 255)], -1).astype(np.uint8)
    elif fmt == 0x0A:
        v0, v1 = el[..., 0], el[..., 1]
        return np.stack([v1, v0, np.zeros_like(v0), np.full_like(v0, 255)], -1).astype(np.uint8)
    elif fmt == 0x04:
        rgb = _565(_u16(el, t))
        return np.concatenate([rgb, np.full(rgb.shape[:-1] + (1,), 255)], -1).astype(np.uint8)
    elif fmt == 0x0F:
        c = _u16(el, t)
        a, r, g, b = (c >> 12) & 15, (c >> 8) & 15, (c >> 4) & 15, c & 15
        return (np.stack([r, g, b, a], -1) * 17).astype(np.uint8)
    elif fmt == 0x05:
        c = _u16(el, t)
        r, g, b = ((c >> 10) & 63) * 255 // 63, ((c >> 5) & 31) * 255 // 31, (c & 31) * 255 // 31
        return np.stack([r, g, b, np.full_like(r, 255)], -1).astype(np.uint8)
    elif fmt == 0x03:
        c = _u16(el, t)
        a = ((c >> 15) & 1) * 255
        r, g, b = ((c >> 10) & 31) * 255 // 31, ((c >> 5) & 31) * 255 // 31, (c & 31) * 255 // 31
        return np.stack([r, g, b, a], -1).astype(np.uint8)
    else:
        raise ValueError(f"no decoder for format {FORMATS[fmt][3]}")
    return _blocks_to_image(px.astype(np.uint8), bw, bh, w, h)


def format_name(fmt):
    return FORMATS[fmt][3] if fmt in FORMATS else f"{fmt:#x}"
