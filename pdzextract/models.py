"""Models (characters, weapons, props and level scenery) inside packages.

In .data each model has a "darkcharacter" record naming it, then its
"rendergraph" record: a saved memory image with the skeleton, buffer
descriptions and mesh pieces. Its texture records follow.

  vertex buffer:  "<stride> <ptr> <ptr> <gpu offset> <size>" then a tag string
                  ("v:position", "v:tex0", ...)
  mesh piece:     "<primitive count> <index buffer offset> <type> <vertex count>"
                  type 4 = triangle list, 5 = fan, 6 = strip, 13 = quad list
                  (the July prototype keeps the same fields as five parallel
                  arrays instead, see _array_pieces)

Offsets are relative to the model's block in .gpu, which the package's
symbol table gives (the .gpu symbol named like the rendergraph's .data
symbol). Without one, the block is searched for page by page.

Positions are SHORT4 with w = 1 for characters and props, FLOAT3 for level
scenery. Packed positions and uvs are multiplied by the shader constants
c:posscale and c:uvscale, whose values sit in the draw records (see
_draw_scales); with them models come out in centimetres.
"""
import re
import struct

import numpy as np

from . import textures as tex

VB_TAG_RE = re.compile(rb"v:(?:tex\d|position)\x00")
NAME_RE = re.compile(rb"aid_scenegraph_[A-Za-z0-9_.\-]+")
# float vertex layouts seen in scenery: (position offset, uv offset)
FLOAT_LAYOUTS = ((8, 0), (0, 12))


def _find_models(data):
    recs = [(m.start(), m.group(1)) for m in tex.REC_RE.finditer(data)]
    dcs = [m.start() for m in re.finditer(rb"darkcharacter\x00", data)]
    rgs = [p for p, k in recs if k == b"rendergraph"]
    out = []
    for i, p in enumerate(rgs):
        prev_dc = max([q for q in dcs if q < p], default=None)
        name = None
        if prev_dc is not None:
            m = NAME_RE.search(data, prev_dc, p)
            name = m.group(0).decode() if m else None
        end = min([q for q in dcs if q > p] + [rgs[i + 1] if i + 1 < len(rgs) else len(data)])
        vbs, pieces = [], []
        for m in VB_TAG_RE.finditer(data, p, end):
            k = m.start()
            stride, _, _, off, size = struct.unpack_from(">IIIII", data, k - 0x14)
            if stride in (24, 28, 32, 36, 40, 44, 48, 52, 56) and size and size % stride == 0:
                vbs.append(dict(off=off, size=size, stride=stride, count=size // stride))
        for k in range(p + 4, end - 20, 4):
            before, pc, ib, pt, nv, after = struct.unpack_from(">IIIIII", data, k - 4)
            if (pt in (4, 6) and before & 0x00FFFFFF == 0 and 0 < pc < 400000 and ib % 16 == 0
                    and 0 < nv < 70000 and 0 < after < end - p and after % 4 == 0):
                pieces.append(dict(prims=pc, ib=ib, ptype=pt, nverts=nv, at=k - p))
        if not pieces:
            pieces = _array_pieces(data, p, end)
        name = (name or f"model_{i:02d}").replace("aid_scenegraph_", "")
        mats = _materials(data, p, pieces)
        pos_scale, uv_scale = _draw_scales(data, p)
        skel, matrices = _skeleton(data, p)
        if skel:
            _palettes(data, p, pieces)
        out.append(dict(name=name, rendergraph=p, vbs=vbs, pieces=pieces, materials=mats,
                        pos_scale=pos_scale, uv_scale=uv_scale, skeleton=skel, matrices=matrices))
    return out


PRIM_TYPES = (4, 5, 6, 13)


def _array_pieces(data, start, end):
    """Older layout: u32 piece count, then pointers (relative to the record)
    to arrays of: something per piece, vertex counts, index buffer offsets,
    primitive types, primitive counts."""
    def arr(ptr, n):
        a = start + ptr
        if ptr % 4 or a < start or a + 4 * n > end:
            return None
        return struct.unpack_from(f">{n}I", data, a)

    for k in range(start, end - 24, 4):
        n = struct.unpack_from(">I", data, k)[0]
        if not 0 < n <= 512:
            continue
        ptrs = struct.unpack_from(">5I", data, k + 4)
        if any(not 0 < q < end - start for q in ptrs):
            continue
        vcounts, ibs, types, prims = (arr(q, n) for q in ptrs[1:])
        if None in (vcounts, ibs, types, prims):
            continue
        if (all(t in PRIM_TYPES for t in types) and all(b % 16 == 0 for b in ibs)
                and all(0 < v < 70000 for v in vcounts) and all(0 < c < 400000 for c in prims)):
            return [dict(prims=c, ib=b, ptype=t, nverts=v, at=ptrs[4] + 4 * j)
                    for j, (c, b, t, v) in enumerate(zip(prims, ibs, types, vcounts))]
    return []


def _draw_scales(data, p):
    """(position scale, uv scale) from the draw records, or None for either.

    A draw record starts "ffff0000 01000000 0000ffff", then the shader
    registers it sets, "a0000000 00000000" at +0x28 and, at +0x30 and +0x34,
    the register values:
    c:posscale (1/128 for characters, 1/1024 for guns) and, when the pass
    samples a texture, c:uvscale (1/4096, 1/8192, ...). Most common wins."""
    end = _rendergraph_end(data, p)
    pos, uv = {}, {}
    tag = b"\xff\xff\x00\x00\x01\x00\x00\x00\x00\x00\xff\xff"
    k = data.find(tag, p, end)
    while k != -1 and k + 0x38 <= end:
        if data[k + 0x28:k + 0x30] == b"\xa0" + b"\x00" * 7:
            a, b = struct.unpack_from(">ff", data, k + 0x30)
            for val, d in ((a, pos), (b, uv)):
                if 0 < val < 1 and np.log2(val) == int(np.log2(val)):
                    d[val] = d.get(val, 0) + 1
        k = data.find(tag, k + 4, end)
    pick = lambda d: max(d, key=d.get) if d else None
    return pick(pos), pick(uv)


def _skeleton(data, p):
    """(joints, matrices). Joints as [dict(name, parent, local, world)], or
    [] if there are none; matrices is the joint behind each skinning matrix.

    Near the start of the record: "00000024 <?> <count> <pointer>" with the
    pointer right after it. Each 0x24-byte joint is two vec3s, its offset
    from the parent and its model-space position (joints only translate in
    the bind pose), then s16 parent, first child, next sibling, own number."""
    end = _rendergraph_end(data, p)
    for k in range(p + 0x20, min(p + 0x400, end - 16), 4):
        stride, _, n, ptr = struct.unpack_from(">4I", data, k)
        if stride != 0x24 or not 0 < n < 1024 or ptr != k - p + 0x10 or p + ptr + 0x24 * n > end:
            continue
        joints = []
        for i in range(n):
            q = p + ptr + 0x24 * i
            local = struct.unpack_from(">3f", data, q)
            world = struct.unpack_from(">3f", data, q + 12)
            parent, _, _, own = struct.unpack_from(">4h", data, q + 24)
            joints.append(dict(name=f"joint{i}", parent=parent, local=local, world=world))
            if own != i or not -1 <= parent < i:
                return [], []
        for i, name in _joint_names(data, p, end, n).items():
            joints[i]["name"] = name
        return joints, _matrices(data, p, ptr + 0x24 * n, n, end)
    return [], []


def _matrices(data, p, node, n, end):
    """The node after the joints lists, per skinning matrix, the joint it
    comes from: 8-byte entries "u16 joint, ffff, 7f000000"."""
    if p + node + 0x38 > end:
        return []
    ptr, cnt = struct.unpack_from(">II", data, p + node + 0x30)
    if not 0 < cnt <= 1024 or p + ptr + 8 * cnt > end:
        return []
    out = []
    for i in range(cnt):
        j, tail = struct.unpack_from(">H6s", data, p + ptr + 8 * i)
        if tail != b"\xff\xff\x7f\x00\x00\x00" or j >= n:
            return []
        out.append(j)
    return out


def _name_table(data, p, end):
    """The record's name table: a run of 12-byte entries (name, name, value)
    with both name fields pointing at the same string. Found from an entry
    every record has ("numTextures" or a material) and followed both ways."""
    size = end - p

    def entry(k):
        if k < p or k + 12 > end:
            return None
        a, b, v = struct.unpack_from(">3I", data, k)
        if a != b or not 0 < a < size:
            return None
        stop = data.find(b"\0", p + a, min(p + a + 128, end))
        name = data[p + a:stop].decode("latin-1") if stop > 0 else ""
        return (name, v) if name.isprintable() and name else None

    anchor = None
    for key in (b"numTextures\0", b"shader_"):
        at = data.find(key, p, end)
        while at != -1 and anchor is None:
            want = struct.pack(">II", at - p, at - p)
            hit = data.find(want, p, end)
            if hit != -1 and hit % 4 == p % 4:
                anchor = hit
            at = data.find(key, at + 1, end)
        if anchor is not None:
            break
    if anchor is None:
        return []
    start = anchor
    while entry(start - 12):
        start -= 12
    out, k = [], start
    while entry(k):
        out.append(entry(k))
        k += 12
    return out


def _joint_names(data, p, end, n):
    """Joint numbers share the name table with the materials and shader
    constants; take the first plain name for each number."""
    names = {}
    for name, v in _name_table(data, p, end):
        if v < n and v not in names and not name.startswith(("c:", "v:", "shader_", "texturefile", "numTextures")) \
                and "Shape" not in name:
            names[v] = name
    return names


def _palettes(data, p, pieces):
    """Skinned vertices index a per-piece list of joints (one byte each). The
    list hangs off a node above the piece: u32 pointer at +0x30, count +0x34."""
    size = _rendergraph_end(data, p) - p
    for pc in pieces:
        pc["palette"] = None
        at = pc.get("at")
        if at is None:
            continue
        for c in range(at - 0x18, max(at - 0x400, 0), -4):
            n = struct.unpack_from(">I", data, p + c)[0]
            if not 0 < n <= 512:
                continue
            ptrs = struct.unpack_from(">5I", data, p + c + 4)
            if not (ptrs[4] <= at < ptrs[4] + 4 * n and all(0 < x < size for x in ptrs)):
                continue
            node = c - 0x30
            for _ in range(32):
                parent = struct.unpack_from(">I", data, p + node + 0x1C)[0]
                if not 0 < parent < size - 0x38:
                    break
                ptr, cnt = struct.unpack_from(">II", data, p + parent + 0x30)
                if 0 < cnt <= 256 and 0 < ptr and ptr + cnt <= size:
                    pc["palette"] = list(data[p + ptr:p + ptr + cnt])
                    break
                node = parent
            break


def _rendergraph_end(data, p):
    m = tex.REC_RE.search(data, p + 0x20)
    return m.start() if m else len(data)


def _materials(data, p, pieces):
    """Materials of a rendergraph and which one each piece uses.

    The record keeps a name table of (name, name, value) entries; the
    "shader_<material>" ones point at each material's block. A material's
    passes hold 0x24-byte sampler records: texture number first, then lod
    bias, address modes ("0000ffff ffffxxxx") and filters. Numbers from
    0x10000 up are engine textures (shadow map etc.), the rest index the
    model's own texture records.

    Mesh nodes hold a piece count and five array pointers (the last one is the
    primitive counts); the node starts 0x30 before the count and its parent
    pointer at +0x1c leads up to the material block.
    Sets piece["material"] and returns [dict(name, textures)]."""
    end = _rendergraph_end(data, p)
    size = end - p
    blocks = {}
    for k in range(p, end - 12, 4):
        a, b, v = struct.unpack_from(">3I", data, k)
        if a == b and v and 0 < a < size and data[p + a - 1] == 0 and data.startswith(b"shader_", p + a):
            name = data[p + a + 7:data.index(b"\0", p + a)].decode("latin-1")
            blocks.setdefault(v, name)
    if not blocks:
        return []
    starts = sorted(blocks)
    index, mats = {}, []
    for n, v in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else size
        refs = []
        for k in range(p + v + 0x14, p + stop - 0x10, 4):
            w1, w2, w3, w4 = struct.unpack_from(">4I", data, k)
            if w1 == 0xFFFF and w2 >> 16 == 0xFFFF and w3 >> 24 == 0 and w4 & 0xFFFFFF == 0:
                ref = struct.unpack_from(">I", data, k - 0x14)[0]
                if ref < 0x10000 and ref not in refs:
                    refs.append(ref)
        index[v] = len(mats)
        mats.append(dict(name=blocks[v], textures=refs))

    def owner(at):
        for c in range(at - 0x18, max(at - 0x400, 0), -4):
            n = struct.unpack_from(">I", data, p + c)[0]
            if not 0 < n <= 512:
                continue
            ptrs = struct.unpack_from(">5I", data, p + c + 4)
            if not (ptrs[4] <= at < ptrs[4] + 4 * n and all(0 < x < size for x in ptrs)):
                continue
            node = c - 0x30
            for _ in range(32):
                if node < 0 or node + 0x20 > size:
                    return None
                parent = struct.unpack_from(">I", data, p + node + 0x1C)[0]
                if parent in index:
                    return index[parent]
                if not 0 < parent < size:
                    return None
                node = parent
            return None
        return None

    for pc in pieces:
        pc["material"] = owner(pc["at"]) if "at" in pc else None
    return mats


def _index_count(pc):
    t = pc["ptype"]
    if t == 4:
        return pc["prims"] * 3
    if t == 13:
        return pc["prims"] * 4
    return pc["prims"] + 2  # strip or fan


def _short_pos_offset(g, base, vb):
    """SHORT4 position (w = 1) at +0/4/8/12, or None."""
    for po in (0, 4, 8, 12):
        ok = True
        for i in np.linspace(0, vb["count"] - 1, min(vb["count"], 24)).astype(int):
            a = base + vb["off"] + i * vb["stride"] + po + 6
            if a + 2 > len(g) or struct.unpack_from(">h", g, a)[0] != 1:
                ok = False
                break
        if ok:
            return po
    return None


def _vertex_format(g, base, vb):
    """("short", pos) or ("float", pos, uv) or None."""
    po = _short_pos_offset(g, base, vb)
    if po is not None:
        return ("short", po)
    st = vb["stride"]
    a = base + vb["off"]
    if st < 20 or a < 0 or a + vb["size"] > len(g):
        return None
    idx = np.linspace(0, vb["count"] - 1, min(vb["count"], 64)).astype(int)
    raw = np.frombuffer(g, np.uint8, vb["size"], a).reshape(vb["count"], st)[idx]
    best = None
    with np.errstate(invalid="ignore", over="ignore"):
        for pos_o, uv_o in FLOAT_LAYOUTS:
            if max(pos_o + 12, uv_o + 8) > st:
                continue
            pos = raw[:, pos_o:pos_o + 12].copy().view(">f4").astype(np.float64)
            uv = raw[:, uv_o:uv_o + 8].copy().view(">f4").astype(np.float64)
            if not (np.isfinite(pos).all() and np.isfinite(uv).all()):
                continue
            if np.abs(pos).max() > 1e6 or np.abs(uv).max() > 256 or pos.std(0).max() < 1e-3:
                continue
            # positions spread out over the level, uvs stay small
            sc = np.log10(pos.std(0).max() + 1e-9) - np.log10(np.abs(uv).max() + 1e-3)
            if best is None or sc > best[0]:
                best = (sc, pos_o, uv_o)
    if best:
        return ("float", best[1], best[2])
    # Layout not recognised: still take float positions if they look like
    # positions (finite, spread out), and export that buffer without uvs.
    with np.errstate(invalid="ignore", over="ignore"):
        for pos_o in (0, 4, 8, 12):
            if pos_o + 12 > st:
                continue
            pos = raw[:, pos_o:pos_o + 12].copy().view(">f4").astype(np.float64)
            if not np.isfinite(pos).all() or np.abs(pos).max() > 1e6:
                continue
            # integers read as floats come out as tiny values; real positions don't
            tiny = ((np.abs(pos) < 1e-6) & (pos != 0)).mean()
            # flat pieces (floors, decals) only vary along two axes
            if tiny < 0.01 and np.sort(pos.std(0))[1] > 1e-2 and np.abs(pos).max() > 1.0:
                return ("float", pos_o, None)
    return None


def _area(p, t):
    a, b = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    if p.shape[1] == 2:
        return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    return np.linalg.norm(np.cross(a, b), axis=1) / 2


def _find_uv(raw, pos, tris, po):
    """For float buffers whose layout we don't know: try every 4-byte slot
    as SHORT2, FLOAT16_2 or FLOAT2 and keep the one whose texture area per
    triangle stays in proportion to the triangle's real area. Returns
    (kind, values) with kind "short" or "float", or None if nothing fits well."""
    if len(tris) < 4:
        return None
    pa = _area(pos, tris)
    keep = pa > pa.max() * 1e-6
    if keep.sum() < 4:
        return None
    tris, pa = tris[keep], pa[keep]
    best = None
    st = raw.shape[1]
    with np.errstate(all="ignore"):
        for o in range(0, st - 3, 4):
            if po <= o < po + 12:
                continue
            b = raw[:, o:o + 4].copy()
            opts = [("short", b.view(">i2").astype(np.float64)), ("float", b.view(">f2").astype(np.float64))]
            if o + 8 <= st and not po < o + 8 <= po + 12:
                opts.append(("float", raw[:, o:o + 8].copy().view(">f4").astype(np.float64)))
            for kind, uv in opts:
                if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5 or uv.std(0).min() < 1e-6:
                    continue
                ua = _area(uv, tris)
                live = ua > ua.max() * 1e-9
                if live.sum() < 4:
                    continue
                r = np.log(ua[live]) - np.log(pa[live])
                sc = float(np.median(np.abs(r - np.median(r)))) + 3 * (1 - live.mean())
                if best is None or sc < best[0]:
                    best = (sc, kind, uv.astype(np.float32))
    if best is None or best[0] > 0.5:
        return None
    return best[1], best[2]


def _vb_tris(m, g, vb):
    out = []
    for pc in m["pieces"]:
        if _vb_for(m, pc) is not vb:
            continue
        n = _index_count(pc)
        a = m["base"] + pc["ib"]
        if a < 0 or a + n * 2 > len(g):
            continue
        t = np.array(_triangles(np.frombuffer(g, ">u2", n, a).astype(np.int64), pc["ptype"]), np.int64).reshape(-1, 3)
        out.append(t[(t < vb["count"]).all(1)])
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)


def _vb_for(m, pc):
    """A piece uses the last vertex buffer stored before its index buffer."""
    cands = [v for v in m["vbs"] if v["off"] + v["size"] <= pc["ib"]]
    return max(cands, key=lambda v: v["off"]) if cands else None


def _fits(g, base, m):
    if not m["vbs"]:
        return False
    for vb in m["vbs"]:
        if _vertex_format(g, base, vb) is None:
            return False
    for pc in m["pieces"]:
        vb = _vb_for(m, pc)
        n = _index_count(pc)
        a = base + pc["ib"]
        if vb is None or a + n * 2 > len(g):
            return False
        idx = np.frombuffer(g, ">u2", n, a)
        idx = idx[idx != 0xFFFF]
        if len(idx) == 0 or idx.max() >= vb["count"]:
            return False
    return True


def _block_end(m):
    ends = [v["off"] + v["size"] for v in m["vbs"]] + [p["ib"] + _index_count(p) * 2 for p in m["pieces"]]
    return max(ends, default=0)


def load(pkg):
    """Models of a package with their .gpu base and textures worked out."""
    cached = getattr(pkg, "_models", None)
    if cached is not None:
        return cached
    g = pkg.gpu
    models = _find_models(pkg.data)
    for m in models:
        m["pieces"] = [p for p in m["pieces"] if _vb_for(m, p) is not None]
    from .package import gpu_partner
    cursor = 0
    for m in models:
        m["base"] = None
        sym = gpu_partner(pkg, m["rendergraph"]) if pkg.symbols else None
        if sym is not None:
            m["base"] = sym.offset
            if pkg.damaged and not _fits(g, sym.offset, m):
                # a byte or two lost before this block: everything after is shifted
                for shift in (-1, 1, -2, 2, -3, 3):
                    if _fits(g, sym.offset + shift, m):
                        m["base"], m["shift"] = sym.offset + shift, shift
                        break
            continue
        for b in range(cursor, len(g), 4096):
            if _fits(g, b, m):
                m["base"] = b
                cursor = b + ((_block_end(m) + 4095) & ~4095)
                break
    _place_textures(models, pkg)
    pkg._models = models
    return models


def _place_textures(models, pkg):
    """Give each model its texture records (in material order, colour first)
    and their .gpu offsets. A model's textures come after its geometry and
    lighting data and end where the next model starts; when that doesn't
    decode well the start is searched for."""
    recs = [mt.start() for mt in tex.TEX_RE.finditer(pkg.data)]
    if not recs:
        for m in models:
            m["textures"] = []
        return
    texs = tex.read(pkg, place_textures=False)  # exact when the symbol table is there
    gs = pkg.gpu_size
    cursor = 0
    for i, m in enumerate(models):
        nxt = models[i + 1]["rendergraph"] if i + 1 < len(models) else len(pkg.data)
        m["textures"] = [dict(texs[k]) for k, r in enumerate(recs) if m["rendergraph"] < r < nxt and k < len(texs)]
        ts = m["textures"]
        if ts and all(t.get("placement") == "exact" for t in ts):
            for t in ts:
                t["offset"] += m.get("shift", 0)
            continue  # placed from the symbol table already
        if m["base"] is not None:
            cursor = max(cursor, m["base"] + ((_block_end(m) + 4095) & ~4095))
        if not ts or any(t.get("size") is None for t in ts):
            continue
        total = sum(t["size"] for t in ts)
        geo_end = cursor
        nb = next((x["base"] for x in models[i + 1:] if x["base"] is not None), gs)
        big = max(range(len(ts)), key=lambda k: ts[k]["width"] * ts[k]["height"])
        offs = [sum(t["size"] for t in ts[:k]) for k in range(len(ts))]
        dxn = [k for k, t in enumerate(ts) if t["fmt"] == 0x31][:3]

        def score(start):
            # largest texture should look like an image, and normal maps
            # should average out near flat (127, 127, high)
            try:
                sc = float(tex.smoothness(tex.decode(dict(ts[big], offset=start + offs[big]), pkg, crop=tex.SEARCH_CROP)))
                for k in dxn:
                    mean = tex.decode(dict(ts[k], offset=start + offs[k]), pkg, crop=tex.SEARCH_CROP)[..., :3].reshape(-1, 3).mean(0)
                    sc -= (abs(mean[0] - 127) + abs(mean[1] - 127) + max(0.0, 235 - mean[2])) / 40.0
                return sc
            except Exception:
                return -99.0

        cands = [c for c in {nb - total, geo_end} if geo_end <= c and c + total <= gs]
        best = max(cands, key=score) if cands else None
        if best is None or score(best) < -0.6:
            more = list(range(geo_end, min(nb, gs) - total + 1, 4096))[:512]
            if more:
                best = max(more + ([best] if best is not None else []), key=score)
        if best is None:
            continue
        off = best
        for t in ts:
            t["offset"] = off
            t["placement"] = "model"
            off += t["size"]
        cursor = off


def texture_offsets(pkg):
    """{texture index: .gpu offset} for textures that belong to a model."""
    return {t["index"]: t["offset"] for m in load(pkg) for t in m.get("textures", [])
            if t.get("placement") == "model"}


def _strip_tris(idx):
    tris, run = [], []
    for v in list(idx) + [0xFFFF]:
        if v == 0xFFFF:  # restart index
            for i in range(len(run) - 2):
                a, b, c = run[i], run[i + 1], run[i + 2]
                if a != b and b != c and a != c:
                    tris.append((a, b, c) if i % 2 == 0 else (b, a, c))
            run = []
        else:
            run.append(v)
    return tris


def _triangles(idx, ptype):
    if ptype == 4:
        return idx[:len(idx) - len(idx) % 3].reshape(-1, 3).tolist()
    if ptype == 13:  # quads
        q = idx[:len(idx) - len(idx) % 4].reshape(-1, 4)
        return [(a, b, c) for a, b, c, _ in q] + [(a, c, d) for a, _, c, d in q]
    if ptype == 5:  # fan
        return [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)
                if len({idx[0], idx[i], idx[i + 1]}) == 3]
    return _strip_tris(idx)


def _short_uv(raw, po):
    """TEXCOORD0 as SHORT2: at +0 when the position doesn't start the vertex,
    otherwise the first of +16/20/24 that looks like texture coordinates."""
    if po in (4, 8, 12):
        return raw[:, 0:4].copy().view(">i2").astype(np.float32)
    best, best_var = None, -1.0
    for o in (16, 20, 24):
        if o + 4 > raw.shape[1]:
            continue
        uv = raw[:, o:o + 4].copy().view(">i2").astype(np.float32)
        if uv.min() < -64:
            continue
        var = float(uv.std(0).min())
        if var > best_var:
            best, best_var = uv, var
    return best if best is not None else np.zeros((len(raw), 2), np.float32)


def mesh(m, pkg):
    """dict(v=N x 3, uv=N x 2 (V flipped for OBJ), t=M x 3, pieces=M,
    materials=M (OBJ material number from obj_materials, -1 if not set))."""
    g = pkg.gpu
    verts, uvs, tris, pids, mids, float_uv = [], [], [], [], [], []
    first = {}
    skin_raw = {}  # vb offset -> (slot indices N x 4, weights N x 4 or None)
    for vb in m["vbs"]:
        fmt = _vertex_format(g, m["base"], vb)
        raw = np.frombuffer(g, np.uint8, vb["size"], m["base"] + vb["off"]).reshape(vb["count"], vb["stride"])
        first[vb["off"]] = sum(len(v) for v in verts)
        if fmt is None:  # keep the count so indices still line up
            verts.append(np.zeros((vb["count"], 3), np.float32))
            uvs.append(np.zeros((vb["count"], 2), np.float32))
            float_uv.append(np.zeros(vb["count"], bool))
        elif fmt[0] == "short":
            po = fmt[1]
            verts.append(raw[:, po:po + 6].copy().view(">i2").astype(np.float32) * (m.get("pos_scale") or 1 / 256))
            if m.get("skeleton") and po + 20 <= vb["stride"]:
                # four u16 joint slots (times 3: matrix rows) after the position,
                # then four u8 weights in reverse order when the vertex has them
                slots = raw[:, po + 8:po + 16].copy().view(">u2").astype(np.int64) // 3
                w = raw[:, po + 16:po + 20].astype(np.float32)[:, ::-1]
                weighted = (w.sum(1) == 255).mean() > 0.99
                skin_raw[vb["off"]] = (slots, w / 255.0 if weighted else None)
            uv = _short_uv(raw, po)
            if m.get("uv_scale"):
                uv = uv * m["uv_scale"]
                float_uv.append(np.ones(vb["count"], bool))  # already scaled
            else:
                float_uv.append(np.zeros(vb["count"], bool))
            uvs.append(uv)
        else:
            _, po, uo = fmt
            pos = raw[:, po:po + 12].copy().view(">f4").astype(np.float32)
            verts.append(pos)
            if uo is not None:
                uvs.append(raw[:, uo:uo + 8].copy().view(">f4").astype(np.float32))
                float_uv.append(np.ones(vb["count"], bool))
                continue
            found = _find_uv(raw, pos.astype(np.float64), _vb_tris(m, g, vb), po)
            if found is None:
                uvs.append(np.zeros((vb["count"], 2), np.float32))
                float_uv.append(np.ones(vb["count"], bool))
            elif found[0] == "short" and m.get("uv_scale"):
                uvs.append(found[1] * m["uv_scale"])
                float_uv.append(np.ones(vb["count"], bool))
            else:
                uvs.append(found[1])
                float_uv.append(np.full(vb["count"], found[0] == "float"))
    skin_pieces = []
    for i, pc in enumerate(m["pieces"]):
        vb = _vb_for(m, pc)
        n = _index_count(pc)
        a = m["base"] + pc["ib"]
        if a < 0 or a + n * 2 > len(g):
            continue
        idx = np.frombuffer(g, ">u2", n, a).astype(np.int64)
        used = idx[idx != 0xFFFF]
        if not len(used) or used.max() >= vb["count"]:
            continue  # not a real piece (or one we can't read): skip it, keep the rest
        t = _triangles(idx, pc["ptype"])
        t = np.array(t, np.int64).reshape(-1, 3) + first[vb["off"]]
        tris.append(t)
        pids += [i] * len(t)
        if vb["off"] in skin_raw and pc.get("palette"):
            skin_pieces.append((first[vb["off"]], vb, used, pc["palette"]))
        mids += [pc.get("obj_material", -1)] * len(t)
    if not verts:
        return dict(v=np.zeros((0, 3)), uv=np.zeros((0, 2)), t=np.zeros((0, 3), int),
                    pieces=np.zeros(0, int), materials=np.zeros(0, int))
    uv = np.concatenate(uvs)
    fl = np.concatenate(float_uv)
    # No c:uvscale found: guess the power of two that covers the packed uvs.
    if (~fl).any():
        mx = float(np.abs(uv[~fl]).max())
        scale = 1 << max(0, int(np.ceil(np.log2(max(mx, 1.0)))))
        uv[~fl] = uv[~fl] / scale
    uv = np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)
    uv[:, 1] = 1.0 - uv[:, 1]
    out = {}
    if skin_pieces:
        total = sum(len(v) for v in verts)
        joints = np.zeros((total, 4), np.uint16)
        weights = np.zeros((total, 4), np.float32)
        nj = len(m["skeleton"])
        for start, vb, used, pal in skin_pieces:
            slots, w = skin_raw[vb["off"]]
            u = np.unique(used)
            s = np.clip(slots[u], 0, len(pal) - 1)
            j = np.array(pal, np.int64)[s]
            mats = m.get("matrices")
            if mats:
                j = np.array(mats + [0], np.int64)[np.minimum(j, len(mats))]
            j[j >= nj] = 0
            joints[start + u] = j
            if w is None:
                weights[start + u] = (1, 0, 0, 0)
            else:
                weights[start + u] = w[u]
        empty = weights.sum(1) == 0
        weights[empty] = (1, 0, 0, 0)
        out = dict(joints=joints, weights=weights / weights.sum(1, keepdims=True))
    return dict(out, v=np.concatenate(verts), uv=uv,
                t=np.concatenate(tris) if tris else np.zeros((0, 3), int), pieces=np.array(pids),
                materials=np.array(mids))


def colour_index(images, formats, order=None):
    """Which texture is the colour map. Materials usually list it first, but
    a material can also hold small detail maps and single-channel masks
    (pure red or green images that carry packed data), so: skip normal maps
    and blank images, prefer ones with real colour, and pass over a texture
    that is tiny next to the biggest candidate."""
    cands, colour = [], []
    for k in (range(len(images)) if order is None else order):
        im = images[k] if 0 <= k < len(images) else None
        if im is None or formats[k] == 0x31:
            continue
        rgb = im[..., :3].reshape(-1, 3).astype(np.float32)
        mean = rgb.mean(0)
        normal = mean[2] > 170 and abs(mean[0] - 128) < 45 and abs(mean[1] - 128) < 45
        if normal or rgb.max() < 8 or im[..., 3].max() < 8:
            continue
        cands.append(k)
        if (mean < 4).sum() < 2:  # not a one-channel mask
            colour.append(k)
    pool = colour or cands
    if not pool:
        return None
    area = lambda k: images[k].shape[0] * images[k].shape[1]
    big = max(area(k) for k in pool)
    return next(k for k in pool if area(k) * 16 > big)


def normal_index(images, formats, order=None):
    for k in (range(len(images)) if order is None else order):
        if 0 <= k < len(images) and images[k] is not None and formats[k] == 0x31:
            return k
    return None


def obj_materials(m, images, files, name):
    """OBJ materials for a model: one per game material (same name and
    textures merged), plus a last one built from all textures for pieces
    whose material isn't known. Rewrites piece material numbers to match."""
    fmts = [t["fmt"] for t in m["textures"]]

    def entry(mname, order=None):
        ci, ni = colour_index(images, fmts, order), normal_index(images, fmts, order)
        return dict(name=re.sub(r"[^A-Za-z0-9_.\-]+", "_", mname), diffuse=files[ci] if ci is not None else None,
                    normal=files[ni] if ni is not None else None)

    out, remap, seen = [], {}, {}
    for i, mt in enumerate(m.get("materials", [])):
        key = (mt["name"], tuple(mt["textures"]))
        if key not in seen:
            mname = mt["name"]
            if any(o["name"] == mname for o in out):
                mname = f"{mname}_{i}"
            seen[key] = len(out)
            out.append(entry(mname, mt["textures"]))
        remap[i] = seen[key]
    fallback = len(out)
    out.append(entry(name))
    for pc in m["pieces"]:
        pc["obj_material"] = remap.get(pc.get("material"), fallback)
    return out


def write_obj(path, name, r, materials):
    """materials: [dict(name, diffuse, normal)] indexed like r["materials"];
    triangles with -1 get the last entry."""
    with open(path, "w", newline="\n") as f:
        f.write(f"# {name}\n")
        if materials:
            f.write(f"mtllib {name}.mtl\n")
            used = set(int(x) for x in r["materials"])
            with open(path[:-4] + ".mtl", "w", newline="\n") as mf:
                for i, mt in enumerate(materials):
                    if i not in used and not (i == len(materials) - 1 and -1 in used):
                        continue
                    mf.write(f"newmtl {mt['name']}\nKd 1 1 1\n")
                    if mt.get("diffuse"):
                        mf.write(f"map_Kd {mt['diffuse']}\n")
                    if mt.get("normal"):
                        mf.write(f"norm {mt['normal']}\nmap_Bump {mt['normal']}\n")
                    mf.write("\n")
        lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in r["v"]]
        lines += [f"vt {a:.5f} {b:.5f}" for a, b in r["uv"]]
        last = None
        for (a, b, c), p, mi in zip(r["t"], r["pieces"], r["materials"]):
            if p != last:
                lines.append(f"g piece{p}")
                if materials:
                    lines.append(f"usemtl {materials[mi]['name']}")
                last = p
            lines.append(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}")
        f.write("\n".join(lines) + "\n")
