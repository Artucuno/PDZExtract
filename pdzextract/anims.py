"""Skeletal animations ("r1anim.anm" blocks after each .rba record).

Block layout (big-endian, offsets from the "animation" string):
  0x1C  float duration in seconds
  0x20  u16 joint count, u16 frame count
  0x34  u32 offset of the track table: u32 count, u32 offset of 12-byte
        entries (name offset in the package's "pool" symbol, 0, number).
        The first entries name the channel types, the last ones the joints.
  0x24  u32 offset of the codec block: its name (QUAT_BITSTREAM or
        QUAT_BITSTREAM32), and at +0x18 the offset of its settings:
        +4  offsets of: 9 scales, 9 defaults, channel mask, bases, widths
        +18 u16 base bytes, u16 width bytes, u16 frame bytes, u16 types
        +20 u8 1 when base values are 32-bit (the "32" codec), else 16-bit

Channel types are rotation x/y/z, translation x/y/z, scale x/y/z; the
rotation's w is rebuilt so the quaternion has unit length.

The mask has, per joint, a byte for rotation: bits 7-5 say x/y/z are
stored, bits 4-2 that they are constant. Its low two bits say whether a
translation byte (2), a scale byte (1) or both (3) follow, laid out the
same way. Each stored channel has a base value; animated ones also have a
width (stored minus one: bytes, or nibbles low-first in the 16-bit codec).

The frames are fixed-size and packed back to back into one bit string of
big-endian 32-bit words, read from each word's lowest bit up.
value = (base + bits) * scale. Translations are offsets from the bind
pose; rotations replace it (bind poses have no rotation).
"""
import struct

import numpy as np


def find(pkg):
    """[(clip name, block offset)] for the animations in a package."""
    d = pkg.data
    out, name = [], None
    for s in pkg.symbols:
        n = s.name.replace("\\", "/")
        if n.lower().endswith(".rba"):
            low = n.lower()
            i = low.find("/anim/")
            name = n[i + 6:] if i >= 0 else n
            name = name.rsplit("/", 2)[0] if name.lower().endswith("/default.rba") else name
            continue
        if s.name.startswith("r1anim.anm") and d[s.offset:s.offset + 10] == b"animation\0":
            out.append((name or s.name, s.offset))
            name = None
    return out


def _pool(pkg):
    for s in pkg.symbols:
        if s.name == "pool":
            return s.offset
    return None


def read(pkg, a):
    """dict(joints=[names], fps, rot=F x J x 4 (x, y, z, w), trans=F x J x 3,
    scale=F x J x 3, has_rot/has_trans/has_scale = J bools)."""
    d = pkg.data
    duration = struct.unpack_from(">f", d, a + 0x1C)[0]
    nj, nf = struct.unpack_from(">HH", d, a + 0x20)
    c = a + struct.unpack_from(">I", d, a + 0x24)[0]
    codec = d[c:d.index(b"\0", c)]
    if codec not in (b"QUAT_BITSTREAM", b"QUAT_BITSTREAM32"):
        raise ValueError(f"unknown codec {codec[:20]!r}")
    h = a + struct.unpack_from(">I", d, c + 0x18)[0]
    o_scale, o_def, o_mask, o_base, o_width = [a + x for x in struct.unpack_from(">5I", d, h + 4)]
    _, width_bytes, frame_size, _ = struct.unpack_from(">HHHH", d, h + 0x18)
    wide = d[h + 0x20] == 1
    scale = struct.unpack_from(">9f", d, o_scale)
    default = struct.unpack_from(">9f", d, o_def)

    chans, m = [], o_mask  # (joint, type, constant)
    for j in range(nj):
        b0 = d[m]
        m += 1
        groups = [(0, b0)]
        if b0 & 3 in (2, 3):
            groups.append((3, d[m]))
            m += 1
        if b0 & 3 in (1, 3):
            groups.append((6, d[m]))
            m += 1
        for t0, b in groups:
            for k in range(3):
                if b & (0x80 >> k):
                    chans.append((j, t0 + k, bool(b & (0x10 >> k))))
    bases = struct.unpack_from(f">{len(chans)}{'i' if wide else 'h'}", d, o_base)
    nanim = sum(1 for c in chans if not c[2])
    if wide:
        widths = [w + 1 for w in d[o_width:o_width + nanim]]
    else:
        widths = [((d[o_width + i // 2] >> (4 if i % 2 else 0)) & 15) + 1 for i in range(nanim)]
    if sum(widths) > frame_size * 8:
        raise ValueError("channel widths don't fit the frame size")

    # the frames are one bit string: big-endian 32-bit words, each read
    # from its lowest bit up, with frames packed back to back
    start = o_width + width_bytes
    size = frame_size * nf
    blob = bytes(d[start:start + size]) + b"\0" * (-size % 4 + 4)
    words = np.frombuffer(blob, ">u4").astype("<u4")
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    raw = np.zeros((nf, nanim), np.int64)
    rows = np.arange(nf, dtype=np.int64)[:, None] * (frame_size * 8)
    pos = 0
    for c, w in enumerate(widths):
        idx = rows + pos + np.arange(w)
        raw[:, c] = (bits[idx].astype(np.int64) << np.arange(w)).sum(1)
        pos += w

    v = np.tile(np.array(default, np.float64), (nf, nj, 1))
    stored = np.zeros((nj, 9), bool)
    k = 0
    for i, (j, t, const) in enumerate(chans):
        stored[j, t] = True
        if const:
            v[:, j, t] = bases[i] * scale[t]
        else:
            v[:, j, t] = (bases[i] + raw[:, k]) * scale[t]
            k += 1
    xyz = v[:, :, :3]
    w = np.sqrt(np.clip(1.0 - (xyz ** 2).sum(2), 0.0, 1.0))[..., None]
    names = _joint_names(pkg, a, nj)
    return dict(joints=names, fps=(nf - 1) / duration if duration > 0 and nf > 1 else 30.0,
                rot=np.concatenate([xyz, w], 2).astype(np.float32),
                trans=v[:, :, 3:6].astype(np.float32), scale=v[:, :, 6:9].astype(np.float32),
                has_rot=stored[:, :3].any(1), has_trans=stored[:, 3:6].any(1), has_scale=stored[:, 6:9].any(1))


def _joint_names(pkg, a, nj):
    d, pool = pkg.data, _pool(pkg)
    off = struct.unpack_from(">I", d, a + 0x34)[0]
    cnt, ptr = struct.unpack_from(">II", d, a + off)
    if pool is None or cnt < nj:
        return [f"joint{i}" for i in range(nj)]
    names = []
    for i in range(cnt - nj, cnt):
        o = pool + struct.unpack_from(">I", d, a + ptr + 12 * i)[0]
        names.append(d[o:d.index(b"\0", o)].decode("latin-1"))
    return names
