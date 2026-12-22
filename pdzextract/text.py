"""String tables (.str): u32 count at 0x1C0, then {u16 id, u32 char offset}
entries (little-endian), an 0xFFFF end entry, then UTF-16LE text."""
import struct


def read_str(d):
    n = struct.unpack_from("<I", d, 0x1C0)[0]
    base = 0x1C4 + 6 * n + 6
    out = []
    for i in range(n):
        k, o = struct.unpack_from("<HI", d, 0x1C4 + 6 * i)
        s = e = base + 2 * o
        while e + 1 < len(d) and d[e:e + 2] != b"\0\0":
            e += 2
        out.append((k, d[s:e].decode("utf-16-le", "replace")))
    return out


def to_text(d):
    lines = [f"{k:#06x}\t" + s.replace("\r", "\\r").replace("\n", "\\n") for k, s in read_str(d)]
    return "\n".join(lines) + "\n"
