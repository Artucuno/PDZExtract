"""Game packages (.pkg). Each one is a CAFF container (Rare's format, version
28.01.05.0031 in every PDZ build): a 0x180 byte header, then sections such as
.data (records) and .gpu (texture and vertex data). Release builds
zlib-compress the whole file, prototypes store it as is.

Header fields used here (big-endian):
  0x18  name count        0x1C  symbol count
  0x34  offset in .data of the symbol table block
  0x40  section table, 0x28 bytes per section

The symbol table block sits at the end of .data:
  u32 string bytes, u32 offset per name, the names (source file paths), then
  14-byte symbols {u32 name index (1-based), u32 offset, u32 size,
  u8 section (1-based), u8 kind}.
Every asset has a symbol in .data for its record and, if it has GPU data, a
symbol with the same name in .gpu. That's how textures and meshes are found.
(The relocation lists after the symbols aren't needed for that.)
"""
import re
import struct
import zlib


class Package:
    def __init__(self, raw, name=""):
        self.name = name
        self.damaged = False
        if raw[:4] == b"CAFF":
            self.d = raw
        else:
            try:
                self.d = zlib.decompress(raw)
            except zlib.error:
                # A few copies floating around fail the Adler-32 check by a byte
                # or two. Inflate without the check so the rest still comes out.
                z = zlib.decompressobj(-15)
                self.d = z.decompress(raw[2:]) + z.flush()
                self.damaged = True
        if self.d[:4] != b"CAFF":
            raise ValueError("not a CAFF package")
        self.sections = sections(self.d)
        expected = 0x180 + sum(size for _, size in self.sections.values())
        if self.damaged and len(self.d) != expected:
            # bytes went missing somewhere in .data; the sections after it are
            # still intact, so place those from the end of the file
            end = len(self.d)
            for name in reversed(list(self.sections)):
                if name == ".data":
                    break
                end -= self.sections[name][1]
                self.sections[name] = (end, self.sections[name][1])
            self.sections[".data"] = (0x180, end - 0x180)
        do, ds = self.sections[".data"]
        self.data = self.d[do:do + ds]
        self.gpu_offset, self.gpu_size = self.sections.get(".gpu", (len(self.d), 0))
        self._symbols = None

    @property
    def symbols(self):
        """List of Symbol, or [] if the table can't be read."""
        if self._symbols is None:
            try:
                self._symbols = read_symbols(self)
            except (struct.error, ValueError, IndexError):
                self._symbols = []
        return self._symbols

    @property
    def gpu(self):
        if getattr(self, "_gpu", None) is None:
            self._gpu = self.d[self.gpu_offset:self.gpu_offset + self.gpu_size]
        return self._gpu

    def entry_names(self):
        return entry_names(self.data)

    def label(self):
        """A readable hint of what the package holds, for folder names."""
        names = [n for n in self.entry_names() if n]
        for prefix in ("aid_darkbackground_", "aid_darkcharacter_", "aid_xml_level_", "aid_darkpackage_"):
            for n in names:
                if n.startswith(prefix):
                    return n[len(prefix):]
        for n in names:
            m = re.match(r"aid_[a-z]+_(.+)", n)
            if m:
                return m.group(1)
        return ""


def sections(d):
    out, off = {}, 0x180
    for i in range(4):
        e = 0x40 + i * 0x28
        name = d[e:e + 8].split(b"\0")[0].decode("ascii", "replace")
        if not name.startswith("."):
            break
        size = struct.unpack_from(">I", d, e + 0x10)[0]
        out[name] = (off, size)
        off += size
    return out


def entry_names(data):
    if len(data) < 0x24:
        return []
    n = struct.unpack_from(">I", data, 0x20)[0]
    out = []
    for i in range(min(n, 100000)):
        if 0x40 + i * 0x20 + 8 > len(data):
            break
        o = struct.unpack_from(">I", data, 0x40 + i * 0x20 + 4)[0]
        if o < len(data):
            end = data.find(b"\0", o)
            out.append(data[o:end].decode("ascii", "replace"))
        else:
            out.append(None)
    return out


class Symbol:
    __slots__ = ("index", "name", "offset", "size", "section", "kind")

    def __init__(self, index, name, offset, size, section, kind):
        self.index, self.name, self.offset, self.size = index, name, offset, size
        self.section, self.kind = section, kind

    def __repr__(self):
        return f"Symbol({self.index}, {self.section} {self.offset:#x}+{self.size:#x}, {self.name})"


def read_symbols(pkg):
    d, h = pkg.data, pkg.d
    n_names, n_syms, start = struct.unpack_from(">I", h, 0x18)[0], struct.unpack_from(">I", h, 0x1C)[0], \
        struct.unpack_from(">I", h, 0x34)[0]
    names_order = list(pkg.sections)
    # damaged copies can be a byte or two off, so look around a little
    for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        p = start + delta
        if p < 0 or p + 8 > len(d):
            continue
        str_bytes, first = struct.unpack_from(">II", d, p)
        if first != 0 or str_bytes > len(d):
            continue
        p += 4
        offs = struct.unpack_from(f">{n_names}I", d, p)
        p += 4 * n_names
        blob = d[p:p + str_bytes]
        if len(blob) != str_bytes or any(o >= str_bytes for o in offs):
            continue
        p += str_bytes
        names = []
        for o in offs:
            e = blob.find(b"\0", o)
            names.append(blob[o:e].decode("latin-1"))
        out = []
        for i in range(n_syms):
            ni, off, size, sec, kind = struct.unpack_from(">IIIBB", d, p)
            p += 14
            sec_name = names_order[sec - 1] if 0 < sec <= len(names_order) else None
            out.append(Symbol(i + 1, names[ni - 1] if 0 < ni <= len(names) else "", off, size, sec_name, kind))
        return out
    raise ValueError("symbol table not found")


def gpu_partner(pkg, pos):
    """The .gpu symbol that goes with the .data record at pos (same name),
    or None."""
    index = getattr(pkg, "_gpu_index", None)
    if index is None:
        data_syms = sorted((s for s in pkg.symbols if s.section == ".data"), key=lambda s: s.offset)
        gpu_by_name = {}
        for s in pkg.symbols:
            if s.section == ".gpu":
                gpu_by_name.setdefault(s.name, []).append(s)
        index = pkg._gpu_index = ([s.offset for s in data_syms], data_syms, gpu_by_name)
    starts, data_syms, gpu_by_name = index
    import bisect
    i = bisect.bisect_right(starts, pos) - 1
    if i < 0:
        return None
    ds = data_syms[i]
    if not ds.offset <= pos < ds.offset + ds.size:
        return None
    cands = gpu_by_name.get(ds.name)
    if not cands:
        return None
    # same name used more than once: take the one numbered closest after it
    return min(cands, key=lambda g: (g.index < ds.index, abs(g.index - ds.index)))
