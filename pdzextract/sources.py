"""Input sources. Everything is read through one small interface so the extractors
don't care whether files come from a folder, a disc image or a DLC package:

    src.files            {path: size}, paths use "/" and keep their original case
    src.find(path)       case-insensitive lookup -> real path or None
    src.read(path)       whole file as bytes
    src.copy(path, dst)  stream a file to disk (used for big videos)
"""
import os
import shutil
import struct

SECTOR = 0x800
CHUNK = 1 << 22


class Source:
    kind = "?"

    def __init__(self, path):
        self.path = path
        self.files = {}
        self._lower = None

    def find(self, path):
        if self._lower is None:
            self._lower = {p.lower(): p for p in self.files}
        return self._lower.get(path.replace("\\", "/").lower())

    def read(self, path):
        raise NotImplementedError

    def copy(self, path, dst):
        with open(dst, "wb") as f:
            f.write(self.read(path))

    def close(self):
        pass


class FolderSource(Source):
    kind = "folder"

    def __init__(self, path):
        super().__init__(path)
        for root, _, names in os.walk(path):
            for n in names:
                full = os.path.join(root, n)
                rel = os.path.relpath(full, path).replace(os.sep, "/")
                self.files[rel] = os.path.getsize(full)

    def read(self, path):
        with open(os.path.join(self.path, path), "rb") as f:
            return f.read()

    def copy(self, path, dst):
        shutil.copyfile(os.path.join(self.path, path), dst)


# --- Xbox 360 disc images (XDVDFS) -----------------------------------------

XDVDFS_MAGIC = b"MICROSOFT*XBOX*MEDIA"
# Where the game partition starts: plain XDVDFS dump, XGD2, XGD1, XGD3
PARTITIONS = (0, 0xFD90000, 0x2080000, 0x18300000)


class IsoSource(Source):
    kind = "iso"

    def __init__(self, path):
        super().__init__(path)
        self.f = open(path, "rb")
        self.base = None
        for b in PARTITIONS:
            self.f.seek(b + 0x10000)
            if self.f.read(20) == XDVDFS_MAGIC:
                self.base = b
                break
        if self.base is None:
            raise ValueError("not an Xbox disc image (no XDVDFS header found)")
        root_sector, root_size = struct.unpack("<II", self.f.read(8))
        self.extents = {}
        for p, off, size in self._walk(root_sector, root_size, ""):
            self.files[p] = size
            self.extents[p] = off

    def _walk(self, sector, size, prefix):
        self.f.seek(self.base + sector * SECTOR)
        table = self.f.read(size)
        stack, seen = [0], set()
        while stack:
            off = stack.pop()
            if off in seen or off + 14 > len(table):
                continue
            seen.add(off)
            left, right, sec, sz, attr, nlen = struct.unpack_from("<HHIIBB", table, off)
            if left == 0xFFFF:  # padding at the end of a sector
                continue
            name = table[off + 14:off + 14 + nlen].decode("ascii", "replace")
            if attr & 0x10:
                if sz:
                    yield from self._walk(sec, sz, prefix + name + "/")
            else:
                yield prefix + name, self.base + sec * SECTOR, sz
            for child in (left, right):
                if child:
                    stack.append(child * 4)

    def read(self, path):
        self.f.seek(self.extents[path])
        return self.f.read(self.files[path])

    def copy(self, path, dst):
        self.f.seek(self.extents[path])
        left = self.files[path]
        with open(dst, "wb") as o:
            while left:
                buf = self.f.read(min(left, CHUNK))
                if not buf:
                    break
                o.write(buf)
                left -= len(buf)

    def close(self):
        self.f.close()


# --- STFS packages (Marketplace downloads: LIVE / PIRS / CON) ---------------
# Blocks are 0x1000 bytes with hash tables mixed in between them, so a block
# number has to be mapped to its real position. Layout notes from free60.

class StfsSource(Source):
    kind = "stfs"

    def __init__(self, path):
        super().__init__(path)
        self.f = open(path, "rb")
        head = self.f.read(0x1800)
        if head[:4] not in (b"LIVE", b"PIRS", b"CON "):
            raise ValueError("not an STFS package")
        self.title_id = struct.unpack_from(">I", head, 0x360)[0]
        self.display_name = head[0x411:0x411 + 0x80].decode("utf-16-be", "replace").split("\0")[0]
        header_size = struct.unpack_from(">I", head, 0x340)[0]
        vd = 0x379
        block_sep = head[vd + 2]
        table_blocks = struct.unpack_from("<H", head, vd + 3)[0]
        table_start = int.from_bytes(head[vd + 5:vd + 8], "little")
        # "female" packages (read-only, block separation 1) keep one copy of
        # each hash table, the others keep two
        self.shift = 0 if block_sep & 1 else 1
        self.first_table = (header_size + 0xFFF) & ~0xFFF
        self.chains = {}

        raw = b"".join(self._block(b) for b in self._chain(table_start, table_blocks))
        entries = []
        for i in range(0, len(raw), 0x40):
            e = raw[i:i + 0x40]
            if not e[0]:
                break
            flags = e[0x28]
            name = e[:flags & 0x3F].decode("ascii", "replace")
            start = int.from_bytes(e[0x2F:0x32], "little")
            blocks = int.from_bytes(e[0x29:0x2C], "little")
            parent = struct.unpack_from(">h", e, 0x32)[0]
            size = struct.unpack_from(">I", e, 0x34)[0]
            entries.append((name, bool(flags & 0x80), bool(flags & 0x40), parent, start, blocks, size))

        def full(i):
            parts = []
            while i >= 0 and len(parts) < 64:
                parts.append(entries[i][0])
                i = entries[i][3]
            return "/".join(reversed(parts))

        self.layout = {}
        for i, (name, is_dir, consecutive, parent, start, blocks, size) in enumerate(entries):
            if not is_dir:
                p = full(i)
                self.files[p] = size
                self.layout[p] = (start, blocks, consecutive)

    def _backing(self, block):
        s = self.shift
        n = (((block + 0xAA) // 0xAA) << s) + block
        if block < 0xAA:
            return n
        if block < 0x70E4:
            return n + (((block + 0x70E4) // 0x70E4) << s)
        return (1 << s) + n + (((block + 0x70E4) // 0x70E4) << s)

    def _offset(self, block):
        return self.first_table + (self._backing(block) << 12)

    def _hash_entry(self, block):
        s = self.shift
        step = 0xAB if s == 0 else 0xAC
        if block < 0xAA:
            table = 0
        else:
            table = (block // 0xAA) * step + (((block // 0x70E4) + 1) << s)
            if block // 0x70E4:
                table += 1 << s
        self.f.seek(self.first_table + (table << 12) + (block % 0xAA) * 0x18)
        return self.f.read(0x18)

    def _chain(self, start, count, consecutive=False):
        if consecutive:
            return list(range(start, start + count))
        out, b = [], start
        for _ in range(count):
            out.append(b)
            b = int.from_bytes(self._hash_entry(b)[0x15:0x18], "big")
        return out

    def _block(self, b):
        self.f.seek(self._offset(b))
        return self.f.read(0x1000)

    def _blocks(self, path):
        start, blocks, consecutive = self.layout[path]
        return self._chain(start, blocks, consecutive)

    def read(self, path):
        size = self.files[path]
        return b"".join(self._block(b) for b in self._blocks(path))[:size]

    def copy(self, path, dst):
        left = self.files[path]
        with open(dst, "wb") as o:
            for b in self._blocks(path):
                buf = self._block(b)[:left]
                o.write(buf)
                left -= len(buf)

    def close(self):
        self.f.close()


def open_source(path):
    if os.path.isdir(path):
        return FolderSource(path)
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic in (b"LIVE", b"PIRS", b"CON "):
        return StfsSource(path)
    return IsoSource(path)
