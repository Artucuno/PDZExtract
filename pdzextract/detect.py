"""Works out which build of the game a source is.

Known builds are matched by the SHA-1 of their executables. Retail discs
that aren't in the table can still be told apart by the media ID in
default.xex. The September asset dumps have no executable at all and only
differ in their init.txt, so that is hashed instead.

Executable names are only used as a hint: unreleased prototypes may well
share them, so a name match on its own is reported as an unknown build.
"""
import hashlib
import struct
from dataclasses import dataclass


@dataclass
class Build:
    id: str
    name: str
    kind: str  # retail, demo, prototype, dlc, extra or unknown
    exact: bool = True


TITLE_PDZ = 0x4D5307D3
TITLE_DEMO = 0x4D5387F7
TITLE_BONUS = 0x4D5387DA

MEDIA_IDS = {
    0x41EEAFCB: ("usa-rev0", "USA (Rev 0)"),
    0x40C97944: ("usa-rev1", "USA (Rev 1)"),
    0x6A78E206: ("eur", "Europe"),
}

INIT_TXT = {
    "6766c31e0eb99c1784603efc0d10406fe4381b49": ("sep-02", "September 2, 2005 prototype"),
    "72d42c333af2da6258cf9762185f0268482f85bd": ("sep-19", "September 19, 2005 asset dump"),
    "c1ad3b20ad94e7b834fc63757dcc856377b85c31": ("sep-24", "September 24, 2005 asset dump"),
}

# sha1 of the executable -> build
EXE_HASHES = {
    "2ecb631b3f7a0a1fa9ad581cf1e84ac5a19b4f21": ("jul-22", "July 22, 2005 prototype", "prototype"),  # PDZNR.exe
    "55ebc72456262897e2cd0a6896b246bb7319a1e5": ("jul-22", "July 22, 2005 prototype", "prototype"),  # PDZProfile.exe
    "05d1204fef891e485ad8e2167fac39025bcaa7a2": ("aug-25", "August 25, 2005 prototype", "prototype"),  # PDZ_toplay.exe
    "02b2063e39c0d6066cc83ff7d05193d94faf34a2": ("aug-25", "August 25, 2005 prototype", "prototype"),  # PDZ_totest.exe
    "1c17409da63b25d29a3756a585a348057ff67059": ("sep-02", "September 2, 2005 prototype", "prototype"),
    "b510e9b67edea54680cd9e7e572387077561e99f": ("usa-rev0", "USA (Rev 0)", "retail"),
    "29470e582ff8497f7465d475ed9b819389c83f12": ("usa-rev1", "USA (Rev 1)", "retail"),
    "c24ae39fb18a22de1f18e61dc498393d25eadcaf": ("eur", "Europe", "retail"),
    "e0656da5728365d958bea834610509d3b0d2ac73": ("demo", "Demo", "demo"),
    "9f30dc298da55df710b3b44b817640208d4c4f2e": ("bonus-dvd", "Bonus DVD", "extra"),
}

# exe names seen in known prototypes, used for a hint only
PROTO_EXE_NAMES = {
    "pdznr.exe": "July 22", "pdzprofile.exe": "July 22", "pdz_toplay.exe": "August 25",
    "pdz_totest.exe": "August 25", "defaultdebugpatch.exe": "September 2",
}


def xex_info(data):
    """(title id, media id, version) from an XEX2 header, or None."""
    if data[:4] != b"XEX2":
        return None
    count = struct.unpack_from(">I", data, 0x14)[0]
    for i in range(min(count, 64)):
        key, value = struct.unpack_from(">II", data, 0x18 + i * 8)
        if key == 0x00040006 and value + 24 <= len(data):
            media, version, _, title = struct.unpack_from(">IIII", data, value)
            return title, media, version
    return None


def _top_level(src):
    """Folder the game files sit in (a dump may be inside an extra folder)."""
    for p in src.files:
        low = p.lower()
        for marker in ("default.xex", "pdz/assets/"):
            i = low.find(marker)
            if i >= 0 and (i == 0 or low[i - 1] == "/"):
                return p[:i]
    return ""


def detect(src):
    kind = getattr(src, "kind", "")
    if kind == "stfs":
        name = src.display_name or "downloadable content"
        if src.title_id == TITLE_PDZ:
            return Build(_dlc_id(src), name, "dlc")
        return Build("unknown-dlc", name, "dlc", exact=False)

    top = _top_level(src)
    lower = {p.lower(): p for p in src.files}
    exes = [p for p in src.files if p.lower().endswith((".exe", ".xex"))]

    for p in exes:
        hit = EXE_HASHES.get(hashlib.sha1(src.read(p)).hexdigest())
        if hit:
            return Build(*hit)

    xex = lower.get((top + "default.xex").lower())
    if xex:
        info = xex_info(src.read(xex)[:0x4000])
        if info:
            title, media, version = info
            if title == TITLE_PDZ and media in MEDIA_IDS:
                return Build(*MEDIA_IDS[media], "retail")
            if title == TITLE_DEMO:
                return Build("demo", "Demo (unknown version)", "demo", False)
            if title == TITLE_BONUS:
                return Build("bonus-dvd", "Bonus DVD (unknown version)", "extra", False)
            if title == TITLE_PDZ:
                return Build(f"retail-{media:08x}", f"Retail (unknown disc, version {version})", "retail", False)

    init = lower.get((top + "init.txt").lower())
    if init and not exes:
        hit = INIT_TXT.get(hashlib.sha1(src.read(init)).hexdigest())
        if hit:
            return Build(*hit, "prototype")

    for p in exes:
        hint = PROTO_EXE_NAMES.get(p.rsplit("/", 1)[-1].lower())
        if hint:
            return Build("unknown-prototype", f"Unknown prototype (exe name matches the {hint} build)",
                         "prototype", False)
    if exes and any(p.lower().endswith(".pkg") for p in lower):
        return Build("unknown-prototype", "Unknown prototype", "prototype", False)

    if any("frontendmappack" in p for p in lower):
        return Build(_dlc_id(src), "Map Pack (unpacked)", "dlc")

    if any(p.endswith(".pkg") for p in lower):
        return Build("unknown", "Unknown build", "unknown", exact=False)
    return Build("not-pdz", "Not Perfect Dark Zero", "unknown", exact=False)


def _dlc_id(src):
    low = " ".join(p.lower() for p in src.files)
    if "frontendmappack1" in low:
        return "dlc-mp1"
    if "frontendmappack2" in low:
        return "dlc-mp2"
    return "dlc"
