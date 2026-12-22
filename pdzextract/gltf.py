"""Binary glTF (.glb) output: mesh, materials with embedded textures, and the
skeleton with skin weights when the model has one.

Positions are converted from centimetres to metres (glTF's unit) for models
whose scale is known. Joints only translate in the bind pose, so each
joint's inverse bind matrix is a plain translation.
"""
import json
import struct

import numpy as np

ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125


class _Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors = [], []

    def view(self, data, target=None):
        self.bin += b"\0" * (-len(self.bin) % 4)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v["target"] = target
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, kind, target=None, minmax=False):
        ctype = {np.float32: FLOAT, np.uint16: UNSIGNED_SHORT, np.uint32: UNSIGNED_INT}[arr.dtype.type]
        a = dict(bufferView=self.view(np.ascontiguousarray(arr).tobytes(), target), componentType=ctype,
                 count=len(arr), type=kind)
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        self.accessors.append(a)
        return len(self.accessors) - 1


def write_glb(path, name, r, materials, images, model, scale=1.0, animations=()):
    """r: models.mesh() result. materials: obj_materials() entries whose
    diffuse/normal are keys of `images` ({file name: PNG bytes})."""
    b = _Builder()
    used = np.unique(r["t"])
    remap = np.full(len(r["v"]), -1, np.int64)
    remap[used] = np.arange(len(used))
    pos = (r["v"][used] * scale).astype(np.float32)
    uv = r["uv"][used].astype(np.float32).copy()
    uv[:, 1] = 1.0 - uv[:, 1]  # back from OBJ's bottom-left origin
    attrs = dict(POSITION=b.accessor(pos, "VEC3", ARRAY_BUFFER, minmax=True),
                 TEXCOORD_0=b.accessor(uv, "VEC2", ARRAY_BUFFER))
    skel = model.get("skeleton") or []
    if skel and "joints" in r:
        attrs["JOINTS_0"] = b.accessor(r["joints"][used].astype(np.uint16), "VEC4", ARRAY_BUFFER)
        attrs["WEIGHTS_0"] = b.accessor(r["weights"][used].astype(np.float32), "VEC4", ARRAY_BUFFER)

    textures, gl_images, tex_of = [], [], {}

    def texture(fname):
        if fname not in tex_of and fname in images:
            gl_images.append(dict(bufferView=b.view(images[fname]), mimeType="image/png", name=fname[:-4]))
            textures.append(dict(source=len(gl_images) - 1, sampler=0))
            tex_of[fname] = len(textures) - 1
        return tex_of.get(fname)

    gl_mats, prims = [], []
    tris = remap[r["t"]]
    for mi, mt in enumerate(materials):
        sel = r["materials"] == mi
        if mi == len(materials) - 1:
            sel |= r["materials"] == -1
        if not sel.any():
            continue
        gm = dict(name=mt["name"], pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=0.8),
                  doubleSided=True)
        ci = texture(mt["diffuse"]) if mt.get("diffuse") else None
        if ci is not None:
            gm["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=ci)
        ni = texture(mt["normal"]) if mt.get("normal") else None
        if ni is not None:
            gm["normalTexture"] = dict(index=ni)
        if "trans" in mt["name"].lower():
            gm["alphaMode"] = "BLEND"
        gl_mats.append(gm)
        idx = tris[sel].astype(np.uint32).reshape(-1)
        prims.append(dict(attributes=attrs, indices=b.accessor(idx, "SCALAR", ELEMENT_ARRAY_BUFFER),
                          material=len(gl_mats) - 1))

    nodes = [dict(name=name, mesh=0)]
    gltf = dict(asset=dict(version="2.0", generator="PDZExtract"), scene=0,
                meshes=[dict(name=name, primitives=prims)], materials=gl_mats)
    roots = [0]
    if skel:
        first = len(nodes)
        for i, j in enumerate(skel):
            nodes.append(dict(name=j["name"], translation=[c * scale for c in j["local"]]))
        for i, j in enumerate(skel):
            if j["parent"] >= 0:
                nodes[first + j["parent"]].setdefault("children", []).append(first + i)
            else:
                roots.append(first + i)
        ibm = np.zeros((len(skel), 4, 4), np.float32)
        for i, j in enumerate(skel):
            m = np.eye(4, dtype=np.float32)
            m[:3, 3] = [-c * scale for c in j["world"]]
            ibm[i] = m.T  # glTF matrices are column-major
        if "JOINTS_0" in attrs:
            gltf["skins"] = [dict(name=name, joints=list(range(first, first + len(skel))),
                                  inverseBindMatrices=b.accessor(ibm.reshape(-1, 16), "MAT4"),
                                  skeleton=roots[1] if len(roots) > 1 else first)]
            nodes[0]["skin"] = 0
        if animations:
            gltf["animations"] = _animations(b, animations, skel, first, scale)
    gltf["nodes"] = nodes
    gltf["scenes"] = [dict(nodes=roots)]
    if textures:
        gltf["textures"], gltf["images"] = textures, gl_images
        gltf["samplers"] = [dict(wrapS=10497, wrapT=10497)]
    gltf["bufferViews"], gltf["accessors"] = b.views, b.accessors
    gltf["buffers"] = [dict(byteLength=len(b.bin))]

    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    b.bin += b"\0" * (-len(b.bin) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(b.bin)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(b.bin), 0x004E4942) + bytes(b.bin))


def _animations(b, animations, skel, first, scale):
    """animations: [(name, anims.read() result)]. Joints are matched by name;
    joints the clip doesn't move keep their bind pose."""
    by_name = {j["name"].lower(): i for i, j in enumerate(skel)}
    out = []
    for name, an in animations:
        frames = len(an["rot"])
        times = (np.arange(frames, dtype=np.float32) / np.float32(an["fps"]))
        t_acc = None
        samplers, channels = [], []
        for ai, jn in enumerate(an["joints"]):
            ji = by_name.get(jn.lower())
            if ji is None:
                continue
            tracks = [("rotation", an["rot"][:, ai], "VEC4")]
            if an["has_trans"][ai]:
                # stored as offsets from the bind pose
                bind = np.array(skel[ji]["local"], np.float32)
                tracks.append(("translation", (an["trans"][:, ai] + bind) * scale, "VEC3"))
            if an["has_scale"][ai]:
                tracks.append(("scale", an["scale"][:, ai], "VEC3"))
            for path, values, kind in tracks:
                if t_acc is None:
                    t_acc = b.accessor(times, "SCALAR", minmax=True)
                    b.accessors[t_acc]["min"] = [float(times[0])]
                    b.accessors[t_acc]["max"] = [float(times[-1])]
                samplers.append(dict(input=t_acc, output=b.accessor(np.ascontiguousarray(values, np.float32), kind),
                                     interpolation="LINEAR"))
                channels.append(dict(sampler=len(samplers) - 1, target=dict(node=first + ji, path=path)))
        if channels:
            out.append(dict(name=name, samplers=samplers, channels=channels))
    return out


def write_skeleton_glb(path, name, skel, animations, scale=1.0):
    """A skeleton (no mesh) with animations, for clips whose model lives
    in another package."""
    b = _Builder()
    nodes, roots = [], []
    for j in skel:
        nodes.append(dict(name=j["name"], translation=[c * scale for c in j["local"]]))
    for i, j in enumerate(skel):
        if j["parent"] >= 0:
            nodes[j["parent"]].setdefault("children", []).append(i)
        else:
            roots.append(i)
    gltf = dict(asset=dict(version="2.0", generator="PDZExtract"), scene=0, nodes=nodes,
                scenes=[dict(name=name, nodes=roots)])
    anims_out = _animations(b, animations, skel, 0, scale)
    if anims_out:
        gltf["animations"] = anims_out
    gltf["bufferViews"], gltf["accessors"] = b.views, b.accessors
    gltf["buffers"] = [dict(byteLength=len(b.bin))]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    b.bin += b"\0" * (-len(b.bin) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(b.bin)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(b.bin), 0x004E4942) + bytes(b.bin))
