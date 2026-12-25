"""

KONSEP: "Vas keramik porselen biru-putih dengan bibir emas" (model sendiri, hero/fokus utama)
di atas pedestal, berdampingan dengan model eksternal PBR (patung kuda Poly Haven),
di dalam studio cyclorama gelap dengan 3-point lighting.
"""
import bpy, bmesh, os, re, math, zlib, struct
import numpy as np
from mathutils import Vector

OUTPUT_DIR          = os.path.join(os.path.expanduser("~"), "blender_scene_tugas")
EXTERNAL_MODEL_PATH = r"C:\Users\Admin\Downloads\horse_statue_01_4k.blend\horse_statue_01_4k.blend"
EXTERNAL_TEX_DIR    = ""   # folder tekstur PBR (dipakai jika model tidak membawa material, atau FORCE_REBUILD=True)
FORCE_REBUILD_EXT   = False
EXTERNAL_TARGET_H   = 2.1  # tinggi model eksternal di scene 
ENGINE              = "EEVEE"    # "CYCLES" atau "EEVEE"
SAMPLES             = 32
RES_X, RES_Y        = 1280, 720
HDRI_PATH           = ""   # opsional: file .hdr/.exr untuk pencahayaan lingkungan

os.makedirs(OUTPUT_DIR, exist_ok=True)
VASE_TEX_DIR = os.path.join(OUTPUT_DIR, "textures_vase")
os.makedirs(VASE_TEX_DIR, exist_ok=True)


# =====================================================================
# 0. UTILITAS
# =====================================================================
def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.images):
        for d in list(coll):
            coll.remove(d)


def write_png(path, rgb_uint8):
    """Tulis PNG RGB 8-bit tanpa library eksternal. Baris 0 array = bawah gambar (v=0)."""
    arr = rgb_uint8[::-1]
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, k):
    for _ in range(k):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0
    return a


# =====================================================================
# 1. MODELING VAS (lathe dari profil + UV manual)
# =====================================================================
VASE_CTRL = [  # (radius, tinggi) - luar naik, bibir, lalu dalam turun
    (0.001, 0.00), (0.25, 0.00), (0.30, 0.05), (0.52, 0.35), (0.58, 0.60),
    (0.45, 0.95), (0.25, 1.20), (0.22, 1.40), (0.30, 1.55), (0.28, 1.56),
    (0.20, 1.42), (0.20, 1.20), (0.40, 0.95), (0.50, 0.60), (0.45, 0.30),
    (0.001, 0.12),
]
SUB = 6      # subdivisi per segmen kontrol (titik kontrol k ada di index k*SUB)
SEG = 96     # jumlah sisi radial


def catmull(pts, n):
    out = []
    for i in range(len(pts) - 1):
        p0 = Vector(pts[max(i - 1, 0)]); p1 = Vector(pts[i])
        p2 = Vector(pts[i + 1]);         p3 = Vector(pts[min(i + 2, len(pts) - 1)])
        for s in range(n):
            t = s / n
            p = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                       + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
            out.append((max(p.x, 0.0005), p.y))
    out.append(pts[-1])
    return out


def build_vase():
    prof = catmull(VASE_CTRL, SUB)
    # panjang busur -> koordinat V
    cum = [0.0]
    for i in range(1, len(prof)):
        cum.append(cum[-1] + math.dist(prof[i], prof[i - 1]))
    frac = [c / cum[-1] for c in cum]

    bm = bmesh.new()
    grid = []
    for (r, z) in prof:
        ring = [bm.verts.new((r * math.cos(2 * math.pi * i / SEG),
                              r * math.sin(2 * math.pi * i / SEG), z)) for i in range(SEG)]
        grid.append(ring)
    uv = bm.loops.layers.uv.new("UVMap")
    for j in range(len(prof) - 1):
        for i in range(SEG):
            i2 = (i + 1) % SEG
            f = bm.faces.new([grid[j][i], grid[j][i2], grid[j + 1][i2], grid[j + 1][i]])
            uvs = [(i / SEG, frac[j]), ((i + 1) / SEG, frac[j]),
                   ((i + 1) / SEG, frac[j + 1]), (i / SEG, frac[j + 1])]
            for loop, c in zip(f.loops, uvs):
                loop[uv].uv = c
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("VaseMesh")
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new("Vase_Hero", me)
    bpy.context.scene.collection.objects.link(obj)
    v_body = (frac[2 * SUB], frac[6 * SUB])      # area lukisan di badan luar
    v_gold = (frac[7 * SUB], frac[10 * SUB])     # cincin emas di bibir
    return obj, v_body, v_gold


# =====================================================================
# 2. TEKSTUR -> disimpan sebagai PNG PBR)
# =====================================================================
def gen_vase_textures(outdir, v_body, v_gold):
    W = H = 1024
    u = np.linspace(0, 1, W, endpoint=False)[None, :]
    v = np.linspace(0, 1, H)[:, None]
    rng = np.random.default_rng(7)
    fine = blur(rng.random((H, W)), 2);   fine = (fine - fine.mean()) / fine.std()
    coarse = blur(rng.random((H, W)), 25); coarse = (coarse - coarse.mean()) / coarse.std()

    a, b = v_body
    vn = (v - a) / (b - a)
    band = sstep(0, 0.02, vn) * (1 - sstep(0.98, 1.0, vn))
    diamonds = 0.5 + 0.5 * np.sin(2 * math.pi * 14 * u) * np.sin(2 * math.pi * 5 * vn)
    border = (((vn > -0.02) & (vn < 0.06)) | ((vn > 0.94) & (vn < 1.02))).astype(float)
    blue = np.maximum(band * sstep(0.45, 0.55, diamonds), border) + 0 * fine
    gold = ((v >= v_gold[0]) & (v <= v_gold[1])).astype(float) + 0 * fine

    cream = np.array([0.93, 0.90, 0.82]); blue_c = np.array([0.06, 0.16, 0.48]); gold_c = np.array([1.0, 0.77, 0.34])
    col = cream * (1 - blue)[..., None] + blue_c * blue[..., None]
    col *= (1 + 0.03 * fine[..., None] + 0.03 * coarse[..., None])
    col = col * (1 - gold)[..., None] + gold_c * gold[..., None]

    rough = np.where(gold > 0.5, 0.22 + 0.04 * fine,
                     np.where(blue > 0.5, 0.07 + 0.02 * fine, 0.14 + 0.04 * fine + 0.02 * coarse))
    metal = gold
    h = blur(0.5 + 0.12 * blue + 0.004 * fine * (1 - gold), 1)   # permukaan lebih halus
    S = 6.0                                                       # kekuatan normal map lebih lembut
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * S
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * S
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    normal = n * 0.5 + 0.5
    ao = np.clip(1 - 30 * np.clip(blur(h, 5) - h, 0, None), 0.5, 1)

    to8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    gray = lambda x: np.repeat(to8(x)[..., None], 3, axis=-1)
    write_png(os.path.join(outdir, "vase_basecolor.png"), to8(col))
    write_png(os.path.join(outdir, "vase_roughness.png"), gray(rough))
    write_png(os.path.join(outdir, "vase_metallic.png"), gray(metal))
    write_png(os.path.join(outdir, "vase_normal.png"), to8(normal))
    write_png(os.path.join(outdir, "vase_ao.png"), gray(ao))


# =====================================================================
# 3. MATERIAL PBR OTOMATIS 
# =====================================================================
def classify(fname):
    stem = os.path.splitext(fname.lower())[0]
    toks = set(re.split(r"[^a-z0-9]+", stem))
    if "orm" in toks or "metallicroughness" in stem: return "orm"
    if "normal" in stem or toks & {"nor", "nrm", "norm"}: return "normal"
    if "rough" in stem: return "rough"
    if "metal" in stem: return "metal"
    if "ao" in toks or "occlusion" in stem or "ambient" in stem: return "ao"
    if "emis" in stem: return "emit"
    if any(k in stem for k in ("basecolor", "albedo", "diffuse", "base_color")) or toks & {"col", "color", "diff", "base"}:
        return "base"
    return None


def build_pbr_material(name, folder, uv_scale=1.0):
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".webp")
    found, dx_flag = {}, False
    for root, _, fs in os.walk(folder):
        for f in sorted(fs):
            if f.lower().endswith(exts):
                k = classify(f)
                if k and k not in found:
                    found[k] = os.path.join(root, f)
                    if k == "normal" and re.search(r"(^|[^a-z])dx([^a-z]|$)", f.lower()):
                        dx_flag = True

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree; N = nt.nodes; L = nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial"); out.location = (700, 0)
    bsdf = N.new("ShaderNodeBsdfPrincipled"); bsdf.location = (400, 0)
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = N.new("ShaderNodeTexCoord"); tc.location = (-1100, 0)
    mp = N.new("ShaderNodeMapping"); mp.location = (-900, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    L.new(tc.outputs["UV"], mp.inputs["Vector"])

    def tex(key, nonc, y):
        n = N.new("ShaderNodeTexImage"); n.location = (-650, y)
        n.image = bpy.data.images.load(found[key], check_existing=True)
        if nonc: n.image.colorspace_settings.name = "Non-Color"
        L.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n

    ao_out = None
    if "orm" in found:
        t = tex("orm", True, -100)
        sep = N.new("ShaderNodeSeparateColor"); sep.location = (-350, -100)
        L.new(t.outputs["Color"], sep.inputs["Color"])
        ao_out = sep.outputs["Red"]
        L.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        L.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    if "rough" in found:
        L.new(tex("rough", True, -100).outputs["Color"], bsdf.inputs["Roughness"])
    if "metal" in found:
        L.new(tex("metal", True, -400).outputs["Color"], bsdf.inputs["Metallic"])
    if "ao" in found:
        ao_out = tex("ao", True, -700).outputs["Color"]
    if "base" in found:
        base = tex("base", False, 300)
        if ao_out is not None:
            mix = N.new("ShaderNodeMixRGB"); mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0; mix.location = (150, 250)
            L.new(base.outputs["Color"], mix.inputs[1]); L.new(ao_out, mix.inputs[2])
            L.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            L.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    if "normal" in found:
        nt_ = tex("normal", True, -1000)
        src = nt_.outputs["Color"]
        if dx_flag:  # DirectX -> OpenGL: balik channel hijau
            sep = N.new("ShaderNodeSeparateColor"); sep.location = (-400, -1000)
            inv = N.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
            inv.location = (-250, -1050)
            com = N.new("ShaderNodeCombineColor"); com.location = (-100, -1000)
            L.new(src, sep.inputs["Color"]); L.new(sep.outputs["Green"], inv.inputs[1])
            L.new(sep.outputs["Red"], com.inputs["Red"]); L.new(inv.outputs["Value"], com.inputs["Green"])
            L.new(sep.outputs["Blue"], com.inputs["Blue"])
            src = com.outputs["Color"]
        nm = N.new("ShaderNodeNormalMap"); nm.location = (150, -1000); nm.inputs["Strength"].default_value = 1.0
        L.new(src, nm.inputs["Color"]); L.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if "emit" in found:
        e = tex("emit", False, -1300)
        key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        L.new(e.outputs["Color"], bsdf.inputs[key])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 3.0
    print(f"[PBR] {name}: map terdeteksi -> {sorted(found.keys())}")
    return mat


def simple_material(name, color, rough, metal=0.0, bump=0.0, noise_scale=40):
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    N = mat.node_tree.nodes; L = mat.node_tree.links
    b = N.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if bump > 0:
        nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = noise_scale
        nz.inputs["Detail"].default_value = 10
        bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
        L.new(nz.outputs["Fac"], bp.inputs["Height"]); L.new(bp.outputs["Normal"], b.inputs["Normal"])
    return mat


# =====================================================================
# 4. MODEL EKSTERNAL (import + normalisasi skala/posisi)
# =====================================================================
def import_external(path):
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".blend":
        # ambil semua objek dari file .blend (kamera/lampu bawaan dibuang)
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for o in dst.objects:
            if o is None:
                continue
            if o.type in ("CAMERA", "LIGHT"):
                bpy.data.objects.remove(o, do_unlink=True)
            else:
                bpy.context.scene.collection.objects.link(o)
    else:
        raise RuntimeError("Format tidak didukung: " + ext)
    return [o for o in bpy.data.objects if o not in before]


def world_bbox(objs):
    pts = []
    for o in objs:
        if o.type == "MESH":
            pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def make_external():
    if EXTERNAL_MODEL_PATH and os.path.exists(EXTERNAL_MODEL_PATH):
        new = import_external(EXTERNAL_MODEL_PATH)
        root = bpy.data.objects.new("External_Root", None)
        bpy.context.scene.collection.objects.link(root)
        for o in new:
            if o.parent is None:
                o.parent = root
        bpy.context.view_layer.update()
        meshes = [o for o in new if o.type == "MESH"]
        mn, mx = world_bbox(meshes)
        root.scale = (EXTERNAL_TARGET_H / (mx.z - mn.z),) * 3
        bpy.context.view_layer.update()
        mn, mx = world_bbox(meshes)
        c = (mn + mx) / 2
        root.location = Vector((-c.x, -c.y, -mn.z))   # pusat di origin, dasar di z=0
        bpy.context.view_layer.update()
        # rebuild material bila diminta / model tanpa tekstur
        if EXTERNAL_TEX_DIR and os.path.isdir(EXTERNAL_TEX_DIR):
            need = FORCE_REBUILD_EXT or not any(
                n.type == "TEX_IMAGE" for o in meshes for s in o.material_slots if s.material and s.material.node_tree
                for n in s.material.node_tree.nodes)
            if need:
                m = build_pbr_material("External_PBR", EXTERNAL_TEX_DIR)
                for o in meshes:
                    o.data.materials.clear(); o.data.materials.append(m)
        for o in meshes:
            for p in o.data.polygons: p.use_smooth = True
        return root
    # ---- placeholder bila belum ada model eksternal ----
    print("[!] EXTERNAL_MODEL_PATH kosong -> memakai placeholder bola. Ganti dengan model PBR asli!")
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=EXTERNAL_TARGET_H / 2,
                                         location=(0, 0, EXTERNAL_TARGET_H / 2))
    o = bpy.context.active_object; o.name = "External_Placeholder"
    bpy.ops.object.shade_smooth()
    if EXTERNAL_TEX_DIR and os.path.isdir(EXTERNAL_TEX_DIR):
        o.data.materials.append(build_pbr_material("External_PBR", EXTERNAL_TEX_DIR))
    else:
        o.data.materials.append(simple_material("Placeholder_Metal", (0.8, 0.8, 0.82), 0.25, 1.0))
    return o


# =====================================================================
# 5. SCENE: ground/cyclorama, pedestal, penempatan
# =====================================================================
def build_cyclorama():
    pts = [(y, 0.0) for y in np.linspace(-14, 1, 12)]
    R, cy, cz = 2.5, 1.0, 2.5
    pts += [(cy + R * math.sin(t), cz - R * math.cos(t)) for t in np.linspace(0, math.pi / 2, 16)[1:]]
    pts += [(3.5, z) for z in np.linspace(2.5, 10, 6)[1:]]
    bm = bmesh.new(); X = 18
    rows = [(bm.verts.new((-X, y, z)), bm.verts.new((X, y, z))) for (y, z) in pts]
    for k in range(len(rows) - 1):
        bm.faces.new([rows[k][0], rows[k][1], rows[k + 1][1], rows[k + 1][0]])
    me = bpy.data.meshes.new("CycloMesh"); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new("Cyclorama_Ground", me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(simple_material("Ground_Dark", (0.02, 0.022, 0.028), 0.45, 0.0, bump=0.08, noise_scale=80))
    return o


def build_pedestal(loc):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.95, depth=0.4, vertices=96, location=(loc[0], loc[1], 0.2))
    o = bpy.context.active_object; o.name = "Pedestal"
    bv = o.modifiers.new("Bevel", "BEVEL"); bv.width = 0.03; bv.segments = 4
    bpy.ops.object.shade_smooth()
    o.data.materials.append(simple_material("Pedestal_Concrete", (0.10, 0.10, 0.11), 0.6, 0.0, bump=0.15, noise_scale=120))
    return o


# =====================================================================
# 6. LIGHTING (3-point + world)
# =====================================================================
def add_area(name, loc, energy, size, color, target):
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = energy; ld.size = size; ld.color = color
    o = bpy.data.objects.new(name, ld); bpy.context.scene.collection.objects.link(o); o.location = loc
    c = o.constraints.new("TRACK_TO"); c.target = target; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    return o


def setup_world():
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w; w.use_nodes = True
    N = w.node_tree.nodes; L = w.node_tree.links; N.clear()
    out = N.new("ShaderNodeOutputWorld"); bg = N.new("ShaderNodeBackground"); L.new(bg.outputs[0], out.inputs[0])
    if HDRI_PATH and os.path.exists(HDRI_PATH):
        env = N.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(HDRI_PATH)
        L.new(env.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 0.35
    else:
        bg.inputs[0].default_value = (0.02, 0.026, 0.04, 1); bg.inputs[1].default_value = 1.0


# =====================================================================
# 7. CAMERA & RENDER
# =====================================================================
def setup_camera(focus_obj, look_at):
    cd = bpy.data.cameras.new("Cam"); cd.lens = 70; cd.sensor_width = 36
    cam = bpy.data.objects.new("Camera", cd); bpy.context.scene.collection.objects.link(cam)
    cam.location = (0.4, -10.0, 2.1)
    tgt = bpy.data.objects.new("CamTarget", None); tgt.location = look_at
    bpy.context.scene.collection.objects.link(tgt)
    c = cam.constraints.new("TRACK_TO"); c.target = tgt; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    cd.dof.use_dof = True; cd.dof.focus_object = focus_obj; cd.dof.aperture_fstop = 5.6
    bpy.context.scene.camera = cam
    return cam


def setup_render(scene):
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = RES_X, RES_Y, 100
    r.image_settings.file_format = "PNG"; r.image_settings.color_depth = "16"
    r.filepath = os.path.join(OUTPUT_DIR, "render_final.png")
    if ENGINE.upper() == "CYCLES":
        r.engine = "CYCLES"; cy = scene.cycles
        cy.samples = SAMPLES; cy.use_denoising = True
        try: cy.denoiser = "OPENIMAGEDENOISE"
        except Exception: pass
        cy.max_bounces = 8; cy.device = "CPU"   # ganti "GPU" jika sudah diaktifkan di Preferences
    else:
        for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try: r.engine = name; break
            except TypeError: continue
        try: scene.eevee.taa_render_samples = SAMPLES
        except Exception: pass
    try: scene.view_settings.view_transform = "AgX"
    except Exception: scene.view_settings.view_transform = "Filmic"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try: scene.view_settings.look = look; break
        except Exception: continue


# =====================================================================
# MAIN
# =====================================================================
def main():
    clear_scene()
    scene = bpy.context.scene

    # --- model sendiri + UV + tekstur
    vase, v_body, v_gold = build_vase()
    gen_vase_textures(VASE_TEX_DIR, v_body, v_gold)
    vase.data.materials.append(build_pbr_material("Vase_Porcelain_PBR", VASE_TEX_DIR))

    VASE_POS = (-1.0, 0.0)
    build_pedestal(VASE_POS)
    vase.location = (VASE_POS[0], VASE_POS[1], 0.4)
    vase.rotation_euler[2] = math.radians(25)

    # --- model eksternal
    ext = make_external()
    ext.location = (ext.location.x + 1.3, ext.location.y + 0.5, ext.location.z)
    ext.rotation_euler[2] = math.radians(-30)

    # --- ground
    build_cyclorama()

    # --- lighting
    setup_world()
    focus = bpy.data.objects.new("LightTarget", None); focus.location = (0.3, 0, 1.0)
    scene.collection.objects.link(focus)
    add_area("Key",  (-5.0, -5.0, 5.0),  900, 3.5, (1.0, 0.93, 0.85), focus)   # utama, hangat, lembut
    add_area("Rim",  (5.0,   4.0, 3.8), 1200, 2.0, (0.6, 0.75, 1.0), focus)    # kontur, dingin
    add_area("Fill", (5.0,  -5.0, 1.6),  200, 4.0, (0.85, 0.9, 1.0), focus)    # isian bayangan
    add_area("TopPedestal", (-1.0, -1.0, 5.5), 350, 1.5, (1, 1, 1), vase)      # highlight vas

    # --- camera & render
    setup_camera(vase, Vector((0.25, 0, 1.0)))
    setup_render(scene)

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUTPUT_DIR, "scene_tugas.blend"))
    print("Scene siap. Mulai render ...")
    bpy.ops.render.render(write_still=True)
    print("SELESAI ->", scene.render.filepath)


main()
