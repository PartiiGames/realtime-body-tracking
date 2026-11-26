# Blender (headless: Blender -b -P render_people.py -- <out_dir> <size> <glb> [<glb> ...]): render humanoid character models standing
# side by side, facing the camera, in their bind pose, into one square image for the pose parity check. Writes
#   people.png, people.rgb (size*size*3 uint8, rows top-down) and people.json (projected COCO joints per body, pixels).
# The character models are internal: keep the renders local (never commit, never upload). Cycles on the CPU, no window.
import bpy, sys, json, math
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out, size, glbs = argv[0], int(argv[1]), argv[2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

COCO = [  # (name, mixamo bone whose head is the joint); face points come from the Head bone below
    ("left_shoulder", "LeftArm"), ("right_shoulder", "RightArm"), ("left_elbow", "LeftForeArm"), ("right_elbow", "RightForeArm"),
    ("left_wrist", "LeftHand"), ("right_wrist", "RightHand"), ("left_hip", "LeftUpLeg"), ("right_hip", "RightUpLeg"),
    ("left_knee", "LeftLeg"), ("right_knee", "RightLeg"), ("left_ankle", "LeftFoot"), ("right_ankle", "RightFoot"),
]

bodies = []
gap = 0.75
for i, g in enumerate(glbs):
    before = set(sc.objects)
    bpy.ops.import_scene.gltf(filepath=g)
    new = [o for o in sc.objects if o not in before]
    roots = [o for o in new if o.parent is None]
    x = (i - (len(glbs) - 1) / 2) * gap
    for r in roots:
        r.location.x += x  # glTF +Z facing becomes Blender -Y: everyone faces -Y
    arm = next((o for o in new if o.type == "ARMATURE"), None)
    bodies.append((g, arm, [o for o in new if o.type == "MESH"]))
bpy.context.view_layer.update()

# bounds of all meshes (evaluated: skinned in the bind pose)
dg = bpy.context.evaluated_depsgraph_get()
lo, hi = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
for _, _, ms in bodies:
    for m in ms:
        e = m.evaluated_get(dg)
        for v in e.to_mesh().vertices:
            p = e.matrix_world @ v.co
            lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
        e.to_mesh_clear()
c = (lo + hi) / 2
span = max(hi.z - lo.z, hi.x - lo.x)

cam_d = bpy.data.cameras.new("cam"); cam_d.lens = 50; cam_d.sensor_width = 36; cam_d.sensor_fit = "VERTICAL"; cam_d.sensor_height = 36
cam = bpy.data.objects.new("cam", cam_d); sc.collection.objects.link(cam); sc.camera = cam
fov = 2 * math.atan(18 / 50)
dist = (span / 0.80) / 2 / math.tan(fov / 2)  # the group fills about 80 % of the frame
cam.location = (c.x, c.y - dist, c.z)
cam.rotation_euler = (math.pi / 2, 0, 0)  # looks along +Y

for name, loc, en in [("key", (c.x - 2, c.y - 4, c.z + 3), 800), ("fill", (c.x + 3, c.y - 3, c.z + 1), 300)]:
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = en; ld.size = 3
    lo_ = bpy.data.objects.new(name, ld); lo_.location = loc; sc.collection.objects.link(lo_)
    lo_.rotation_euler = (Vector(c) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.45, 0.47, 0.5, 1); sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.6

sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 48; sc.cycles.use_denoising = False
sc.render.resolution_x = sc.render.resolution_y = size; sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"
sc.render.filepath = f"{out}/people.png"
bpy.ops.render.render(write_still=True)

img = bpy.data.images.load(f"{out}/people.png")
px = list(img.pixels)  # RGBA float, rows bottom-up
raw = bytearray(size * size * 3)
for yy in range(size):
    src = (size - 1 - yy) * size * 4
    for xx in range(size):
        for k in range(3):
            raw[(yy * size + xx) * 3 + k] = max(0, min(255, round(px[src + xx * 4 + k] * 255)))
open(f"{out}/people.rgb", "wb").write(bytes(raw))

def proj(p):
    v = world_to_camera_view(sc, cam, p)
    return [round(v.x * size, 2), round((1 - v.y) * size, 2)]

meta = []
for g, arm, _ in bodies:
    j = {}
    if arm:
        bones = {b.name.split(":")[-1]: b for b in arm.pose.bones}
        for name, bn in COCO:
            if bn in bones:
                j[name] = proj(arm.matrix_world @ bones[bn].head)
        if "Head" in bones:
            hb = bones["Head"]
            j["head_top"] = proj(arm.matrix_world @ hb.tail)
            j["neck"] = proj(arm.matrix_world @ hb.head)
    meta.append({"glb": g.split("/")[-1], "joints_px": j})
json.dump({"size": size, "bodies": meta, "camera_m": list(cam.location), "fill": 0.80}, open(f"{out}/people.json", "w"), indent=1)
print("RENDER OK", out, len(bodies), "bodies")
