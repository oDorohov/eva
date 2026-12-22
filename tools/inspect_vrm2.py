"""Углублённый разбор: VRM-экстеншн, дети Body, все ноды J_Bip_*."""
import json
import struct
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\User\Documents\Strata\Workspace\desktop-avatar\web\models\avatar_a.vrm"

with open(path, "rb") as f:
    data = f.read()

length = struct.unpack("<I", data[8:12])[0]
off = 12
json_chunk = None
while off < length:
    clen, ctype = struct.unpack("<II", data[off:off + 8])
    if ctype == 0x4E4F534A:
        json_chunk = data[off + 8:off + 8 + clen]
    off += 8 + clen
g = json.loads(json_chunk.decode("utf-8"))
nodes = g["nodes"]

ext = g.get("extensions", {})
vrm = ext.get("VRM", {})
print("VRM keys:", list(vrm.keys()))
hum = vrm.get("humanoid")
if isinstance(hum, dict):
    print("humanoid keys:", list(hum.keys()))
    arm = hum.get("armature")
    if isinstance(arm, dict):
        print("armature keys:", list(arm.keys()))
        bones = arm.get("bones", [])
        print("bones:", len(bones))
        for b in bones:
            ni = b.get("node")
            nm = nodes[ni].get("name") if isinstance(ni, int) and ni < len(nodes) else ni
            print(f"   {b.get('bone'):20s} -> [{ni}] {nm}")
    # VRM 1.0 variant
    if "bones" in hum:
        print("vrm1 bones:", len(hum["bones"]))
        for b in hum["bones"][:30]:
            print("   ", b)

print("\n--- дети нод 0 (Face) и 1 (Body) ---")
for i in (0, 1):
    print(i, nodes[i].get("name"), "children:", nodes[i].get("children"))

print("\n--- все ноды, имя содержит Bip ---")
for i, n in enumerate(nodes):
    nm = n.get("name", "")
    if "Bip" in nm:
        t = n.get("translation")
        ts = f" T=({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})" if t else ""
        print(f"[{i}] {nm}{ts} children={n.get('children')}")

print("\n--- scene/mesh info ---")
print("scenes:", g.get("scenes"))
print("scene nodes:", g["scenes"][g.get("scene", 0)].get("nodes") if g.get("scenes") else None)