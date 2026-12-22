"""Разбор GLB/VRM: список нод-сустовов и иерархия (для RetargetMap)."""
import json
import struct
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\User\Documents\Strata\Workspace\desktop-avatar\web\models\avatar_a.vrm"

with open(path, "rb") as f:
    data = f.read()

# GLB: magic(4) version(4) length(4), затем чанки: length(4) type(4) data
assert data[:4] == b"glTF", "не GLB"
length = struct.unpack("<I", data[8:12])[0]
off = 12
json_chunk = None
while off < length:
    clen, ctype = struct.unpack("<II", data[off:off + 8])
    if ctype == 0x4E4F534A:  # JSON
        json_chunk = data[off + 8:off + 8 + clen]
    off += 8 + clen
g = json.loads(json_chunk.decode("utf-8"))

nodes = g["nodes"]
print(f"всего нод: {len(nodes)}")

# корни и дети
children = {i: [] for i in range(len(nodes))}
roots = []
has_parent = set()
for i, n in enumerate(nodes):
    for c in n.get("children", []):
        children[c].append(i)
for i, n in enumerate(nodes):
    if not any(i in children[j] for j in range(len(nodes))):
        roots.append(i)
print("корни:", [(i, nodes[i].get("name")) for i in roots])

# скелетные ноды (имена J_Bip_* / J_* / bone)
print("\n--- ноды с именами суставов ---")


def walk(i, depth):
    n = nodes[i]
    name = n.get("name", "?")
    has_trs = ("translation" in n) or ("rotation" in n) or ("matrix" in n)
    mark = "*" if name.startswith("J_") or "bone" in name.lower() else " "
    if mark == "*" or depth <= 2:
        t = n.get("translation")
        r = n.get("rotation")
        extra = ""
        if t:
            extra += f" T=({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})"
        if r:
            extra += f" R=({r[0]:.3f},{r[1]:.3f},{r[2]:.3f},{r[3]:.3f})"
        print(f"{'  ' * depth}{mark} [{i}] {name}{extra}")
    for c in n.get("children", []):
        walk(c, depth + 1)


for r in roots:
    walk(r, 0)

# метаданные VRM (extensions)
ext = g.get("extensions", {})
print("\nextensions:", list(ext.keys()))
if "VRM" in ext:
    vrm = ext["VRM"]
    if "humanoid" in vrm:
        hum = vrm["humanoid"]
        print("humanoid bone count:", len(hum.get("bones", [])) if isinstance(hum, dict) else "?")
        # VRM 1.0: humanoid.bones — список {bone: nodeIndex, ...}
        if isinstance(hum, dict) and "bones" in hum:
            for b in hum["bones"]:
                print("  humanoid bone:", {k: (nodes[v].get("name") if isinstance(v, int) and v < len(nodes) else v)
                                           for k, v in b.items()})