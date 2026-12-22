"""Маппинг humanBones VRM -> ноды."""
import json
import struct

path = r"C:\Users\User\Documents\Strata\Workspace\desktop-avatar\web\models\avatar_a.vrm"
data = open(path, "rb").read()
length = struct.unpack("<I", data[8:12])[0]
off = 12
jc = None
while off < length:
    clen, ctype = struct.unpack("<II", data[off:off + 8])
    if ctype == 0x4E4F534A:
        jc = data[off + 8:off + 8 + clen]
    off += 8 + clen
g = json.loads(jc.decode("utf-8"))
nodes = g["nodes"]
vrm = g["extensions"]["VRM"]
print("specVersion:", vrm.get("specVersion"), "exporter:", vrm.get("exporterVersion"))
hb = vrm["humanoid"]["humanBones"]
print("humanBones:", len(hb))
for b in hb:
    ni = b.get("node")
    nm = nodes[ni].get("name") if isinstance(ni, int) and ni < len(nodes) else ni
    print(f"  {b.get('bone'):16s} -> [{ni}] {nm}")