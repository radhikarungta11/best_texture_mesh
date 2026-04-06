import sys

def parse_vt(file_path):
    vts = []
    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("vt "):
                vts.append([float(x) for x in line.split()[1:3]])
                if len(vts) >= 10: break
    return vts

print("original.obj:", parse_vt("assets/original.obj"))
print("new_original.obj:", parse_vt("assets/new_original.obj"))
