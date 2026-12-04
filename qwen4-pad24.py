"""qwen4-pad24.py: derive a Qwen4-35B-A3B checkpoint with 24 query heads (gqa 12) from the 16-head release.

Radiance 2.4.0's qwen4exp plugin has head-256 block-4 attention kernels for gqa 6 and 12 only; Qwen4 is gqa 8.
Each KV group of 8 query heads gets 4 zero heads appended: zero rows (q and gate halves) in q_proj, whose rows
are per head [q 256 | gate 256], and zero columns in o_proj. A padded head's output meets only zero o_proj
columns, so the model's function is unchanged. Unaffected shards are hard links; the 3 shards that hold
attention tensors are rewritten whole under their own names, so the index stays valid. Writes only DST.
usage: python3 -I qwen4-pad24.py SRC DST
"""
import json, os, struct, sys

SRC, DST = sys.argv[1], sys.argv[2]
HEAD, KV, NQ, PAD = 256, 2, 16, 4          # head_dim, KV heads, query heads, zero heads per KV group
G = NQ // KV                                # 8 real heads per group
os.makedirs(DST, exist_ok=False)

idx = json.load(open(f"{SRC}/model.safetensors.index.json"))
wm = idx["weight_map"]
hit = lambda k: k.endswith("self_attn.q_proj.weight") or k.endswith("self_attn.o_proj.weight")
shards = sorted({wm[k] for k in wm if hit(k)})

for root, dirs, files in os.walk(SRC):
    rel = os.path.relpath(root, SRC)
    os.makedirs(os.path.join(DST, rel), exist_ok=True)
    for f in files:
        r = os.path.normpath(os.path.join(rel, f))
        if r in shards or r == "config.json":
            continue
        os.link(os.path.join(root, f), os.path.join(DST, r))

cfg = json.load(open(f"{SRC}/config.json"))
tc = cfg["text_config"]
assert tc["num_attention_heads"] == NQ and tc["num_key_value_heads"] == KV and tc["head_dim"] == HEAD
tc["num_attention_heads"] = NQ + KV * PAD
cfg["radiance_note"] = "query heads padded 16->24 with zero heads (gqa 8->12) by qwen4-pad24.py; function unchanged"
json.dump(cfg, open(f"{DST}/config.json", "w"), indent=2)


def pad_q(buf, rows, cols, esz):
    # rows = NQ * 2 * HEAD; per head 2*HEAD rows
    per = 2 * HEAD * cols * esz
    assert rows == NQ * 2 * HEAD and len(buf) == rows * cols * esz
    out = bytearray()
    for g in range(KV):
        out += buf[g * G * per:(g + 1) * G * per]
        out += bytes(PAD * per)
    return bytes(out), [rows + KV * PAD * 2 * HEAD, cols]


def pad_o(buf, rows, cols, esz):
    assert cols == NQ * HEAD and len(buf) == rows * cols * esz
    grp, z = G * HEAD * esz, bytes(PAD * HEAD * esz)
    rb = cols * esz
    out = bytearray()
    for r in range(rows):
        row = buf[r * rb:(r + 1) * rb]
        for g in range(KV):
            out += row[g * grp:(g + 1) * grp]
            out += z
    return bytes(out), [rows, cols + KV * PAD * HEAD]


ESZ = {"BF16": 2, "F16": 2, "F32": 4}
for sh in shards:
    with open(f"{SRC}/{sh}", "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        meta = hdr.pop("__metadata__", None)
        items = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
        new_hdr, blobs, off = {}, [], 0
        for name, t in items:
            a, b = t["data_offsets"]
            fh.seek(base + a)
            buf = fh.read(b - a)
            shape = t["shape"]
            if hit(name):
                esz = ESZ[t["dtype"]]
                fn = pad_q if name.endswith("q_proj.weight") else pad_o
                buf, shape = fn(buf, shape[0], shape[1], esz)
                print(f"padded {name}: {t['shape']} -> {shape}")
            new_hdr[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [off, off + len(buf)]}
            blobs.append(buf)
            off += len(buf)
    if meta is not None:
        new_hdr["__metadata__"] = meta
    h = json.dumps(new_hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = f"{DST}/{sh}.part"
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(h)))
        out.write(h)
        for bl in blobs:
            out.write(bl)
    os.rename(tmp, f"{DST}/{sh}")
    print(f"wrote {sh} ({off >> 20} MiB of tensors)")
print("done")
