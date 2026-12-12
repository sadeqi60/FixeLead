#!/usr/bin/env python3
"""
FixelDBS Universal Multi-Atlas Compiler
Compiles ALL 74 Lead-DBS MNI152NLin2009bAsym atlases + 4 Cerebellar Atlases (SUIT, Nettekoven 2024, MDTB 10, Buckner 7)
into compact, lazy-loaded WebGL binary packs (`fixel_dbs_app/cache/atlases/<slug>.{bin,json}`).

Default pre-loaded atlas: FOCUS 100 um Atlas (Friedrich et al., Neuron 2027) — 164 nuclei + 154 connectome tracts.
"""

import json
import os
import re
import shutil
import time
import numpy as np
import nibabel as nib
from scipy import ndimage, io as sio
from skimage import measure
import h5py

ROOT = r"c:\Users\hojjat\UF Dropbox\Hojjatollah Sadeqi\Focus"
LEADDBS_ATLASES = r"c:\Users\hojjat\UF Dropbox\Hojjatollah Sadeqi\templates\space\MNI152NLin2009bAsym\atlases"
FIXEL_CACHE = os.path.join(ROOT, "FixelFocus", "focus_fixel_app", "cache")
FIXEL_MODEL = os.path.join(ROOT, "FixelFocus", "focus_fixel_app", "models", "synthmorph_fp16.onnx")
CEREB_CACHE = os.path.join(ROOT, "CerebelFocus", "cerebel_focus_app", "cache")

OUT_APP = os.path.join(ROOT, "FixelDBS", "fixel_dbs_app")
OUT_CACHE = os.path.join(OUT_APP, "cache")
OUT_ATLASES = os.path.join(OUT_CACHE, "atlases")
OUT_MODELS = os.path.join(OUT_APP, "models")
os.makedirs(OUT_ATLASES, exist_ok=True)
os.makedirs(OUT_MODELS, exist_ok=True)

PALETTE = [
    "#FA4616", "#38bdf8", "#22c55e", "#fbbf24", "#a855f7", "#ec4899",
    "#14b8a6", "#f97316", "#60a5fa", "#84cc16", "#f43f5e", "#818cf8",
    "#2dd4bf", "#facc15", "#c084fc", "#fb7185", "#34d399", "#0ea5e9",
]


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.lower()).strip("_")
    return s[:48]


def categorize_atlas(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["cereb", "suit", "nettekoven", "mdtb", "buckner"]):
        return "Cerebellum & Ataxia"
    if any(k in n for k in ["thalam", "thomas", "morel", "ilinsky", "vim", "behrens", "akram", "kumar", "zhang thal", "iglesias"]):
        return "Thalamus"
    if any(k in n for k in ["brainstem", "aan", "ppn", "meola", "tang", "levinson"]):
        return "Brainstem & Arousal"
    if any(k in n for k in ["sweetspot", "response", "dysfunctome", "dyskinesia", "depression", "alzheimer", "headache", "tremor", "decline", "fus", "tor-", "twh", "electrophys"]):
        return "Sweetspots & Networks"
    if any(k in n for k in ["allen", "yeo", "aicha", "hypothalam", "accumbens", "cobra", "fornix", "tract", "pathway", "hyperdirect", "non-motor", "default mode", "striatal"]):
        return "Cortex, Limbic & Tracts"
    return "Subcortex & Basal Ganglia"


def extract_mesh(data_raw, affine, max_verts=2200, max_pts=140):
    """Threshold binary/probabilistic/signed NIfTI volume and extract compact 3D WebGL mesh + interior sample pts."""
    arr = np.asarray(data_raw, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    if arr.ndim != 3:
        return None

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    pos = arr[arr > 0]
    if len(pos) < 6:
        return None

    vmax = float(pos.max())
    # Decide smart threshold: binary (0/1), probability [0..1], or continuous sweetspot/T-map
    unique_small = np.unique(pos[:min(len(pos), 5000)])
    if len(unique_small) <= 3 and vmax <= 255:
        thr = float(unique_small[0]) * 0.5
    elif vmax <= 1.05:
        thr = max(0.25, vmax * 0.45)
    else:
        thr = max(float(np.percentile(pos, 60)), vmax * 0.40)

    mask = arr >= thr
    n_on = int(mask.sum())
    if n_on < 6:
        mask = arr > 0
        n_on = int(mask.sum())
    if n_on < 6:
        return None

    vox_vol = abs(float(np.linalg.det(affine[:3, :3])))
    vol_mm3 = n_on * vox_vol

    coords = np.argwhere(mask)
    lo = np.maximum(0, coords.min(axis=0) - 2)
    hi = np.minimum(mask.shape, coords.max(axis=0) + 3)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)

    # Smart step_size based on bounding box extent so every mesh stays compact & crisp
    max_dim = int(max(sub.shape))
    step = 1 if max_dim <= 42 else (2 if max_dim <= 95 else 3)
    sub_s = ndimage.gaussian_filter(sub, sigma=0.55)
    if sub_s.max() < 0.35:
        sub_s = sub

    verts = None
    for st in [step, step + 1, step + 2]:
        try:
            v, f, n, _ = measure.marching_cubes(sub_s, level=0.40, step_size=st)
            if len(v) <= max_verts or st >= step + 2:
                verts, faces, normals = v, f, n
                break
        except Exception:
            continue
    if verts is None or len(verts) < 4:
        return None

    verts_vox = verts + lo.astype(np.float32)
    hom = np.concatenate([verts_vox, np.ones((len(verts_vox), 1), dtype=np.float32)], axis=1)
    verts_mm = (hom @ affine.T)[:, :3].astype(np.float32)

    try:
        rot = np.linalg.inv(affine[:3, :3]).T.astype(np.float32)
        n_mm = normals.astype(np.float32) @ rot.T
        n_mm /= np.maximum(1e-6, np.linalg.norm(n_mm, axis=1, keepdims=True))
    except Exception:
        n_mm = normals.astype(np.float32)

    if np.linalg.det(affine[:3, :3]) < 0:
        faces = faces[:, [0, 2, 1]]

    rng = np.random.default_rng(n_on)
    if len(coords) > max_pts:
        sel = rng.choice(len(coords), size=max_pts, replace=False)
        pts_vox = coords[sel].astype(np.float32)
    else:
        pts_vox = coords.astype(np.float32)
    phom = np.concatenate([pts_vox, np.ones((len(pts_vox), 1), dtype=np.float32)], axis=1)
    pts_mm = (phom @ affine.T)[:, :3].astype(np.float32)

    centroid = [round(float(x), 2) for x in verts_mm.mean(axis=0)]
    bbox = [
        [round(float(x), 1) for x in verts_mm.min(axis=0)],
        [round(float(x), 1) for x in verts_mm.max(axis=0)],
    ]
    return verts_mm, n_mm.astype(np.float32), faces.astype(np.uint32), pts_mm, centroid, bbox, round(vol_mm3, 1)


def read_mat_tracts(mat_path, max_lines=24, n_pts=20):
    """Read Lead-DBS .mat fiber file (fibers + idx) -> list of (n_pts, 3) float32 streamlines."""
    fibs = None
    idx = None
    try:
        d = sio.loadmat(mat_path, squeeze_me=True)
        if "fibers" in d:
            fibs = np.asarray(d["fibers"], dtype=np.float32)
            idx = np.asarray(d["idx"], dtype=np.int32) if "idx" in d else None
    except Exception:
        try:
            with h5py.File(mat_path, "r") as hf:
                if "fibers" in hf:
                    fibs = np.asarray(hf["fibers"][:], dtype=np.float32)
                    if fibs.shape[0] <= 5 and fibs.shape[1] > 5:
                        fibs = fibs.T
                    if "idx" in hf:
                        idx = np.asarray(hf["idx"][:], dtype=np.int32).ravel()
        except Exception:
            return []

    if fibs is None or fibs.ndim != 2 or fibs.shape[1] < 3 or len(fibs) < 6:
        return []

    # Group by fiber index (4th column or idx array)
    lines = []
    if fibs.shape[1] >= 4:
        ids = fibs[:, 3].astype(np.int32)
        uniq = np.unique(ids)
        step = max(1, len(uniq) // max_lines)
        for uid in uniq[::step][:max_lines]:
            pts = fibs[ids == uid, :3]
            if len(pts) >= 4:
                t0 = np.linspace(0, 1, len(pts))
                t1 = np.linspace(0, 1, n_pts)
                rs = np.stack([np.interp(t1, t0, pts[:, a]) for a in range(3)], axis=1).astype(np.float32)
                lines.append(rs)
    elif idx is not None and len(idx) > 0:
        offsets = np.cumsum(np.concatenate([[0], idx]))
        step = max(1, len(idx) // max_lines)
        for i in range(0, len(idx), step):
            if len(lines) >= max_lines:
                break
            pts = fibs[offsets[i]:offsets[i + 1], :3]
            if len(pts) >= 4:
                t0 = np.linspace(0, 1, len(pts))
                t1 = np.linspace(0, 1, n_pts)
                rs = np.stack([np.interp(t1, t0, pts[:, a]) for a in range(3)], axis=1).astype(np.float32)
                lines.append(rs)
    return lines


def compile_leaddbs_folder(folder_path, atlas_name, slug):
    """Compile one Lead-DBS atlas folder into (structures_meta, bin_bytes, tracts_meta, tracts_bytes)."""
    structures = []
    bin_chunks = []
    byte_off = 0

    tracts = []
    tract_chunks = []
    tract_off = 0

    color_i = 0
    seen_codes = {}

    for sub in ["lh", "rh", "midline", "mixed", ""]:
        sub_dir = os.path.join(folder_path, sub) if sub else folder_path
        if not os.path.isdir(sub_dir):
            continue
        hemi = "lh" if sub == "lh" else ("rh" if sub == "rh" else "midline")
        for fn in sorted(os.listdir(sub_dir)):
            full = os.path.join(sub_dir, fn)
            if not os.path.isfile(full):
                continue
            low = fn.lower()
            if low in ("gm_mask.nii.gz", "gm_mask.nii", "atlas_index.mat"):
                continue

            if low.endswith(".nii.gz") or low.endswith(".nii"):
                base = re.sub(r"\.nii(\.gz)?$", "", fn, flags=re.I)
                code_clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", base).strip("_")[:24]
                if code_clean not in seen_codes:
                    seen_codes[code_clean] = PALETTE[color_i % len(PALETTE)]
                    color_i += 1
                col = seen_codes[code_clean]
                try:
                    img = nib.load(full)
                    mesh = extract_mesh(img.dataobj, img.affine)
                except Exception:
                    mesh = None
                if mesh is None:
                    continue
                verts, norms, faces, pts, centroid, bbox, vol_mm3 = mesh
                vb, nb, fb, pb = verts.tobytes(), norms.tobytes(), faces.tobytes(), pts.tobytes()
                v_off = byte_off; byte_off += len(vb)
                n_off = byte_off; byte_off += len(nb)
                f_off = byte_off; byte_off += len(fb)
                p_off = byte_off; byte_off += len(pb)
                bin_chunks.extend([vb, nb, fb, pb])
                structures.append({
                    "id": f"{slug}__{hemi}_{code_clean}",
                    "atlas": slug,
                    "atlasName": atlas_name,
                    "code": f"{slug[:6]}_{code_clean}" if len(structures) > 0 and False else code_clean,
                    "key": f"{slug}:{code_clean}",
                    "name": base.replace("_", " "),
                    "hemi": hemi,
                    "zone": atlas_name[:34],
                    "color": col,
                    "defaultVisible": True,
                    "volumeMm3": vol_mm3,
                    "centroid": centroid,
                    "bbox": bbox,
                    "nVerts": int(len(verts)),
                    "nFaces": int(len(faces)),
                    "nPts": int(len(pts)),
                    "vOff": v_off,
                    "nOff": n_off,
                    "fOff": f_off,
                    "pOff": p_off,
                })

            elif low.endswith(".mat"):
                base = re.sub(r"\.mat$", "", fn, flags=re.I)
                lines = read_mat_tracts(full)
                if not lines:
                    continue
                col = PALETTE[color_i % len(PALETTE)]
                color_i += 1
                pts_all = np.concatenate(lines, axis=0).astype(np.float32)
                raw = pts_all.tobytes()
                off = tract_off
                tract_off += len(raw)
                tract_chunks.append(raw)
                bbox = [
                    [round(float(x), 1) for x in pts_all.min(axis=0)],
                    [round(float(x), 1) for x in pts_all.max(axis=0)],
                ]
                tracts.append({
                    "id": f"{slug}__{hemi}_{base}",
                    "base": base,
                    "name": base.replace("_", " "),
                    "hemi": hemi,
                    "group": atlas_name[:34],
                    "color": col,
                    "nOrigLines": len(lines) * 8,
                    "nLines": len(lines),
                    "nPts": len(lines[0]),
                    "offset": off,
                    "bbox": bbox,
                })

    return structures, b"".join(bin_chunks), tracts, b"".join(tract_chunks)


def export_cerebellar_packs(catalog):
    """Split CerebelFocus's 4 cerebellar atlases into individual lazy-loaded packs."""
    c_meta = json.load(open(os.path.join(CEREB_CACHE, "atlas_meshes.json"), "r", encoding="utf-8"))
    c_bin = open(os.path.join(CEREB_CACHE, "atlas_meshes.bin"), "rb").read()

    cereb_defs = [
        ("suit_lobules", "SUIT Cerebellar Lobules (Diedrichsen 2009)"),
        ("nettekoven_2024", "Nettekoven 2024 Functional Cerebellum (32)"),
        ("mdtb_10", "MDTB 10-Region Task Cerebellum (King 2019)"),
        ("buckner_7", "Buckner 7-Network Cerebellum (2011)"),
    ]
    for slug, title in cereb_defs:
        structs = []
        chunks = []
        off = 0
        for s in c_meta["structures"]:
            if s.get("atlas") != slug:
                continue
            nv, nf, np_ = s["nVerts"], s["nFaces"], s["nPts"]
            vb = c_bin[s["vOff"]:s["vOff"] + nv * 12]
            nb = c_bin[s["nOff"]:s["nOff"] + nv * 12]
            fb = c_bin[s["fOff"]:s["fOff"] + nf * 12]
            pb = c_bin[s["pOff"]:s["pOff"] + np_ * 12]
            v_off = off; off += len(vb)
            n_off = off; off += len(nb)
            f_off = off; off += len(fb)
            p_off = off; off += len(pb)
            chunks.extend([vb, nb, fb, pb])
            ns = dict(s)
            ns["id"] = f"{slug}__{s['id']}"
            ns["atlas"] = slug
            ns["atlasName"] = title
            ns["key"] = f"{slug}:{s['code']}"
            ns["vOff"], ns["nOff"], ns["fOff"], ns["pOff"] = v_off, n_off, f_off, p_off
            structs.append(ns)
        if not structs:
            continue
        raw = b"".join(chunks)
        open(os.path.join(OUT_ATLASES, f"{slug}.bin"), "wb").write(raw)
        json.dump({"structures": structs}, open(os.path.join(OUT_ATLASES, f"{slug}.json"), "w", encoding="utf-8"))
        catalog.append({
            "slug": slug,
            "name": title,
            "category": "Cerebellum & Ataxia",
            "nStructures": len(structs),
            "nTracts": 0,
            "sizeKB": round(len(raw) / 1024, 1),
            "defaultLoaded": False,
        })
        print(f"  [Cerebellar] {title:48s} | structs={len(structs):3d} | {len(raw)/1024:6.1f} KB")

    # Also copy CerebelFocus ataxia connectome tracts as a lazy-loadable tract pack!
    shutil.copy2(os.path.join(CEREB_CACHE, "connectome_tracts.bin"), os.path.join(OUT_ATLASES, "ataxia_connectome_tracts.bin"))
    shutil.copy2(os.path.join(CEREB_CACHE, "connectome_tracts.json"), os.path.join(OUT_ATLASES, "ataxia_connectome_tracts.json"))
    shutil.copy2(os.path.join(CEREB_CACHE, "mri_cerebellum.bin"), os.path.join(OUT_CACHE, "mri_cerebellum.bin"))
    shutil.copy2(os.path.join(CEREB_CACHE, "mri_cerebellum.json"), os.path.join(OUT_CACHE, "mri_cerebellum.json"))


def main():
    t0 = time.time()
    catalog = []

    # 1. Copy core default FOCUS 100 um Atlas + shared assets
    print("Copying default FOCUS 100 um Atlas, 7T MRI, Brain Shell, MNI Ref & SynthMorph FP16...")
    for fn in [
        "atlas_meshes.bin", "atlas_meshes.json",
        "connectome_tracts.bin", "connectome_tracts.json",
        "mri_subcortex.bin", "mri_subcortex.json",
        "brain_shell.bin", "brain_shell.json",
        "mni_ref_2mm.bin", "mni_ref_2mm.json",
    ]:
        shutil.copy2(os.path.join(FIXEL_CACHE, fn), os.path.join(OUT_CACHE, fn))
    if os.path.exists(FIXEL_MODEL):
        shutil.copy2(FIXEL_MODEL, os.path.join(OUT_MODELS, "synthmorph_fp16.onnx"))

    # Tag FOCUS structures with atlas="focus_2026" & key="focus_2026:<code>"
    f_meta = json.load(open(os.path.join(OUT_CACHE, "atlas_meshes.json"), "r", encoding="utf-8"))
    for s in f_meta["structures"]:
        s["atlas"] = "focus_2026"
        s["atlasName"] = "FOCUS 100 μm Atlas (Friedrich 2027)"
        s["key"] = f"focus_2026:{s['code']}"
    json.dump(f_meta, open(os.path.join(OUT_CACHE, "atlas_meshes.json"), "w", encoding="utf-8"))

    catalog.append({
        "slug": "focus_2026",
        "name": "FOCUS 100 μm Atlas (Friedrich 2027) [Default]",
        "category": "Subcortex & Basal Ganglia",
        "nStructures": len(f_meta["structures"]),
        "nTracts": 154,
        "sizeKB": round(os.path.getsize(os.path.join(OUT_CACHE, "atlas_meshes.bin")) / 1024, 1),
        "defaultLoaded": True,
    })

    # 2. Export 4 Cerebellar Atlases
    export_cerebellar_packs(catalog)

    # 3. Compile ALL remaining Lead-DBS MNI152NLin2009bAsym atlases
    dirs = sorted(d for d in os.listdir(LEADDBS_ATLASES) if os.path.isdir(os.path.join(LEADDBS_ATLASES, d)))
    total_bytes = 0
    for i, name in enumerate(dirs, 1):
        if "focus atlas" in name.lower():
            continue  # Already default pre-loaded at 100 um!
        slug = slugify(name)
        folder = os.path.join(LEADDBS_ATLASES, name)
        structs, raw_bin, tracts, raw_tracts = compile_leaddbs_folder(folder, name, slug)
        if not structs and not tracts:
            print(f"  [{i:2d}/{len(dirs)}] SKIP (empty): {name}")
            continue
        if structs:
            open(os.path.join(OUT_ATLASES, f"{slug}.bin"), "wb").write(raw_bin)
            json.dump({"structures": structs}, open(os.path.join(OUT_ATLASES, f"{slug}.json"), "w", encoding="utf-8"))
        if tracts:
            open(os.path.join(OUT_ATLASES, f"{slug}_tracts.bin"), "wb").write(raw_tracts)
            json.dump({"tracts": tracts}, open(os.path.join(OUT_ATLASES, f"{slug}_tracts.json"), "w", encoding="utf-8"))
        sz = len(raw_bin) + len(raw_tracts)
        total_bytes += sz
        catalog.append({
            "slug": slug,
            "name": name,
            "category": categorize_atlas(name),
            "nStructures": len(structs),
            "nTracts": len(tracts),
            "sizeKB": round(sz / 1024, 1),
            "defaultLoaded": False,
        })
        print(f"  [{i:2d}/{len(dirs)}] {name[:46]:46s} | S={len(structs):3d} T={len(tracts):2d} | {sz/1024:6.1f} KB")

    json.dump({"atlases": catalog}, open(os.path.join(OUT_ATLASES, "catalog.json"), "w", encoding="utf-8"), indent=2)
    print(f"\nDONE in {time.time() - t0:.1f}s! Compiled {len(catalog)} atlases | Lazy packs total: {total_bytes / (1024*1024):.1f} MB")


if __name__ == "__main__":
    main()
