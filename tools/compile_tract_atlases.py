"""Convert openly licensed tractography atlases into the app's lazy tract packs.

Only the sources given on the command line are built:
  python tools/compile_tract_atlases.py --hcp1065 hcp1065_avg_tracts_trk.zip
      --linc DIR_WITH_TRK --enigma ENIGMA_atlas.tar.gz --chauvel FILE.bundles
      --org ORG-Tracts-MRB.zip --org-affine org_to_mni.txt [--out DIR]

Terms and references are listed in fixel_dbs_app/static/references.js. Nothing
is downloaded here. Each bundle keeps up to MAX_LINES streamlines, taken evenly
from the source file and resampled to about SPACING mm, because the fibre filter
tests streamline points (not segments) against the stimulation field.

The matching entries in cache/atlases/catalog.json are added or refreshed. Run this
after compile_all_atlases.py, which rewrites that catalog.
"""
import argparse
import ast
import gzip
import io
import json
import os
import re
import tarfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixel_dbs_app", "cache", "atlases")
MAX_LINES, SPACING, MIN_PTS, MAX_PTS = 40, 2.0, 20, 90
PALETTE = ["#FA4616", "#38BDF8", "#4ADE80", "#FACC15", "#F472B6", "#A78BFA",
           "#2DD4BF", "#FB923C", "#94A3B8", "#E879F9", "#84CC16", "#60A5FA"]

NAMES = {
    "hcp1065_tracts_yeh_2022": "HCP1065 Tractography Atlas (Yeh 2022)",
    "linc_subcortical_pathways_maffei_2026": "LINC Subcortical Pathways (Maffei 2026)",
    "deep_white_matter_chauvel_2022": "Deep White Matter Atlas (Chauvel 2022)",
    "enigma_symmetric_tracts_bagari_2026": "ENIGMA Symmetric Tracts (Ba Gari 2026)",
    "org_fiber_clustering_zhang_2018": "ORG Fiber Clustering Atlas (Zhang 2018)",
}
HCP = {
    "AF": "Arcuate fasciculus", "C_FPH": "Cingulum, frontal parahippocampal", "C_FP": "Cingulum, frontal parietal",
    "C_PHP": "Cingulum, parahippocampal parietal", "C_PH": "Cingulum, parahippocampal", "C_PO": "Cingulum, parolfactory",
    "EMC": "Extreme capsule", "FAT": "Frontal aslant tract", "IFOF": "Inferior fronto-occipital fasciculus",
    "ILF": "Inferior longitudinal fasciculus", "MdLF": "Middle longitudinal fasciculus", "PAT": "Parietal aslant tract",
    "SLF1": "Superior longitudinal fasciculus I", "SLF2": "Superior longitudinal fasciculus II",
    "SLF3": "Superior longitudinal fasciculus III", "UF": "Uncinate fasciculus", "VOF": "Vertical occipital fasciculus",
    "CB": "Cerebellar tracts", "ICP": "Inferior cerebellar peduncle", "MCP": "Middle cerebellar peduncle",
    "SCP": "Superior cerebellar peduncle", "V": "Vermis", "AC": "Anterior commissure", "CC": "Corpus callosum",
    "CNII": "Optic nerve (CN II)", "CNIII": "Oculomotor nerve (CN III)", "CNV": "Trigeminal nerve (CN V)",
    "CNVII": "Facial nerve (CN VII)", "CNVIII": "Vestibulocochlear nerve (CN VIII)", "AR": "Acoustic radiation",
    "CBT": "Corticobulbar tract", "CPT_F": "Corticopontine tract, frontal", "CPT_O": "Corticopontine tract, occipital",
    "CPT_P": "Corticopontine tract, parietal", "CST": "Corticospinal tract", "CS_A": "Corticostriatal tract, anterior",
    "CS_P": "Corticostriatal tract, posterior", "CS_S": "Corticostriatal tract, superior",
    "DRTT": "Dentatorubrothalamic tract", "F": "Fornix", "ML": "Medial lemniscus", "OR": "Optic radiation",
    "RST": "Reticulospinal tract", "TR_A": "Thalamic radiation, anterior", "TR_P": "Thalamic radiation, posterior",
    "TR_S": "Thalamic radiation, superior",
}
AREA = {"4": "motor (area 4)", "6": "premotor (area 6)", "10v": "area 10v", "10ml": "area 10ml", "DlPFC": "dlPFC",
        "DmPFC": "dmPFC", "VlPFC": "vlPFC", "VmPFC": "vmPFC", "FEF": "FEF", "OFC": "OFC", "Opro": "OPro"}
LINC = {
    "AnsaSubthalamica": "Ansa subthalamica", "AnsaLenticularis": "Ansa lenticularis",
    "AnteriorCommissure": "Anterior commissure", "FasciculusRetroflexus": "Fasciculus retroflexus", "Fornix": "Fornix",
    "GPiHb": "GPi - habenula", "GPiPPN": "GPi - PPN", "GPiPf": "GPi - parafascicular thalamus",
    "DentatoThalamicTract": "Dentatothalamic tract", "MedialForebrainBundle": "Medial forebrain bundle",
    "LenticularFasciculus": "Lenticular fasciculus", "MammilloThalamicTract": "Mammillothalamic tract",
    "MedialLemniscus": "Medial lemniscus", "OpticTract": "Optic tract", "StriaMedullaris": "Stria medullaris",
    "StriaTerminalis": "Stria terminalis", "SubthalamicFasciculus": "Subthalamic fasciculus",
    "PuSN": "Putamen - substantia nigra", "STNSN": "STN - substantia nigra", "STNPPN": "STN - PPN",
}
CHAUVEL = {
    "Arcuate": "Arcuate fasciculus", "CPC": "Cortico-ponto-cerebellar fibres", "CingulumDorsal": "Dorsal cingulum",
    "CingulumVentral": "Ventral cingulum", "Cortico-spinal": "Corticospinal tract", "Fornix": "Fornix",
    "FrontalAslants": "Frontal aslant tract", "Hypothalamic-subthalamic_fibers": "Hypothalamic-subthalamic fibres",
    "IFOF": "Inferior fronto-occipital fasciculus", "InferiorLongitudinal": "Inferior longitudinal fasciculus",
    "MiddleLongitudinal": "Middle longitudinal fasciculus", "Opticradiations": "Optic radiation",
    "ThalamicradiationsAnt": "Anterior thalamic radiation", "ThalamicradiationsSup": "Superior thalamic radiation",
    "Uncinate": "Uncinate fasciculus", "VentralVisualStream": "Ventral visual stream",
    "anterior_commissure": "Anterior commissure",
}

ORG = {
    "AF": "Arcuate fasciculus", "CB": "Cingulum bundle", "EC": "External capsule", "EmC": "Extreme capsule",
    "ILF": "Inferior longitudinal fasciculus", "IOFF": "Inferior occipito-frontal fasciculus",
    "MdLF": "Middle longitudinal fasciculus", "PLIC": "Posterior limb of the internal capsule",
    "SLF-I": "Superior longitudinal fasciculus I", "SLF-II": "Superior longitudinal fasciculus II",
    "SLF-III": "Superior longitudinal fasciculus III", "UF": "Uncinate fasciculus", "CPC": "Cortico-ponto-cerebellar",
    "ICP": "Inferior cerebellar peduncle", "Intra-CBLM-IP": "Intracerebellar input and Purkinje tract",
    "Intra-CBLM-PaT": "Intracerebellar parallel tract", "MCP": "Middle cerebellar peduncle",
    "CR-F": "Corona radiata, frontal", "CR-P": "Corona radiata, parietal", "CST": "Corticospinal tract",
    "SF": "Striato-frontal", "SO": "Striato-occipital", "SP": "Striato-parietal",
    "TF": "Thalamo-frontal", "TO": "Thalamo-occipital", "TP": "Thalamo-parietal",
    "Sup-F": "Superficial, frontal", "Sup-FP": "Superficial, frontal-parietal", "Sup-O": "Superficial, occipital",
    "Sup-OT": "Superficial, occipital-temporal", "Sup-P": "Superficial, parietal",
    "Sup-PO": "Superficial, parietal-occipital", "Sup-PT": "Superficial, parietal-temporal",
    "Sup-T": "Superficial, temporal",
}


def resample(line, n):
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, line[:, k]) for k in range(3)], axis=1)


def pick(lines):
    """Evenly spaced streamlines, ignoring ones too short to resample."""
    ok = [i for i in range(len(lines)) if len(lines[i]) >= 2]
    if len(ok) > MAX_LINES:
        ok = [ok[i] for i in np.linspace(0, len(ok) - 1, MAX_LINES).round().astype(int)]
    out = [np.asarray(lines[i], np.float64) for i in ok]
    return [l for l in out if np.isfinite(l).all() and np.linalg.norm(np.diff(l, axis=0), axis=1).sum() > 1.0]


def write_pack(slug, tracts, out):
    """tracts: list of (base, name, hemi, group, total, [N x 3 MNI mm lines])."""
    os.makedirs(out, exist_ok=True)
    bases = sorted({t[0] for t in tracts})
    color = {b: PALETTE[i % len(PALETTE)] for i, b in enumerate(bases)}
    metas, blobs, off = [], [], 0
    for base, name, hemi, group, total, lines in tracts:
        if not lines:
            print("  skipped, no usable streamlines:", base, hemi)
            continue
        length = np.median([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for l in lines])
        n = int(np.clip(np.ceil(length / SPACING) + 1, MIN_PTS, MAX_PTS))
        arr = np.stack([resample(l, n) for l in lines]).astype("<f4")
        flat = arr.reshape(-1, 3)
        metas.append({
            "id": f"{slug}__{hemi}_{base}", "base": base, "name": name, "hemi": hemi, "group": group,
            "color": color[base], "nOrigLines": int(total), "nLines": len(lines), "nPts": n, "offset": off,
            "bbox": [[round(float(v), 1) for v in flat.min(0)], [round(float(v), 1) for v in flat.max(0)]],
        })
        blobs.append(arr.tobytes())
        off += arr.nbytes
    assert len({m["id"] for m in metas}) == len(metas), "duplicate tract id"
    with open(os.path.join(out, f"{slug}_tracts.bin"), "wb") as f:
        f.write(b"".join(blobs))
    with open(os.path.join(out, f"{slug}_tracts.json"), "w", encoding="utf-8") as f:
        json.dump({"tracts": metas}, f, separators=(",", ":"))
    print(f"{slug}: {len(metas)} tracts, {off / 1e6:.2f} MB")
    update_catalog(slug, len(metas), out)


def update_catalog(slug, n_tracts, out):
    path = os.path.join(out, "catalog.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        cat = json.load(f)
    kb = sum(os.path.getsize(os.path.join(out, f"{slug}_tracts.{e}")) for e in ("bin", "json")) / 1024
    entry = {"slug": slug, "name": NAMES[slug], "category": "Cortex, Limbic & Tracts", "nStructures": 0,
             "nTracts": n_tracts, "sizeKB": round(kb, 1), "defaultLoaded": False}
    if slug.startswith("linc_"):
        entry["category"] = "Subcortex & Basal Ganglia"
    at = next((i for i, a in enumerate(cat["atlases"]) if a["slug"] == slug), None)
    if at is None:
        cat["atlases"].append(entry)
    else:
        cat["atlases"][at] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=2)


def load_trk(data):
    import nibabel as nib
    s = nib.streamlines.load(io.BytesIO(data)).streamlines
    return len(s), pick(s)


def side(tag):
    return {"L": "lh", "R": "rh"}.get(tag, "midline")


def build_hcp(path):
    out = []
    with zipfile.ZipFile(path) as z:
        for n in sorted(z.namelist()):
            m = re.fullmatch(r"([^/]+)/(.+?)(?:_([LR]))?\.trk\.gz", n)
            if m:
                total, lines = load_trk(gzip.decompress(z.read(n)))
                out.append((m[2], HCP[m[2]], side(m[3]), f"HCP1065: {m[1]}", total, lines))
    return out


def linc_name(key):
    if key in LINC:
        return LINC[key], "LINC: subcortical"
    m = re.fullmatch(r"(Pu|Th|STN)(.+)", key)
    area = AREA[m[2][0].upper() + m[2][1:]]
    label, group = {"Pu": ("Putamen", "corticostriatal"), "Th": ("Thalamus", "thalamocortical"),
                    "STN": ("STN", "hyperdirect")}[m[1]]
    return f"{label} - {area}", f"LINC: {group}"


def build_linc(folder):
    """Right-hemisphere specimen. The left side is its mirror image, as in the authors' own mirrored file."""
    out = []
    for f in sorted(os.listdir(folder)):
        m = re.search(r"space-MNI152NLin2009bAsym_tract-(\w+?)_track-ifod", f)
        if not m or re.match(r"(SE|TH)[A-Z]", m[1]):  # hotspot subsets repeat the same pathways
            continue
        name, group = linc_name(m[1])
        with open(os.path.join(folder, f), "rb") as fh:
            total, lines = load_trk(fh.read())
        out.append((m[1], name, "rh", group, total, lines))
        out.append((m[1], name + " (mirrored)", "lh", group, total, [l * [-1, 1, 1] for l in lines]))
    return out


def build_enigma(path):
    out = []
    groups = {"Association": "association", "Commissure": "commissural",
              "ProjectionBasalGanglia": "basal ganglia projection", "ProjectionBrainstem": "brainstem projection"}
    with tarfile.open(path) as t:
        for mem in t:
            n = "/" + mem.name.replace("\\", "/")
            if not mem.isfile() or "/MNI152_1mm/Full/trk/" not in n or os.path.basename(n).startswith("."):
                continue
            data = t.extractfile(mem).read()
            if n.endswith(".gz"):
                data = gzip.decompress(data)
            system, rest = re.sub(r"\.trk(\.gz)?$", "", os.path.basename(n)).split("_", 1)
            m = re.fullmatch(r"(.+?[a-z])([LR])(_.+)?", rest) if system != "Commissure" else None
            base = (m[1] + (m[3] or "")) if m else rest
            name = re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", base).replace("_", ", ")
            name = name.replace("Fronto Occipital", "Fronto-occipital").replace("Fasciculus1", "Fasciculus 1")
            name = re.sub(r"Fasciculus, (\d)", r"Fasciculus \1", name)
            total, lines = load_trk(data)
            out.append((base, name[0] + name[1:].lower(), side(m[2]) if m else "midline",
                        f"ENIGMA: {groups[system]}", total, lines))
    return sorted(out, key=lambda r: (r[3], r[0], r[2]))


def build_chauvel(path):
    """BrainVISA .bundles: int32 count + float32 xyz per curve, in mm from the right/anterior/superior
    corner of the ICBM 2009c 1 mm grid (193 x 229 x 193; last voxel centres at +96, +96, +114 mm)."""
    with open(path, encoding="utf-8") as f:
        head = ast.literal_eval(f.read().split("=", 1)[1].strip())
    raw = np.fromfile(os.path.splitext(path)[0] + ".bundlesdata", "<i4")
    fl = raw.view("<f4")
    corner = np.array([96.0, 96.0, 114.0])
    pos, out = 0, []
    for label, count in zip(head["labels"], head["curve3d_counts"]):
        curves = []
        for _ in range(count):
            n = int(raw[pos])
            curves.append((pos + 1, n))
            pos += 1 + 3 * n
        keep = [curves[i] for i in np.linspace(0, count - 1, min(MAX_LINES, count)).round().astype(int)]
        lines = pick([corner - fl[o:o + 3 * n].reshape(-1, 3).astype(np.float64) for o, n in keep])
        base, _, h = label.rpartition("_")
        if h not in ("left", "right"):
            base, h = label, ""
        out.append((base, CHAUVEL.get(base) or f"Corpus callosum, Witelson {base}",
                    {"left": "lh", "right": "rh"}.get(h, "midline"), "Chauvel deep white matter", count, lines))
    assert pos == len(raw), "bundlesdata length mismatch"
    return out


def org_group(key):
    if key.startswith("Sup-"):
        return "ORG: superficial"
    if key.startswith("CC"):
        return "ORG: commissural"
    if key in ("CPC", "ICP", "MCP") or key.startswith("Intra-CBLM"):
        return "ORG: cerebellar"
    if key in ("CR-F", "CR-P", "CST", "PLIC", "SF", "SO", "SP", "TF", "TO", "TP"):
        return "ORG: projection"
    return "ORG: association"


def read_vtk_lines(data):
    """Binary legacy VTK polydata (3D Slicer, SPACE=RAS) -> list of N x 3 lines."""
    assert b"SPACE=RAS" in data[:120], "expected RAS coordinates"
    m = re.search(rb"POINTS (\d+) float\n", data[:400])
    n = int(m[1])
    pts = np.frombuffer(data, ">f4", n * 3, m.end()).reshape(n, 3)
    m = re.compile(rb"\s*LINES (\d+) (\d+)\n").match(data, m.end() + n * 12)
    conn = np.frombuffer(data, ">i4", int(m[2]), m.end())
    out, i = [], 0
    for _ in range(int(m[1])):
        out.append(pts[conn[i + 1:i + 1 + conn[i]]])
        i += 1 + conn[i]
    return out


def build_org(path, affine_path):
    """Clusters are bilateral: a line belongs to the side that holds over 60% of its points.
    affine_path is a 4 x 4 text matrix from the atlas space to MNI (tools/register_org_atlas.py)."""
    A = np.loadtxt(affine_path)
    out = []
    with zipfile.ZipFile(path) as z:
        for n in sorted(z.namelist()):
            m = re.fullmatch(r"ORG-Tracts-MRB/T_(.+)\.mrb", n)
            if not m:
                continue
            key, lines = m[1], []
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                for v in sorted(i for i in inner.namelist() if i.endswith(".vtk")):
                    lines += read_vtk_lines(inner.read(v))
            lines = [l for l in lines if len(l) >= 2]
            name = ORG.get(key) or f"Corpus callosum {key[2:]}"
            if key.startswith("CC") or key == "MCP":
                parts = {"midline": lines}
            else:
                left = np.array([(l[:, 0] < 0).mean() for l in lines])
                parts = {"lh": [l for l, f in zip(lines, left) if f > 0.6],
                         "rh": [l for l, f in zip(lines, left) if f < 0.4]}
            for hemi, part in parts.items():
                kept = [l @ A[:3, :3].T + A[:3, 3] for l in pick(part)]
                out.append((key, name, hemi, org_group(key), len(part), kept))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("hcp1065", "linc", "enigma", "chauvel", "org", "org-affine"):
        ap.add_argument("--" + name)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.hcp1065:
        write_pack("hcp1065_tracts_yeh_2022", build_hcp(a.hcp1065), a.out)
    if a.linc:
        write_pack("linc_subcortical_pathways_maffei_2026", build_linc(a.linc), a.out)
    if a.chauvel:
        write_pack("deep_white_matter_chauvel_2022", build_chauvel(a.chauvel), a.out)
    if a.enigma:
        write_pack("enigma_symmetric_tracts_bagari_2026", build_enigma(a.enigma), a.out)
    if a.org:
        write_pack("org_fiber_clustering_zhang_2018", build_org(a.org, a.org_affine), a.out)
