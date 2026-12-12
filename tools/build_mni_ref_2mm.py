"""Rebuild fixel_dbs_app/cache/mni_ref_2mm.bin (the fixed image used for MRI->MNI normalization).

The previously shipped mni_ref_2mm.bin was corrupted: its contrast was inverted/speckled relative to a real
MNI152 T1 (correlation -0.41 inside the brain, most likely a uint8 overflow when it was quantized).
That roughly doubled normalization error in ground-truth tests (dentate 0.47 -> 1.04 mm with SynthMorph).

Usage:
    python tools/build_mni_ref_2mm.py <MNI152 T1 NIfTI> [--brain-threshold 10]
Best input: the Lead-DBS template the atlases are defined in, e.g.
    <Lead-DBS>/templates/space/MNI152NLin2009bAsym/t1.nii (skull-strip it or pass a brain-extracted copy).
The bundled default was built from nilearn's ICBM 2009a symmetric brain template
(mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz), copyright McConnell Brain Imaging Centre, used under its
permissive licence.

Grid (must match mni_ref_2mm.json): shape 99x117x95, origin (-98,-134,-72) mm, 2 mm isotropic, RAS index order,
C-order bytes (x slowest, z fastest), uint8 scaled so the 99.5th brain percentile maps to 230 (no wraparound).
"""
import json, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

CACHE = Path(__file__).resolve().parents[1] / "fixel_dbs_app" / "cache"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = nib.load(sys.argv[1])
    thr = float(sys.argv[sys.argv.index("--brain-threshold") + 1]) if "--brain-threshold" in sys.argv else 10.0
    meta = json.loads((CACHE / "mni_ref_2mm.json").read_text())
    shape, origin, sp = meta["shape"], np.array(meta["origin"]), np.array(meta["spacing"])
    grid = origin + np.argwhere(np.ones(shape, bool)) * sp
    vox = nib.affines.apply_affine(np.linalg.inv(src.affine), grid).T
    v = map_coordinates(src.get_fdata(dtype=np.float32), vox, order=1).reshape(shape)
    brain = v > thr
    u8 = np.clip(v / np.percentile(v[brain], 99.5) * 230, 0, 255).astype(np.uint8)
    u8.tofile(CACHE / "mni_ref_2mm.bin")
    print(f"wrote {CACHE / 'mni_ref_2mm.bin'}  ({u8.size} bytes, max {u8.max()})")


if __name__ == "__main__":
    main()
