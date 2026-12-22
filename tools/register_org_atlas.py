"""Affine from the ORG atlas space (100HCP-population-mean-T1.nii.gz, RAS mm) to the app's MNI reference.

  python tools/register_org_atlas.py 100HCP-population-mean-T1.nii.gz org_to_mni.txt

Maximises the intensity correlation with cache/mni_ref_2mm. The result is used by
compile_tract_atlases.py --org-affine.
"""
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize

C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixel_dbs_app", "cache", "")
ref = json.load(open(C + "mni_ref_2mm.json"))
V = np.fromfile(C + "mni_ref_2mm.bin", "u1").reshape(ref["shape"]).astype(float)
O = np.array(ref["origin"])
im = nib.load(sys.argv[1])
M = nd.gaussian_filter(im.get_fdata(dtype=np.float32), 1.2)
iA = np.linalg.inv(im.affine)
Vs = nd.gaussian_filter(V, 0.6)
g = np.argwhere(V > 25)[::7]
P = np.c_[g * 2 + O, np.ones(len(g))].T
f = Vs[tuple(g.T)]


def mat(p):  # MNI -> ORG
    A = np.eye(4)
    A[:3, :3] += np.array(p[3:]).reshape(3, 3) / 100
    A[:3, 3] = p[:3]
    return A


def cost(p):
    return -np.corrcoef(nd.map_coordinates(M, (iA @ mat(p) @ P)[:3], order=1), f)[0, 1]


p = np.zeros(12)
print(f"r before {-cost(p):.4f}")
for _ in range(3):
    p = minimize(cost, p, method="Powell", options=dict(maxiter=6, xtol=1e-2, ftol=1e-5)).x
print(f"r after {-cost(p):.4f}")
A = np.linalg.inv(mat(p))
np.savetxt(sys.argv[2], A)
print(A.round(4))
