<div align="center">

# FixelLead

### *All-in-One 82-Atlas DBS Localization, Directional Orientation & Connectomics Studio*

[![Default Atlas](https://img.shields.io/badge/Default-FOCUS_100_μm_Atlas-0021A5?style=for-the-badge)](https://doi.org/10.1016/j.neuron.2026.11.003)
[![Library](https://img.shields.io/badge/82_MNI152_Atlases-On--Demand_Lazy_Load-FA4616?style=for-the-badge)](#universal-82-atlas-library)
[![SynthMorph](https://img.shields.io/badge/Built--in_SynthMorph_v3-in_browser-0d9488?style=for-the-badge)](#end-to-end-client-side-pipeline)
[![marimo](https://img.shields.io/badge/marimo-anywidget-1e293b?style=for-the-badge)](fixel_dbs_notebook.py)

*Default: 100 μm FOCUS Human Subcortex Atlas (Friedrich et al., Neuron 2027) · Universal Lazy-Loaded Library of 82 MNI152 Atlases (Lead-DBS + SUIT + Nettekoven 2024 + MDTB + Buckner) · 100% Client-Side, Zero PHI Upload*

</div>

---

## Universal 82-Atlas Library (On-Demand Lazy Loading)

**FixelLead** boots instantly with the **100 μm FOCUS Atlas** (164 nuclei + 154 connectome tracts + 7T ex vivo MRI) as its default atlas, and lets you lazy-load and simultaneously overlay **any of 82 MNI152 atlases** in **Controls → Atlas**:

- **Subcortex & Basal Ganglia:** FOCUS 100 μm *(Default)*, DISTAL (Full / Medium / Minimal / Nano), CIT168, AHEAD, Melbourne Subcortex (Tian 2020), HybraPD, MNI PD25 (Histology & Subcortical), ATAG, Zona Incerta (Lau 2020), BGHAT, Pallidal Parcellations, STN Subdivisions.
- **Thalamus:** THOMAS (Saranathan 2021), Human Motor Thalamus (Ilinsky 2017), Morel (Jakab 2008), Probabilistic Thalamus (Iglesias 2018), Oxford/Behrens, Akram, Kumar, Yeo Thalamic, Zhang, VIM View.
- **Cerebellum & Ataxia:** SUIT Anatomical Lobules (Diedrichsen 2009), Nettekoven 2024 Hierarchical Functional (32 territories), MDTB 10 Task Domains (King 2019), Buckner 7 & 24 Functional Networks.
- **Brainstem & Arousal:** Harvard AAN V1 & V2 (Edlow 2012/2023), PPN (Snijders 2016, Alho 2017), Levinson-Bari Limbic Brainstem, Brainstem Connectome (Meola 2016, Tang 2017).
- **Sweetspots, Dysfunctome & Response Networks:** STN Sweetspots (Dembek 2019), Dystonia Response Tracts (Horn 2022), OCD Response Tracts (Li 2020), Human Dysfunctome (Hollunder 2024), Essential Tremor Mapping (Nowacki 2022, Neudorfer 2022, Joutsa 2018, Chua FUS 2025), Cluster Headache (Nowacki 2020), Alzheimer Response (Rios 2022), PD Depression (Irmen 2020), Cognitive Decline (Reich 2022), TOR-PSM (Elias 2020), TOR-signPD / TWH (Boutet 2018/2021), Electrophysiological STN/GPi Atlases.
- **Cortex, Limbic & Connectomes:** Allen Brain Atlas (Ding 2020), Yeo 7/17 Cortical Networks, AICHA, Hypothalamus (Neudorfer 2020), Nucleus Accumbens (Cartmell 2019), CoBrALab, DBS Tractography Atlas (Middlebrooks 2020), Hyperdirect Pathway (Treu 2020), Subcortical WM Pathways (Avecillas 2019), Fornix (Brown 2017), HCP1065 Tracts (Yeh 2022), LINC Subcortical Pathways (Maffei 2026), ORG Fiber Clusters (Zhang 2018), ENIGMA Symmetric Tracts (Ba Gari 2026), Deep White Matter (Chauvel 2022).

---

## End-to-End Client-Side Pipeline

1. **Native NIfTI-1 (`.nii` / `.nii.gz`) Loader** + 1-Click Post-op CT & Post-op MRI Demos.
2. **6-DOF Rigid Co-Registration** (CT/MRI → Pre-op MRI) + **Built-in SynthMorph v3 FP16** (`fixel_dbs_app/models/synthmorph_fp16.onnx`, 50.7 MB) or Fast 12-DOF Subcortical Normalization.
3. **Mini-WarpDrive** local Gaussian refinement + **Automatic 3D DBS Lead Fit** (CT HU & Post-op MRI dark void).
4. **Directional Lead Orientation (`Orient` tab):** CT DiODe v2 (Streak FFT + COM), CT COM, Dual-Plane X-Ray/Fluoro (AP + Lateral), and Manual, with live perpendicular CT marker slice, 72-bin polar radar, and 3D gold C-marker band.
5. **Reports:** the Reports window writes one report for each analysis that was run, with its figures, tables, limits and references. Save one report as PDF, all of them as one PDF, or a bundle with every PDF, every figure (SVG and 300 dpi PNG), every table (CSV) and the citations (BibTeX and text). Scan file names are left out unless you ask for them.
6. **Other exports:** Atlas SVG, scene PNG, QC SVG, CSV and JSON.

---
