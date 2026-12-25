// Where each method, atlas and dataset in FixelLead comes from. The References view in the title bar and
// the short citations beside the controls both read from this file; bibliographic records are in references_data.js.
import { REFS } from "./references_data.js";

const e = (id, name, refs, note = "", terms = "") => ({ id, name, refs: refs ? refs.split(" ") : [], note, terms });

const APPROX = "The app runs a simplified built-in version when no trained network is loaded. That version is an approximation, not the published model.";

const SECTIONS = [
  {
    id: "fixelead", title: "Developed in FixelLead",
    intro: "Methods written for this app. The papers listed under each one are the published work it builds on.",
    entries: [
      e("gantry", "3D gantry forward-CT orientation with a Bayesian posterior", "mardia1999 huber1964 frisch1933 lovell1963 sitz2017 hellerbach2018 dembek2021 hunsche2024",
        "Models how the marker and segments appear along the scanner axis, then reports an angle with its uncertainty. The directional statistics and robust regression are standard; the forward model and the way the evidence is combined were written here."),
      e("template_ncc", "3D template matching of the orientation marker", "hellerbach2018 dembek2021",
        "Compares the CT around the marker with a rotating marker and streak template."),
      e("diode_v3", "Multi-slice variant of DiODe (labelled DiODe v3)", "hellerbach2018 dembek2021",
        "Extends the DiODe idea over several slices. The DiODe authors have published v1 and v2 only, so v3 is not one of their releases."),
      e("xray", "Orientation from two X-ray views", "reinacher2017",
        "Solves the angle from the marker offset in the AP and lateral views. The cited paper covers orientation from 3D rotational fluoroscopy and is related work, not the source of the formula."),
      e("rigid_search", "Rigid search with partial-volume NMI, jittered sampling and a brain-shift pass", "studholme1999 maes1997 thevenaz2000 hooke1961 powell1964",
        "The similarity measure and pattern search are published. Their combination and the second subcortical pass were written here."),
      e("warp_cal", "Cross-validated warp amplitude", "ashburner2007 vercauteren2009",
        "Scales the nonlinear warp by how well it holds up on samples left out of the fit."),
      e("residual", "Residual registration error estimate", "fitzpatrick1998 studholme1999",
        "The Err value in the engine comparison. It is estimated from image similarity, not measured at landmarks as the target registration error in the cited paper is."),
      e("bench_score", "Engine comparison and recommended pair", "studholme1999",
        "Runs every engine on the loaded scans and ranks the results."),
      e("builtin_cereb", "Built-in cerebellar and deep-brain priors", "faber2022 han2020 tian2024",
        "The tissue channels, five-zone lobule priors and priority masks used when no trained CerebNet, ACAPULCO or uniGradICON network is loaded."),
      e("nudge", "Mini-WarpDrive", "oxenford2024",
        "One Gaussian-weighted shift set by three sliders. It borrows the idea of manual refinement from WarpDrive, which is a separate and fuller tool."),
      e("leadfit_own", "Automatic lead fit on CT and on post-op MRI", "fischler1981 husch2018",
        "Metal or signal-void voxels, a robust line fit and a tip search along the shaft."),
      e("qc_own", "Registration QC measures", "studholme1999 borgefors1988 masoud2023",
        "Edge distance, residual shift and the alignment score in the QC window."),
      e("vta_solver", "Browser field solver for the VTA", "astrom2015 duffley2019 rattay1986",
        "A finite-volume solution of the electric field around the lead, with activating-function thresholds calibrated in the app and a ranking against its own axon model."),
      e("contact_roi", "Contact-to-structure filtering", "", "Shows only the structures that contain a lead contact when an atlas is loaded."),
      e("slice_merge", "Merged 7T slice volume", "", "Combines the subcortical and cerebellar 7T volumes on one 0.8 mm MNI grid."),
      e("demo", "Synthetic demo cases", "", "Computer-generated scans for trying the pipeline. They are not patient data."),
    ],
  },
  {
    id: "registration", title: "Co-registration and normalization",
    intro: "Except for SynthMorph, these engines are reimplemented for the browser. Results can differ from the original software, so name both when you report them.",
    entries: [
      e("rigid_6dof", "Rigid registration by normalized mutual information", "studholme1999 maes1997 mattes2003 thevenaz2000 hooke1961 powell1964",
        "Six parameters, Parzen-window histogram, direct pattern search."),
      e("affine12", "12-parameter affine", "studholme1999 mattes2003 collins1995", "Three stages, focused on the subcortex in the last one."),
      e("ants_syn", "ANTs SyN", "avants2008 avants2011", "Symmetric diffeomorphic registration with local cross-correlation, reimplemented in Rust."),
      e("fireants", "FireANTs", "jena2026 kingma2014", "Riemannian Adam on diffeomorphisms, reimplemented in Rust."),
      e("elastix", "Elastix", "klein2010 klein2009 rueckert1999 robbins1951", "Cubic B-spline deformation with adaptive stochastic gradient descent, reimplemented in Rust."),
      e("synthmorph_builtin", "SynthMorph", "hoffmann2022 hoffmann2024 arsigny2006", "Runs a trained network from an ONNX file labelled v3. The velocity field is averaged over both directions, then integrated."),
      e("synthmorph_custom", "Your own ONNX model", "hoffmann2022 hoffmann2024", "Cite the source of the model you load as well."),
      e("unigradicon", "uniGradICON", "tian2024 tian2023 tian2027", APPROX),
      e("cerebnet", "CerebNet", "faber2022 henschel2020", APPROX),
      e("acapulco", "ACAPULCO", "han2020", APPROX),
      e("diffeo", "Diffeomorphic warps and subcortical refinement", "ashburner2007 arsigny2006 vercauteren2009 thirion1998 benhimane2004",
        "Scaling and squaring of velocity fields, and symmetric Gauss-Newton updates in the demons family."),
      e("neck", "Neck cropping", "jenkinson2012", "Follows the idea of robustfov in FSL. No FSL code is used."),
      e("qc", "Registration QC", "studholme1999 borgefors1988 masoud2023", "Normalized mutual information, chamfer distance between edges, and a layout modelled on Brainchop."),
    ],
  },
  {
    id: "lead", title: "Lead reconstruction",
    intro: "",
    entries: [
      e("leadfit", "Trajectory and tip", "fischler1981 husch2018", "Random sample consensus for the line, then a tip search on the intensity profile in the style of PaCER. This is not the PaCER software."),
      e("warpdrive", "Mini-WarpDrive", "oxenford2024", "A single Gaussian-weighted shift. WarpDrive itself does much more."),
      e("native_view", "Native view and mapping check", "masoud2023 plis2024 fani2026 gibson1998 dice1945",
        "Brain and deep structures are labelled by brainchop (version 1.2.1, MIT license) in the browser. The head surface comes from the MRI and the skull from the CT. Research use only."),
      e("leaddbs", "Lead-DBS", "horn2015 horn2019 neudorfer2023", "The established toolbox for this workflow, and the source of most of the atlas files."),
    ],
  },
  {
    id: "orientation", title: "Lead orientation",
    intro: "",
    entries: [
      e("gantry_forward_rust", "3D gantry forward-CT and Bayes", "mardia1999 huber1964 sitz2017 hellerbach2018 dembek2021", "Developed in FixelLead. The papers cover the directional statistics, the robust regression and earlier CT marker methods."),
      e("template_ncc_rust", "3D template matching", "hellerbach2018 dembek2021", "Developed in FixelLead, building on published CT marker methods."),
      e("diode_v3_rust", "DiODe v3 (multi-slice)", "hellerbach2018 dembek2021", "A FixelLead variant. The DiODe authors have published v1 and v2 only."),
      e("diode_v2", "DiODe v2", "dembek2021 hellerbach2018 sitz2017", "Streak artifact analysis with the marker center of mass, reimplemented here."),
      e("com", "Center of mass", "dembek2021", "The marker center-of-mass step on its own."),
      e("xray_two", "Two X-ray views", "reinacher2017", "Formula written for FixelLead. The cited paper uses 3D rotational fluoroscopy."),
    ],
  },
  {
    id: "vta", title: "Volume of tissue activated",
    intro: "The VTA tab lists what each paper reports about its accuracy.",
    entries: [
      e("vta_efield", "E-field thresholds", "astrom2015", "Thresholds by pulse width and fiber diameter, and the fixed 0.2 V/mm level."),
      e("vta_af", "Activating function", "rattay1986 duffley2019", "Thresholds were calibrated in FixelLead."),
      e("vta_dembek", "Dembek sphere", "dembek2017"),
      e("vta_maedler", "Mädler-Coenen sphere", "maedler2012"),
      e("vta_kuncel", "Kuncel sphere", "kuncel2008"),
      e("vta_axon", "Axon cable model", "schwarz1995 wesselink1999 rydmark1981", "Membrane currents, fiber geometry and node dimensions of the reference model."),
      e("vta_dice", "Overlap score", "dice1945"),
      e("vta_surface", "VTA surface", "gibson1998", "Surface nets."),
    ],
  },
  { id: "atlases", title: "Atlases", intro: "Cite the paper for every atlas you show or report. Most files were taken from the Lead-DBS atlas collection. Terms are listed where they were found; for the others, check with the atlas authors before sharing the files.", entries: [] },
  {
    id: "tracts", title: "Tracts",
    intro: "Fiber filtering works on the FOCUS bundles, plus the tracts of any other atlas you load. Those are cited under Atlases.",
    entries: [
      e("focus_tracts", "FOCUS tract bundles", "friedrich2026", "The 154 bundles shown by default."),
    ],
  },
  {
    id: "templates", title: "Templates and images",
    intro: "",
    entries: [
      e("mni", "MNI ICBM152 template", "fonov2011 fonov2009 collins1995", "The registration target is the ICBM 2009a symmetric template as distributed with nilearn. Atlases from Lead-DBS are in the ICBM 2009b asymmetric space.",
        "Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. Copying is allowed if this notice is kept."),
      e("7t", "7T ex vivo slices", "friedrich2026 edlow2019", "Background for the slice view. The exact source image still has to be confirmed; see the last section."),
    ],
  },
  {
    id: "software", title: "Software",
    intro: "Libraries the app loads, and tools used to prepare its data.",
    entries: [
      e("three", "three.js 0.170.0", "", "3D display. threejs.org", "MIT"),
      e("ort", "ONNX Runtime Web 1.21.0", "", "Runs the neural network. onnxruntime.ai", "MIT"),
      e("jspdf", "jsPDF 2.5.2", "", "PDF reports. github.com/parallax/jsPDF", "MIT"),
      e("jszip", "JSZip 3.10.1", "", "Report bundle. stuk.github.io/jszip", "MIT or GPL-3.0"),
      e("anywidget", "anywidget and marimo", "", "Notebook version of the app. anywidget.dev and marimo.io", "anywidget: MIT"),
      e("fonts", "IBM Plex", "", "Text and figures in the interface and the reports. github.com/IBM/plex", "SIL Open Font License 1.1"),
      e("display_font", "FixelLead Display", "", "Headings. Drawn for FixelLead and shared with FixelFellow. The logo uses letters from Outfit (SIL Open Font License 1.1)."),
      e("py", "NumPy, SciPy and scikit-image", "harris2020 virtanen2020 vanderwalt2014", "Used to build the atlas meshes."),
      e("nilearn", "nilearn", "abraham2014", "Supplied the MNI template file."),
      e("nibabel", "NiBabel and h5py", "", "Reading atlas files. nipy.org/nibabel and h5py.org"),
      e("mc", "Marching cubes", "lorensen1987", "Surface extraction for the atlas meshes."),
    ],
  },
  {
    id: "open", title: "Source not confirmed",
    intro: "Items in the app whose origin could not be traced to a publication.",
    entries: [
      e("o_vim", "VIM View Atlas", "", "No publication was found for the atlas as a whole. The papers behind its layers are listed under Atlases."),
      e("o_yeo", "Thalamic Functional Networks (Yeo 2010)", "yeo2011", "The Lead-DBS atlas page describes the thalamus map as unpublished. The cortical paper is cited in its place."),
      e("o_treu", "Hyperdirect Pathway Atlas (Treu 2020)", "treu2020", "Matched by author, year and topic only."),
      e("o_7t", "7T slice volumes", "edlow2019", "The files do not record which scan they came from. This paper is the likely origin of the ex vivo image."),
      e("o_shell", "Brain shell surface", "", "No source is recorded for this mesh."),
      e("o_sm", "SynthMorph ONNX file", "hoffmann2022 hoffmann2024", "The file does not record which published weights it was exported from."),
      e("o_leads", "Lead dimensions", "", "Diameters, contact spacing and marker distances have no source in the app. Check them against the manufacturer manuals."),
      e("o_presets", "Preset target coordinates", "", "No source is recorded for the clinical presets."),
      e("o_ataxia", "Ataxia connectome tract file", "", "Stored with the app but not loaded by it. Sixteen of its tracts have no recorded source."),
    ],
  },
];

const PD25 = "The atlas site asks users to cite these papers. CC BY-NC-SA 3.0: non-commercial, share alike.";
const HCP_ACK = "Publications must also carry the acknowledgment of the Human Connectome Project, WU-Minn Consortium.";
const DISTAL = ["ewert2018 chakravarty2006", "Built partly from the histological atlas of the second paper."];
const PALLIDAL = ["dasilva2017"];

// slug: [references, note, terms]
const ATLASES = {
  focus_2026: ["friedrich2026 friedrich2026pre", "The default atlas. The second record is the preprint.", "Article: CC BY 4.0"],
  suit_lobules: ["diedrichsen2006 diedrichsen2009", "The SUIT site asks for both papers.", "CC BY"],
  nettekoven_2024: ["nettekoven2024", "", "CC BY"],
  mdtb_10: ["king2019", "", "CC BY"],
  buckner_7: ["buckner2011 yeo2011", "", "CC BY"],
  ahead_atlas_alkemade_2020: ["alkemade2020 bazin2020", "The second paper describes the parcellation method."],
  aicha_nuclei_joliot_2015: ["joliot2015"],
  atag_linear_keuken_2014: ["keuken2014"],
  atag_nonlinear_keuken_2014: ["keuken2014"],
  atag_stn_forstmann_2012_keuken_2013: ["forstmann2012 keuken2013"],
  allen_brain_atlas_ding_2020: ["ding2016 allen2020", "The 3D dataset is cited together with the paper.", "CC BY 4.0, citation required"],
  alzheimer_response_network_rios_2022: ["rios2022"],
  atlas_of_the_basal_ganglia_and_thalamus_he_2020: ["he2020 keuken2014 krauth2010", "Built on the ATAG and Morel atlases."],
  atlas_of_the_human_hypothalamus_neudorfer_german: ["neudorfer2020"],
  bghat_prodoehl_2008: ["prodoehl2008"],
  brainstem_connectome_meola_2016: ["meola2016a meola2016b"],
  brainstem_connectome_atlas_tang_2017_imported_fr: ["tang2018"],
  cit168_reinf_learn_pauli_2017_imported_from_cit1: ["pauli2018", "", "CC BY 4.0"],
  cerebellar_functional_networks_buckner_2011: ["buckner2011 yeo2011"],
  cluster_headache_atlas_nowacki_2020: ["nowacki2019"],
  cobralab_merged_atlas_chakravarty_2013: ["chakravarty2013 pipitone2014 entis2012 winterburn2013 tullo2018 amaral2018", "A merged atlas; each paper covers one of its parts.", "CC BY-NC-SA 4.0: non-commercial, share alike"],
  cognitive_decline_network_atlas_reich_2022: ["reich2022"],
  cortical_functional_networks_yeo_2011: ["yeo2011"],
  dbs_tractography_atlas_middlebrooks_2020: ["middlebrooks2020"],
  dbs_targets_horn_2017: ["horn2017mni"],
  distal_ewert_2017: DISTAL,
  distal_medium_ewert_2017: DISTAL,
  distal_minimal_ewert_2017: DISTAL,
  distal_nano_ewert_2017: DISTAL,
  dystonia_response_tract_atlas_horn_2022: ["horn2022 petersen2019", "Uses the pathway atlas of the second paper."],
  electrophysiological_atlas_of_gpi_activity_neuma: ["neumann2017"],
  electrophysiological_atlas_of_stn_activity_horn_: ["horn2017stn"],
  essential_tremor_hypointensity_neudorfer_2022: ["neudorfer2022"],
  essential_tremor_lesion_network_atlas_joutsa_201: ["joutsa2018"],
  essential_tremor_probabilistic_mapping_nowacki_2: ["nowacki2022"],
  fus_for_et_atlas_chua_2025: ["chua2025"],
  fornix_fmrib_fa_template_brown_2017: ["brown2017"],
  functional_connectivity_atlas_7_networks_yeo_201: ["yeo2011 choi2012 buckner2011", "Cortex, striatum and cerebellum are covered by one paper each."],
  harvard_aan_atlas_edlow_2012: ["edlow2012"],
  harvard_aan_atlas_v2_edlow_2023: ["edlow2024"],
  human_dysfunctome_atlas_hollunder_2024: ["hollunder2024"],
  human_motor_thalamus_ilinsky_2017: ["ilinsky2018"],
  hybrapd_atlas_yu_2021: ["yu2021"],
  hyperdirect_pathway_atlas_treu_2020: ["treu2020", "Matched by author, year and topic only; please confirm."],
  levinson_bari_limbic_brainstem_atlas_levinson_20: ["levinson2023 levinson2024", "The second record is a published correction."],
  mni_pd25_histology_xiao_2017_imported_from_pd25_: ["xiao2017 xiao2015 xiao2012 chakravarty2006", "", PD25],
  mni_pd25_subcortical_xiao_2017: ["xiao2017 xiao2015 xiao2012", "", PD25],
  melbourne_subcortex_atlas_tian_2020: ["tian2020", "", "Free to use; publications must cite the paper"],
  morel_atlas_jakab_2008: ["jakab2012 krauth2010 morel2007 morel1997", "", "CC BY-NC-SA 4.0: non-commercial, share alike"],
  nigral_organization_atlas_zhang_2017: ["zhang2017"],
  nucleus_accumbens_subregion_atlas_cartmell_2019: ["cartmell2019"],
  ocd_response_tract_atlas_li_2020: ["li2020 li2021ocd baldermann2021 baldermann2019"],
  oxford_thalamic_connectivity_atlas_behrens_2003: ["behrens2003"],
  pd_depression_network_irmen_2020: ["irmen2020"],
  ppn_snijders_2016: ["snijders2016", "A reported coordinate, not a segmentation."],
  ppn_atlas_alho_2017: ["alho2017"],
  pallidal_dyskinesia_atlas_tsuboi_2020: ["tsuboi2021"],
  pallidal_parcellation_atlas_data_driven_moreira_: PALLIDAL,
  pallidal_parcellation_atlas_hypothesis_driven_mo: PALLIDAL,
  probabilistic_thalamus_atlas_iglesias_2018: ["iglesias2018"],
  stn_sweetspots_dembek_2019: ["dembek2019", "", "CC BY 4.0"],
  stn_subdivisions_accolla_2014: ["accolla2014"],
  striatal_functional_networks_choi_2012: ["choi2012"],
  subcortical_default_mode_network_functional_atla: ["li2021dmn"],
  subcortical_white_matter_pathways_avecillas_2019: ["avecillas2019 avecillas2021"],
  thomas_atlas_saranathan_2021: ["saranathan2021 su2019"],
  tor_psm_elias_2020: ["elias2021"],
  tor_signpd_boutet_2021: ["boutet2021"],
  twh_thalamotomy_sweetspot_boutet_2018: ["boutet2018"],
  thalamic_connectivity_atlas_horn_2016: ["horn2016"],
  thalamic_dbs_connectivity_atlas_akram_2018: ["akram2018"],
  thalamic_functional_atlas_kumar_2017: ["kumar2017 vanoort2018"],
  thalamic_functional_networks_yeo_2010: ["yeo2011", "The thalamus map itself is unpublished according to the Lead-DBS atlas page."],
  ultra_high_field_atlas_for_dbs_planning_wang_201: ["wang2016"],
  vim_view_atlas: ["ilinsky2018 morel2007 dembek2020 neudorfer2022 nowacki2022", "No publication was found for the atlas itself. These papers match the names of its layers."],
  zhang_thalamic_atlas_zhang_2008: ["zhang2008"],
  zona_incerta_atlas_lau_2020: ["lau2020"],
  hcp1065_tracts_yeh_2022: ["yeh2022 yeh2018 vanessen2013", `Average of 1065 HCP subjects, thinned to 40 streamlines per bundle. The second paper describes the earlier version. ${HCP_ACK}`, "CC BY-SA 4.0: share alike, so the converted files keep this license"],
  linc_subcortical_pathways_maffei_2026: ["maffei2026 gong2026", "One ex vivo right hemisphere at 400 μm; the left side is its mirror image. Preprints, not yet peer reviewed. Thinned to 40 streamlines per bundle. The bundles the authors selected by stimulation hotspot are left out.", "CC BY 4.0, data from DANDI dandiset 001278"],
  deep_white_matter_chauvel_2022: ["chauvel2022 vanessen2013", "Built from 39 HCP subjects, thinned to 40 streamlines per bundle. No separate paper is named by the dataset.", "CC BY 4.0"],
  enigma_symmetric_tracts_bagari_2026: ["bagari2026 yeh2022 garyfallidis2012", "Made from HCP1065 by mirroring the bundles, so it is not independent of it. Full version, thinned to 40 streamlines per bundle.", "CC BY 4.0; its source HCP1065 is CC BY-SA 4.0"],
  org_fiber_clustering_zhang_2018: ["zhang2018 zhang2019org vanessen2013", "Tracts from 100 HCP subjects, thinned to 40 streamlines per bundle and moved from the atlas space to MNI with an affine fit made for FixelLead. Expect errors of a few millimeters.", "CC BY 4.0"],
};

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const url = (r) => (r.doi ? `https://doi.org/${encodeURI(r.doi).replace(/</g, "%3C").replace(/>/g, "%3E").replace(/;/g, "%3B")}` : "https://atlas.brain-map.org");
const surname = (r) => (r.a.startsWith("Allen Institute") ? "Allen Institute" : r.a.split(", ")[0].replace(/ \S+$/, ""));
const SUFFIX = { friedrich2026pre: " (preprint)", zhang2019org: " (dataset)", levinson2024: " (correction)", meola2016a: "a", meola2016b: "b" };
const shortName = (key) => `${surname(REFS[key])} ${REFS[key].y}${SUFFIX[key] || ""}`;

const ENTRY = new Map(SECTIONS.flatMap((s) => s.entries.map((x) => [x.id, x])));

/** Short linked citations such as "Avants 2008", for use beside a control. */
export function citeLinks(keys) {
  return `<span class="fdbs-cites">${keys.map((k) => `<a href="${url(REFS[k])}" target="_blank" rel="noopener" title="${esc(REFS[k].t)}">${esc(shortName(k))}</a>`).join("")}</span>`;
}

export const atlasRefs = (slug) => (ATLASES[slug]?.[0] || "").split(" ").filter(Boolean);

export const atlasEntry = (slug, name) => e(slug, name, ...(ATLASES[slug] || []));

/** A "Sources" card in the style of the VTA tab. `items` are entry ids or entries; `section` is what the button opens. */
export function sourcesCard(items, section, onOpen) {
  const card = document.createElement("div");
  card.className = "fdbs-card";
  card.innerHTML = `
    <div class="fdbs-card-title"><span>Sources</span><button class="fdbs-btn fdbs-btn-sm" data-open-refs>All references</button></div>
    ${items.map((x) => (typeof x === "string" ? ENTRY.get(x) : x)).filter(Boolean).map((x) => `
      <div class="fdbs-vta-src"><div><span>${esc(x.name)}</span>${citeLinks(x.refs)}</div>${x.note ? `<div class="fdbs-note">${esc(x.note)}</div>` : ""}</div>`).join("")}`;
  card.querySelector("[data-open-refs]").addEventListener("click", () => onOpen(section));
  return card;
}

const locator = (r) => [r.v, r.p].filter(Boolean).join(":");

function plainCitation(key) {
  const r = REFS[key], a = r.a.split(", ");
  const who = a.length > 6 ? `${a.slice(0, 6).join(", ")}, et al.` : `${r.a}.`;
  const where = `${r.j}. ${r.y}${locator(r) ? `;${locator(r)}` : ""}.`;
  return { who, title: `${r.t}${/[?!]$/.test(r.t) ? "" : "."}`, where };
}

/** A paper as the reports print it, or null for an unknown key. */
export const citation = (key) => (REFS[key] ? { ...plainCitation(key), doi: REFS[key].doi || "", link: url(REFS[key]) } : null);

/** An entry of the References view by its id, and every entry of a section. */
export const refEntry = (id) => ENTRY.get(id) || null;
export const sectionEntries = (id) => SECTIONS.find((s) => s.id === id)?.entries || [];

const BOOKS = new Set(["morel2007", "mardia1999"]);
const PROCEEDINGS = new Set(["tian2023", "tian2024", "arsigny2006", "gibson1998", "lorensen1987", "benhimane2004", "wang2016"]);
const MISC = new Set(["kingma2014", "allen2020", "friedrich2026pre", "maffei2026", "gong2026", "bagari2026", "chauvel2022", "zhang2019org"]);

export function toBibtex(keys) {
  const tex = (s) => String(s).replace(/([&%#_])/g, "\\$1");
  return keys.map((key) => {
    const r = REFS[key];
    const type = BOOKS.has(key) ? "book" : PROCEEDINGS.has(key) ? "inproceedings" : MISC.has(key) ? "misc" : "article";
    const author = key === "allen2020" ? `{${r.a}}` : r.a.split(", ").map((n) => {
      const cut = n.lastIndexOf(" ");
      return cut < 0 ? n : `${n.slice(0, cut)}, ${[...n.slice(cut + 1)].join(". ")}.`;
    }).join(" and ");
    const where = { book: "publisher", inproceedings: "booktitle", misc: "howpublished", article: "journal" }[type];
    const rows = [["author", tex(author)], ["title", `{${tex(r.t)}}`], [where, tex(r.j)], ["year", r.y], ["volume", r.v], ["pages", r.p?.replace(/(\d)-(\d)/, "$1--$2")], ["doi", r.doi]];
    return `@${type}{${key},\n${rows.filter(([, v]) => v).map(([k, v]) => `  ${k} = {${v}}`).join(",\n")}\n}`;
  }).join("\n\n");
}

/** Every section with the atlas list filled in from the catalog, grouped as in the Atlas tab. */
function buildSections(catalog) {
  return SECTIONS.map((s) => {
    if (s.id !== "atlases") return { ...s, groups: [{ title: "", entries: s.entries }] };
    const groups = new Map();
    const list = catalog.length ? catalog : Object.keys(ATLASES).map((slug) => ({ slug, name: slug.replace(/_/g, " "), category: "" }));
    for (const a of list) {
      const [refs = "", note = "No reference is recorded for this atlas.", terms = ""] = ATLASES[a.slug] || [];
      if (!groups.has(a.category)) groups.set(a.category, []);
      groups.get(a.category).push(e(a.slug, a.name, refs, refs ? (ATLASES[a.slug][1] || "") : note, terms));
    }
    return { ...s, groups: [...groups].map(([title, entries]) => ({ title, entries })) };
  });
}

export function createReferencesView({ root, getCatalog }) {
  const modal = document.createElement("div");
  modal.className = "qc-modal hidden";
  modal.innerHTML = `
    <div class="qc-shell fdbs-refs" role="dialog" aria-modal="true" aria-labelledby="fdbs-refs-title">
      <div class="qc-topbar">
        <div class="qc-brand-title" id="fdbs-refs-title">References</div>
        <input type="search" class="fdbs-search" id="fdbs-refs-q" placeholder="Search author, title, method or atlas" aria-label="Search references"/>
        <div class="qc-top-actions">
          <button class="qc-btn" id="fdbs-refs-txt" title="Copy the papers shown below as plain text">Copy list</button>
          <button class="qc-btn" id="fdbs-refs-bib" title="Copy the papers shown below as BibTeX">Copy BibTeX</button>
          <button class="qc-btn qc-btn-close" id="fdbs-refs-close" title="Close references (Esc)"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>Close</button>
        </div>
      </div>
      <div class="fdbs-refs-main">
        <nav class="fdbs-refs-nav" aria-label="Sections"></nav>
        <div class="fdbs-refs-body" tabindex="0"></div>
      </div>
      <div class="qc-footer"><span id="fdbs-refs-count" role="status"></span></div>
    </div>`;
  root.appendChild(modal);
  const $ = (s) => modal.querySelector(s);
  const body = $(".fdbs-refs-body"), nav = $(".fdbs-refs-nav"), search = $("#fdbs-refs-q");
  let shown = [], returnFocus = null;

  const entryHtml = (x) => `
    <div class="fdbs-ref">
      <div class="fdbs-ref-name">${esc(x.name)}</div>
      ${x.note ? `<div class="fdbs-note">${esc(x.note)}</div>` : ""}
      ${x.refs.length ? `<ul>${x.refs.map((k) => {
        const c = plainCitation(k);
        return `<li>${esc(c.who)} ${esc(c.title)} <i>${esc(REFS[k].j)}</i>. ${esc(c.where.slice(REFS[k].j.length + 2))} <a href="${url(REFS[k])}" target="_blank" rel="noopener">${REFS[k].doi ? `doi:${esc(REFS[k].doi)}` : "atlas.brain-map.org"}</a></li>`;
      }).join("")}</ul>` : ""}
      ${x.terms ? `<div class="fdbs-note">Terms: ${esc(x.terms)}</div>` : ""}
    </div>`;

  const matches = (x, words) => {
    if (!words.length) return true;
    const hay = [x.name, x.note, x.terms, ...x.refs.map((k) => `${REFS[k].a} ${REFS[k].t} ${REFS[k].j} ${REFS[k].y} ${REFS[k].doi || ""}`)].join(" ").toLowerCase();
    return words.every((w) => hay.includes(w));
  };

  function render() {
    const words = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const sections = buildSections(getCatalog())
      .map((s) => ({ ...s, groups: s.groups.map((g) => ({ ...g, entries: g.entries.filter((x) => matches(x, words)) })).filter((g) => g.entries.length) }))
      .filter((s) => s.groups.length);
    const entries = sections.flatMap((s) => s.groups.flatMap((g) => g.entries));
    shown = [...new Set(entries.flatMap((x) => x.refs))];
    nav.innerHTML = sections.map((s) => `<button data-sec="${s.id}"><span>${s.title}</span><span class="fdbs-math">${s.groups.reduce((n, g) => n + g.entries.length, 0)}</span></button>`).join("");
    body.innerHTML = sections.map((s) => `
      <section data-sec="${s.id}">
        <h2>${s.title}</h2>
        ${s.intro ? `<p>${s.intro}</p>` : ""}
        ${s.groups.map((g) => `${g.title ? `<h3>${esc(g.title)}</h3>` : ""}${g.entries.map(entryHtml).join("")}`).join("")}
      </section>`).join("") || `<p>Nothing matches this search.</p>`;
    $("#fdbs-refs-count").textContent = `${shown.length} papers and datasets${words.length ? " match" : ""}`;
    markCurrent();
  }

  function markCurrent() {
    const top = body.getBoundingClientRect().top + 24;
    const secs = [...body.querySelectorAll("section")];
    const atEnd = body.scrollTop > 0 && body.scrollTop + body.clientHeight >= body.scrollHeight - 2;
    const cur = atEnd ? secs.at(-1) : secs.filter((s) => s.getBoundingClientRect().top <= top).at(-1) || secs[0];
    nav.querySelectorAll("button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.sec === cur?.dataset.sec)));
    const on = nav.querySelector('[aria-current="true"]');
    if (on && nav.scrollWidth > nav.clientWidth) nav.scrollLeft = on.offsetLeft - nav.offsetLeft - 8;
  }

  const goTo = (id) => {
    const s = body.querySelector(`section[data-sec="${id}"]`);
    if (s) body.scrollTop += s.getBoundingClientRect().top - body.getBoundingClientRect().top;
    markCurrent();
  };

  function open(section) {
    returnFocus = document.activeElement;
    search.value = "";
    modal.classList.remove("hidden");
    render();
    body.scrollTop = 0;
    if (section) goTo(section);
    search.focus();
  }
  function close() {
    modal.classList.add("hidden");
    if (returnFocus?.isConnected) returnFocus.focus();
  }

  const copy = async (btn, text) => {
    const label = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
    } catch {
      btn.textContent = "Copy failed";
    }
    btn.disabled = true;
    setTimeout(() => { btn.textContent = label; btn.disabled = false; }, 1400);
  };

  search.addEventListener("input", () => { render(); body.scrollTop = 0; markCurrent(); });
  body.addEventListener("scroll", markCurrent, { passive: true });
  nav.addEventListener("click", (ev) => { const b = ev.target.closest("button"); if (b) goTo(b.dataset.sec); });
  $("#fdbs-refs-close").addEventListener("click", close);
  $("#fdbs-refs-bib").addEventListener("click", (ev) => copy(ev.currentTarget, toBibtex(shown)));
  $("#fdbs-refs-txt").addEventListener("click", (ev) => copy(ev.currentTarget, shown.map((k) => {
    const c = plainCitation(k);
    return `${c.who} ${c.title} ${c.where}${REFS[k].doi ? ` https://doi.org/${REFS[k].doi}` : ""}`;
  }).join("\n")));
  modal.addEventListener("pointerdown", (ev) => { if (ev.target === modal) close(); });
  modal.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { ev.stopPropagation(); close(); }
    if (ev.key !== "Tab") return;
    const f = [...modal.querySelectorAll("input, button:not(:disabled), a[href], [tabindex='0']")];
    const edge = ev.shiftKey ? f[0] : f.at(-1);
    if (document.activeElement === edge) { ev.preventDefault(); (ev.shiftKey ? f.at(-1) : f[0]).focus(); }
  });

  return { open, close };
}

export const _internals = { SECTIONS, ATLASES, REFS };
