# Indoor RGB-D scene datasets with seating, for testing sittability-model generalization

Research date: 2026-12-04. Budget-limited session (about 15 web calls). Facts marked **[verified]**
were read from the cited page in this session. Facts marked **[prior, not re-verified]** come
from well-known papers/official pages cited by URL but were not fetched again this session; check
them before relying on exact numbers. Any number without a marker should be treated as
[prior, not re-verified].

Target domain for comparison: Glide forward camera, 640x360 color + registered depth, ~1 m height,
forward and slightly down, moving through university hallways, lobbies, classrooms; labels are
whole-object seat masks (chair, bench, sofa, stool, wheelchair).

---

## Q1. Which datasets have ready-made 2D per-frame instance/semantic masks including chair/sofa/bench/stool?

### Takeaway
Ready-made per-frame 2D masks with seating classes exist for SUN RGB-D / NYU Depth v2 (NYU40
`chair`, `sofa`), ScanNet (per-frame `label`/`instance` PNGs; raw labels map to ScanNet200
`chair`, `couch`, `armchair`, `office chair`, `sofa chair`, `folded chair`, `bench`, `stool`,
`ottoman`, `seat`), Hypersim (per-pixel NYU40 + instance IDs), Stanford 2D-3D-S (per-pixel
instance semantics, 13 classes incl. `chair`, `sofa`), and JRDB-PanoTrack (panoptic masks with a
merged `chair/sofa` class, robot-mounted). ScanNet++, Matterport3D, HM3D-Sem, Replica, 3RScan,
MultiScan, SceneNN label 3D meshes, so 2D masks must be rendered by projecting the labeled mesh
with the provided poses (straightforward but needs a renderer, and has mesh-hole/occlusion
artifacts). ARKitScenes has only 3D oriented boxes (no masks). TUM RGB-D has no semantic labels.

### Cited Findings

**ScanNet (v2)**
- Release includes per-frame `*_2d-label.zip`, `*_2d-instance.zip`, `*_2d-label-filt.zip` (and
  instance-filt); label images are 16-bit PNGs using IDs from `scannetv2-labels.combined.tsv`; the
  smaller `scannet_frames_25k` subset uses 8-bit NYU40 IDs **[verified]** —
  [ScanNet benchmark docs](https://kaldir.vc.in.tum.de/scannet_benchmark/documentation)
- ScanNet200 seating classes: `chair`, `couch`, `armchair`, `office chair`, `sofa chair`,
  `folded chair`, `bench`, `stool`, `ottoman`, `seat`; the 20-class benchmark has `chair` and
  `sofa`; no `wheelchair` class **[verified]** —
  [scannet200_constants.py](https://raw.githubusercontent.com/ScanNet/ScanNet/master/BenchmarkScripts/ScanNet200/scannet200_constants.py)
- 1,513 scans of 707 spaces, ~2.5M RGB-D frames, Structure Sensor on iPad, depth 640x480, color
  1296x968 **[prior, not re-verified]** — [ScanNet paper, arXiv 1702.04828](https://arxiv.org/abs/1702.04828)
- Access: agree to ScanNet Terms of Use and email the signed agreement to the ScanNet group
  **[verified]** — [ScanNet benchmark docs](https://kaldir.vc.in.tum.de/scannet_benchmark/documentation);
  ToU is non-commercial research/education **[prior]** —
  [ScanNet GitHub](https://github.com/ScanNet/ScanNet)
- Full release ~1.2-1.3 TB; `scannet_frames_25k` (~25k subsampled frames with 2D labels) is a few
  GB and is the practical 2D test subset **[prior, not re-verified]** —
  [ScanNet GitHub](https://github.com/ScanNet/ScanNet)

**SUN RGB-D (includes NYU Depth v2, B3DO, SUN3D)**
- ~10,335 RGB-D images; 146,617 2D polygons; 58,657 3D boxes with orientations; room layouts and
  scene categories; aggregates NYU Depth v2, Berkeley B3DO and SUN3D; users must cite SUN RGB-D
  and source datasets; license not stated on page **[verified]** —
  [SUN RGB-D site](https://rgbd.cs.princeton.edu/)
- Four sensors: Kinect v1, Kinect v2, Intel RealSense, Asus Xtion **[prior, not re-verified;
  page did not name them]** — [SUN RGB-D paper (CVPR 2015)](https://rgbd.cs.princeton.edu/paper.pdf)
- Common benchmark: 37-class 2D semantic segmentation (incl. `chair`, `sofa`) and 10-class 3D
  detection (incl. `chair`, `sofa`, `bed`, `table`, ...) **[prior]** —
  [SUN RGB-D site](https://rgbd.cs.princeton.edu/)

**NYU Depth v2**
- 1,449 densely labeled Kinect v1 frames (640x480) from 464 scenes in 3 US cities, plus ~407k
  unlabeled frames; NYU40 mapping includes `chair` (5) and `sofa` (6); no bench/stool in NYU40
  (stools fall under `chair` or `otherfurniture`) **[prior, not re-verified]** —
  [NYU Depth v2 page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

**Hypersim (Apple, synthetic)**
- 461 scenes; 77,400 images (74,619 public after removing people/logos); per-pixel NYU40
  semantic labels, semantic instance IDs, 9-DOF 3D boxes; `depth_meters` is Euclidean distance to
  the optical center (not planar z); CC BY-SA 3.0; ~1.9 TB in ZIPs of 1-20 GB; scenes from
  Evermotion Archinteriors **[verified]** — [ml-hypersim GitHub](https://github.com/apple/ml-hypersim)
- Images are 1024x768 **[prior, not re-verified]** — [Hypersim paper arXiv 2011.02523](https://arxiv.org/abs/2011.02523)

**Stanford 2D-3D-S**
- 6 areas from 3 buildings, >6,000 m^2, >70,000 RGB images; per-pixel instance-level semantic
  images in `/semantic` (use this, not `semantic_pretty`) with pose JSON per image; panoramas in
  `/pano`; access via Google Form + license agreement; ~766 GB with global_xyz, ~110 GB without
  **[verified]** — [2D-3D-Semantics GitHub](https://github.com/alexsax/2D-3D-Semantics)
- 13 classes: ceiling, floor, wall, beam, column, window, door, table, chair, sofa, bookcase,
  board, clutter; buildings are Stanford academic/office buildings **[prior, not re-verified]** —
  [2D-3D-S paper arXiv 1702.01105](https://arxiv.org/abs/1702.01105)

**JRDB / JRDB-PanoTrack (robot, not RGB-D in the Kinect sense)**
- 428,000 panoptic masks, 27,000 mask tracklets, 60,000 annotated frames; CC BY-NC-SA 3.0; free
  account registration required **[verified]** — [JRDB site](https://jrdb.erc.monash.edu/)
- 71 classes (60 thing, 11 stuff); class 2 is the merged `chair/sofa`; indoor and outdoor crowded
  scenes; some regions multi-labeled (e.g. behind glass) **[verified via search snippet]** —
  [JRDB-PanoTrack arXiv 2404.01686](https://arxiv.org/html/2404.01686v1),
  [dataset page](https://jrdb.erc.monash.edu/dataset/panotrack)
- No separate `bench` class found in the sources checked **[verified absence in snippets only]** —
  [JRDB-PanoTrack arXiv](https://arxiv.org/html/2404.01686v1)

**3D-labeled datasets (2D masks must be rendered)**
- ScanNet++: 1000+ scenes (v2, Dec 2024), sub-mm laser scans, 33 MP DSLR, iPhone RGB-D streams,
  360-degree RGB-D panoramas for 956 scenes (Oct 2025); 3D "long-tail and label-ambiguous"
  semantics; 2D masks not mentioned on the site **[verified]** —
  [ScanNet++ site](https://scannetpp.mlsg.cit.tum.de/scannetpp/). The toolkit provides scripts to
  rasterize mesh semantics into DSLR/iPhone frames **[prior, not re-verified]** —
  [scannetpp GitHub](https://github.com/scannetpp/scannetpp)
- HM3D-Semantics v0.2: 216 spaces, 3,100 rooms, 142,646 instances, raw free-text names mapped to
  40 Matterport categories; free for academic non-commercial research **[verified]** —
  [HM3D-Sem page](https://aihabitat.org/datasets/hm3d-semantics/). 2D masks come from rendering
  in Habitat-Sim (semantic sensor) at any camera height/pose **[prior]** —
  [habitat-sim](https://github.com/facebookresearch/habitat-sim)
- Matterport3D: 90 buildings, 10,800 panoramas / 194,400 RGB-D images (1280x1024), region and
  object instance labels in 3D (mpcat40 incl. `chair`, `sofa`, `seating`, `stool`); 2D per-image
  labels not provided natively, render from mesh **[prior, not re-verified]** —
  [Matterport3D arXiv 1709.06158](https://arxiv.org/abs/1709.06158),
  [niessner/Matterport](https://github.com/niessner/Matterport)
- 3RScan: 1,482 reconstructions of 478 changing indoor environments; dense instance segmentation
  (`semseg.v2.json`) consistent across rescans; per-frame color/depth in `sequence.zip` but no
  rendered 2D labels mentioned; repo MIT license likely covers only code **[verified]** —
  [3RScan GitHub](https://github.com/WaldJohannaU/3RScan). Captured with Google Tango phones;
  access via a terms-of-use form **[prior, not re-verified]** —
  [3RScan project page](https://waldjohannau.github.io/RIO/)
- MultiScan: 117 scenes / 273 scans, 10,957 objects, 5,129 parts with articulation; commodity
  mobile devices (iOS/Android apps); 364 GB full, 4.1 GB benchmark subset; license not stated on
  page **[verified]** — [MultiScan site](https://3dlg-hcvc.github.io/multiscan/)
- Replica: 18 high-quality reconstructions (apartments, office, hotel room, FRL rooms) with
  semantic + instance mesh annotations (88 classes incl. `chair`, `sofa`, `bench`, `stool`?
  — exact list unverified); render 2D with Habitat or ReplicaSDK; custom research-only license
  **[prior, not re-verified]** — [Replica-Dataset GitHub](https://github.com/facebookresearch/Replica-Dataset)
- SceneNN: ~100 scenes, Asus Xtion / Kinect v2 RGB-D (640x480), per-vertex instance + NYU40-ish
  labels; mostly offices, dorms, lab rooms at a Singapore university **[prior, not re-verified]** —
  [SceneNN site](https://hkust-vgd.github.io/scenenn/)

**No usable masks**
- ARKitScenes: 1,661 scenes / 5,047 captures; iPad Pro LiDAR RGB-D plus stationary laser scanner
  high-res depth; manually labeled 3D oriented boxes for room-defining furniture (no masks)
  **[verified]** — [ARKitScenes GitHub](https://github.com/apple/ARKitScenes). Box classes include
  `chair`, `sofa`, `stool`, `bed`, `table`, etc. (17 classes) **[prior, not re-verified]** —
  [ARKitScenes arXiv 2111.08897](https://arxiv.org/abs/2111.08897)
- TUM RGB-D: SLAM/odometry benchmark (Kinect v1, 640x480, 30 Hz, mocap ground-truth poses); no
  semantic labels; some sequences from a robot (Pioneer) at low height **[prior]** —
  [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

**Synthetic, other**
- Structured3D: 3,500 synthetic houses, 21,835 rooms, 196k photorealistic renders with per-pixel
  semantic/instance (NYU40); residential only; access via a signed agreement form, non-commercial
  **[prior, not re-verified]** — [Structured3D site](https://structured3d-dataset.org/)
- OpenRooms: ~1,068 ScanNet-derived synthetic scenes re-rendered with SUNCG-style materials,
  ~118k HDR images with per-pixel semantic labels, depth, normals, lighting; mostly residential
  (inherits ScanNet layouts) **[prior, not re-verified]** —
  [OpenRooms site](https://vilab-ucsd.github.io/ucsd-openrooms/)
- Taskonomy: ~4.5M images from ~600 buildings (incl. many offices/academic), with depth and
  pseudo-labels for semantic segmentation (COCO-style classes from a network, not human-labeled)
  **[prior, not re-verified]** — [Taskonomy GitHub](https://github.com/StanfordVL/taskonomy)

### Inferences
- For a quick 2D test with seating masks: `scannet_frames_25k` (ScanNet200 mapping gives
  chair/couch/bench/stool separately), SUN RGB-D 37-class (chair/sofa only), Stanford 2D-3D-S
  (chair/sofa, office buildings), and JRDB-PanoTrack (chair/sofa merged, robot viewpoint).
- To match our "whole-object seat" target: map {chair, couch/sofa, armchair, office chair, sofa
  chair, folded chair, bench, stool, ottoman, seat} -> sittable; consider `ottoman` and `seat`
  borderline. Hypersim/NYU40/SUN RGB-D lack `bench`/`stool` as separate classes.
- Wheelchair is absent from every taxonomy checked; our wheelchair positives can't be evaluated
  on these sets.

### Gaps
- Exact ScanNet++ semantic class list and whether a seating subset (`bench`, `stool`) is used in
  its benchmark were not checked.
- Replica's class list (whether `bench`/`stool` exist) not verified.
- JRDB-PanoTrack full class list (bench?) and its camera modality for masks (stereo 360 cylinder
  panoramas vs per-camera images) not verified this session.

---

## Q2. Which include public/institutional spaces (offices, lobbies, classrooms, hallways)?

### Takeaway
Best institutional coverage: Stanford 2D-3D-S (academic/office buildings, hallways, conference
rooms, lobbies), JRDB (Stanford campus buildings, crowded indoor/outdoor, robot), SceneNN
(university offices/labs), ScanNet (scene types include classroom, conference room, lobby,
hallway, office, library, but dominated by apartments/bedrooms), SUN RGB-D / SUN3D (university
buildings, classrooms, offices, lounges), Taskonomy (many office buildings), ScanNet++ (university
labs/offices/rooms). Mostly homes: NYU Depth v2, ARKitScenes, HM3D, Matterport3D (homes plus some
non-residential), Hypersim, Structured3D, OpenRooms, 3RScan, MultiScan.

### Cited Findings
- Stanford 2D-3D-S covers 6 areas from 3 buildings, >6,000 m^2 **[verified]** —
  [2D-3D-S GitHub](https://github.com/alexsax/2D-3D-Semantics); room types include offices,
  conference rooms, hallways, lobby, lounge, auditorium, WC **[prior]** —
  [2D-3D-S paper](https://arxiv.org/abs/1702.01105)
- JRDB: "Visual Perception for Navigation in Human Environments", collected with JackRabbot;
  JRDB-PanoTrack has indoor and outdoor crowded scenes **[verified]** —
  [JRDB site](https://jrdb.erc.monash.edu/), [PanoTrack paper](https://arxiv.org/html/2404.01686v1);
  recorded on Stanford campus (cafeterias, halls, classrooms) **[prior]** —
  [JRDB paper arXiv 1910.11792](https://arxiv.org/abs/1910.11792)
- ScanNet scene types include apartment, bedroom, living room, office, conference room,
  classroom, lobby, hallway, library, game room, etc. **[prior, not re-verified]** —
  [ScanNet paper](https://arxiv.org/abs/1702.04828)
- SUN RGB-D includes SUN3D, which is university buildings and other spaces captured by walking
  **[verified that SUN3D is included]** — [SUN RGB-D site](https://rgbd.cs.princeton.edu/);
  SUN3D content **[prior]** — [SUN3D](https://sun3d.cs.princeton.edu/)
- HM3D-Sem page describes only "indoor spaces"; HM3D is mostly residential with some commercial
  **[verified / prior]** — [HM3D-Sem](https://aihabitat.org/datasets/hm3d-semantics/)
- Hypersim scenes are artist-made Evermotion interiors **[verified]** —
  [ml-hypersim](https://github.com/apple/ml-hypersim); include some offices/restaurants, mostly
  residential **[prior]**
- ScanNet++ v2 added "more scene types" **[verified]** —
  [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/); captured largely at TUM university
  spaces (labs, offices, lecture rooms) **[prior, not re-verified]**

### Inferences
- For "other buildings, same kind of space", 2D-3D-S and JRDB are closest; ScanNet's classroom /
  conference / lobby / hallway scenes can be filtered by scene type (scene type is in each scan's
  `.txt` meta file [prior]).

### Gaps
- No per-scene-type counts were verified for ScanNet / ScanNet++ / Matterport3D.

---

## Q3. Viewpoint height and motion: which resemble a forward-looking camera at ~1 m moving through spaces?

### Takeaway
Closest: JRDB (robot moving through buildings at roughly human/robot-head height, crowds), then
handheld walking video datasets (SUN3D, ScanNet, ScanNet++ iPhone, ARKitScenes, 3RScan, MultiScan,
SceneNN, TUM handheld), which move continuously but with a room-scanning motion (pointing at
walls/furniture, varied pitch, often 1.2-1.6 m). Tripod/panorama datasets (2D-3D-S, Matterport3D,
Taskonomy, ScanNet++ DSLR/360) use fixed tripod height (~1.5 m [prior]) and pitch sweeps.
Mesh-based datasets (HM3D, Replica, Matterport3D, ScanNet++ meshes) allow rendering a synthetic
~1 m forward walk with exact 2D masks, the most controllable way to match our viewpoint.

### Cited Findings
- 2D-3D-S: Matterport camera with three sensors at different pitches, rotating 60 degrees at a
  time for a 360 sweep **[verified]** — [2D-3D-S GitHub](https://github.com/alexsax/2D-3D-Semantics)
- ARKitScenes: iPad Pro handheld LiDAR RGB-D + stationary laser scanner **[verified]** —
  [ARKitScenes](https://github.com/apple/ARKitScenes)
- 3RScan: calibrated RGB-D sequences per scan **[verified]** —
  [3RScan](https://github.com/WaldJohannaU/3RScan)
- JRDB: mobile robot platform (JackRabbot) **[verified]** — [JRDB](https://jrdb.erc.monash.edu/);
  sensors are two stacked 360-degree cylindrical stereo rigs (5 cameras each) plus two Velodyne
  16 lidars, head-mounted at about human height (~1.4-1.7 m) **[prior, not re-verified; height
  approximate]** — [JRDB paper](https://arxiv.org/abs/1910.11792). Note: no RGB-D depth images
  per se; depth from lidar / stereo.
- TUM RGB-D includes sequences with the Kinect on a Pioneer robot at low height, as well as
  handheld **[prior]** — [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

### Inferences
- Viewpoint gap is the largest domain-shift risk: our camera at ~1 m sees chairs from near
  seat-back height and slightly above; tripod data at ~1.5 m and handheld scans look down more.
- Rendering HM3D-Sem or ScanNet++ meshes along a hallway path at 1.0 m height, 640x360,
  RealSense-like intrinsics gives the best viewpoint match with exact masks (cost: mesh artifacts,
  no real sensor noise, academic-only license).

### Gaps
- Camera heights for ScanNet / ScanNet++ iPhone / ARKitScenes are not documented numerically in
  the sources checked.

---

## Q4. Licenses and access steps (2025-2026)

### Takeaway
Nearly all are research/non-commercial; gated ones need a signed ToU or account approval. Freely
downloadable without signup: Hypersim (CC BY-SA 3.0), NYU Depth v2, SUN RGB-D, TUM RGB-D,
ARKitScenes (Apple non-commercial-style license). Gated: ScanNet (signed ToU email), ScanNet++
(account + application -> token), Matterport3D (signed ToU), HM3D-Sem (Matterport account /
ToU), 2D-3D-S (Google Form + agreement), JRDB (free account, CC BY-NC-SA 3.0), Structured3D
(agreement), 3RScan (ToU form), Replica (license accept in repo).

### Cited Findings
- ScanNet: agree to ToU, email signed agreement **[verified]** —
  [ScanNet docs](https://kaldir.vc.in.tum.de/scannet_benchmark/documentation)
- ScanNet++: account, application, approval, personalized token (extendable from dashboard);
  "ScanNet++ Terms of Use"; host moved to scannetpp.mlsg.cit.tum.de (old kaldir URL 301s)
  **[verified]** — [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/)
- HM3D-Sem: free for academic, non-commercial research; distributed via
  matterport/habitat-matterport-3dresearch **[verified]** —
  [HM3D-Sem](https://aihabitat.org/datasets/hm3d-semantics/); requires a Matterport account and
  accepting terms to get API tokens **[prior]**
- Hypersim: CC BY-SA 3.0, ~1.9 TB **[verified]** — [ml-hypersim](https://github.com/apple/ml-hypersim)
- ARKitScenes: personal, non-exclusive license limited to non-commercial purposes; separate
  commercial terms for entities under 700M MAU before Aug 2024 **[verified]** —
  [ARKitScenes LICENSE](https://raw.githubusercontent.com/apple/ARKitScenes/main/LICENSE)
- 2D-3D-S: Google Form -> license agreement -> data; repo Apache-2.0 covers code only
  **[verified]** — [2D-3D-S](https://github.com/alexsax/2D-3D-Semantics)
- JRDB: CC BY-NC-SA 3.0, free registered account **[verified]** — [JRDB](https://jrdb.erc.monash.edu/)
- SUN RGB-D: no license stated; cite paper and source datasets **[verified]** —
  [SUN RGB-D](https://rgbd.cs.princeton.edu/)
- MultiScan: license not stated on project page; 364 GB / 4.1 GB benchmark **[verified]** —
  [MultiScan](https://3dlg-hcvc.github.io/multiscan/)
- Matterport3D: signed ToU PDF emailed to get download script; academic use only **[prior]** —
  [niessner/Matterport](https://github.com/niessner/Matterport)

### Inferences
- For a course project (academic, non-commercial) all are usable; lead time matters: ScanNet,
  ScanNet++, Matterport3D approvals can take days. Hypersim, SUN RGB-D, NYU v2, ARKitScenes,
  2D-3D-S (form is instant) can be started immediately.

### Gaps
- Current (2026) approval turnaround times and whether ScanNet still requires email vs a web form
  were not confirmed.
- Replica, Structured3D, OpenRooms, SceneNN, 3RScan dataset license texts not fetched.

---

## Q5. Per-dataset fit summary for our test (synthesis of the above)

### Takeaway
Ranked fit for a held-out 2D seat-mask test: (1) ScanNet `frames_25k` filtered to
classroom/office/lobby/conference scenes (real RGB-D, per-frame masks, rich seating taxonomy);
(2) Stanford 2D-3D-S (academic buildings, per-pixel chair/sofa, but tripod viewpoint, no bench);
(3) JRDB-PanoTrack (robot in campus buildings with chair/sofa panoptic masks, closest motion and
setting, but 360 stereo not RGB-D, CC BY-NC-SA); (4) SUN RGB-D (multi-sensor incl. RealSense,
37-class masks, mixed homes/offices); (5) rendered views from HM3D-Sem / ScanNet++ meshes at 1 m
height for viewpoint-matched ablations; (6) Hypersim for synthetic sanity checks. ARKitScenes
(boxes only) is useful for box-level recall only; TUM RGB-D has no labels.

### Cited Findings
- See per-dataset citations under Q1-Q4 (ScanNet docs/constants, SUN RGB-D site, 2D-3D-S GitHub,
  JRDB site and PanoTrack paper, HM3D-Sem page, ScanNet++ site, ARKitScenes repo and license,
  Hypersim repo, MultiScan site, 3RScan repo).

### Inferences
- Class mapping to sittable: NYU40/SUN RGB-D {chair, sofa}; ScanNet200 {chair, couch, armchair,
  office chair, sofa chair, folded chair, bench, stool, (ottoman, seat)}; 2D-3D-S {chair, sofa};
  JRDB {chair/sofa}; Matterport mpcat40 {chair, sofa, seating, stool} [prior]; Hypersim NYU40
  {chair, sofa}.
- Resolution: most are 640x480 (ScanNet depth, NYU, SceneNN, TUM) vs our 640x360; center-crop
  to 16:9 before evaluation to keep scale comparable.

### Gaps
- Not checked: newer 2025-2026 datasets (e.g. egocentric Aria-based indoor sets such as Aria
  Synthetic Environments / Aria Digital Twin, or EmbodiedScan which re-annotates ScanNet /
  3RScan / Matterport3D views with 3D boxes) — worth a follow-up search.
