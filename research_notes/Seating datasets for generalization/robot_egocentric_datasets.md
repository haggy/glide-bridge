# Robot-navigation, egocentric and assistive-mobility datasets with seating (for testing sittability-model generalization)

Reference target: Glide forward RGB-D camera, 640x360 color + registered depth, ~1 m height, forward-looking, walking speed, university hallways/lobbies/classrooms. Seats: chairs, benches (incl. built-in wall benches), sofas, stools, wheelchairs.

Items marked **[unverified]** come from prior knowledge, not a source fetched in this session.

## Which datasets are closest in viewpoint and environment (indoor university/public spaces at ~1 m height)?

### Takeaway
The closest matches are **CODa** (UT Austin, Husky robot; indoor library/study areas, classroom building, cafeteria; RGB, stereo and RGB-D), **JRDB** (Stanford campus, indoor and outdoor; 360 stereo rig plus a ZED RGB-D head camera), and **OpenLORIS-Scene** (RealSense D435i RGB-D at about 1 m height, walking speed; office, corridor, cafe, market, home). It is the only one with Glide's exact sensor family and height, but it has no semantic labels. **SCAND** and **MuSoHu** are unlabeled campus walks: SCAND is robot-height and MuSoHu is helmet-height (about 1.7 m, too high). **GO Stanford** has 15 indoor Stanford buildings but uses a 360 fisheye camera. Egocentric head-worn datasets (Ego4D, EgoObjects, Aria, HD-EPIC, Walking Tours) are at about 1.6-1.7 m eye height and are mostly homes, kitchens or city streets, so they test appearance generalization rather than viewpoint.

### Cited Findings

**CODa (UT Campus Object Dataset)**
- Platform: Clearpath Husky with a custom sensor suite. Two Teledyne FLIR Blackfly S RGB cameras (stereo pair, 1.25 MP at 10 Hz, 70x79 deg FOV). Stereolabs ZED 2i passive stereo at 0.5 MP and 5 Hz. Microsoft Azure Kinect active RGB-D at 2.0 MP RGB and 5 Hz. 128-channel 3D LiDAR. — [CODa paper (arXiv HTML)](https://arxiv.org/html/2309.13549)
- Abstract figures: 8.5 h of multimodal data. Stereo RGB at 10 fps, a 0.5 MP RGB-D sensor at 7 fps, a 9-DoF IMU at 40 Hz. Indoor and outdoor areas, repeated traversals across weather and times of day. — [arXiv 2309.13549](https://arxiv.org/abs/2309.13549). The paper body gives 5 Hz for the ZED and Kinect, so the rates differ slightly between sections.
- Environments: UNB is a library and study area, GDC has large open areas with classrooms, WCP is a cafeteria. The Union route is indoor; Gates-Dell and WCPowers cover indoor and outdoor. — [CODa paper](https://arxiv.org/html/2309.13549)
- Labels: 58 min of ground truth. 1.3 M 3D bounding boxes with instance IDs over 53 classes; 5,000 frames of 3D terrain semantics; pseudo-GT poses and stereo depth. — [CODa site](https://amrl.cs.utexas.edu/coda/). The 2D views are projections of the 3D labels. Chair is one of the five most-labeled classes. — [CODa paper](https://arxiv.org/html/2309.13549)
- Seating classes in the official devkit: "Chair" (id 24), "Bench" (id 25), "Couch" (id 47). — [coda-devkit helpers/constants.py](https://github.com/ut-amrl/coda-devkit/blob/main/helpers/constants.py)
- License: CC BY-NC-SA 4.0, with the Dataset Terms prevailing. The devkit README names a "UT Campus Object Dataset License Agreement for Non-Commercial Use (Oct 2023)". Access is through the Texas Data Repository, DOI 10.18738/T8/BBOQMV. — [CODa site](https://amrl.cs.utexas.edu/coda/); [coda-devkit README](https://github.com/ut-amrl/coda-devkit)

**JRDB (JackRabbot dataset)**
- Platform: JackRabbot social mobile manipulator. — [JRDB site](https://jrdb.erc.monash.edu/)
- Sensors:
  - Occam cylindrical stereo rig: two rows of five RGB cameras, 752x480 each, stitched into a 360 deg panorama per row, 15 fps.
  - ZED RGB-D stereo head camera. One paper version gives 672x376 at 15 fps, another says 30 fps.
  - Two 16-beam Velodyne LiDARs, two Sick line LiDARs, a fisheye 360 camera, audio, wheel encoders.
  - Scale: 64 min of data in 54 sequences, indoor and outdoor on a university campus (Stanford).
  - [JRDB paper arXiv 1910.11792](https://arxiv.org/pdf/1910.11792); [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11792)
- Scale of annotations: 60k annotated frames, 2.4 M 2D and 1.8 M 3D human boxes, JRDB-Act, JRDB-Pose (600k poses), JRDB-PanoTrack (428k panoptic masks, 27k mask tracklets). — [JRDB site](https://jrdb.erc.monash.edu/)
- License: CC BY-NC-SA 3.0. Download requires registration and login. — [JRDB site](https://jrdb.erc.monash.edu/)

**OpenLORIS-Scene**
- Wheeled robot moving at walking speed or slower. RealSense D435i color + depth at 848x480, 30 fps. RealSense T265 dual fisheye at 848x800. Cameras mounted at "about 1m". Scenes: office, corridor, home, cafe, market. Ground truth is trajectories only (mocap or LiDAR SLAM), with no semantics. Download via Google Drive or Baidu after a form. License and size are not stated on the page. — [OpenLORIS-Scene page](https://lifelong-robotic-vision.github.io/dataset/scene.html)

**SCAND (Socially CompliAnt Navigation Dataset)**
- 8.7 h, 25 miles, 138 teleoperated trajectories on the UT Austin campus, indoor and outdoor, from a Clearpath Jackal and a Boston Dynamics Spot. Spot has five body monocular cameras; the Jackal has front stereo. Both carry an Azure Kinect (RGB, about 20 Hz) and a Velodyne. — [SCAND page](https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html); [arXiv 2203.15041](https://arxiv.org/pdf/2203.15041)
- Hosted on the Texas Data Repository, doi:10.18738/T8/0PRYRH. No labels beyond demonstrations. The license is not stated on the project page. — [SCAND page](https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html)

**MuSoHu**
- Helmet-worn ZED 2 stereo/depth with IMU, Velodyne Puck, Kodak Pixpro Orbit360 4K, and a mic array. About 100 km, about 20 h, 300 trials, 13 humans. Indoor and outdoor public spaces, including an indoor food court. Collected on the GMU campus and in the DC area (Fairfax, Arlington, Springfield, National Mall). Recorded as ROS bags. Labels are paths and actions only. License and size are not stated on the page. — [MuSoHu page](https://people.cs.gmu.edu/~xiao/Research/MuSoHu/); [arXiv 2303.14880](https://arxiv.org/pdf/2303.14880)

**EgoWalk (2025)**
- About 50 h of human navigation, indoor and outdoor. Labels are automatic: language goals and traversability masks. A chest-mounted ZED X is mentioned in a search snippet but not confirmed from the paper body. — [arXiv 2505.21282](https://arxiv.org/abs/2505.21282)

**GO Stanford**
- Teleoperated mobile-robot fisheye images. First release: 15 Stanford buildings, 8.5 h. GO Stanford 4: 12 buildings, 10.3 h, Ricoh THETA S 360 camera. — [GO Stanford dataset page](https://cvgl.stanford.edu/gonet/dataset)

**RECON**
- 30 h of self-supervised trajectories in an **off-road** environment. Clearpath Jackal, ELP fisheye camera (170 deg), RPLIDAR. — [BAIR blog](https://bair.berkeley.edu/blog/2021/11/03/recon); [arXiv 2104.05859](https://arxiv.org/pdf/2104.05859)

**Wheelchair-mounted**
- Mohamed et al. (Data in Brief 2022): Intel RealSense mounted under a powered-wheelchair joystick, **68 cm above ground**, indoor corridors. 1,549 images, 9 classes, pixel-wise labels, emphasis on small objects such as door handles. On Mendeley Data. — [Essex repository PDF](https://repository.essex.ac.uk/37510/1/1-s2.0-S2352340922000038-main.pdf); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8749214/)
- A companion Mendeley set: 3,292 images with boxes, handheld and wheelchair-mounted, 8 classes (doors, fire extinguishers, key slots, switches, ID readers, door handles). No seating class is listed. — [search result: Mendeley data](https://data.mendeley.com/datasets/m9n4f6prn4)
- Sevastopoulos et al. (UTA): stereo RGB-D on a manual wheelchair, scene-level labels. No public data found. — [UTA](https://mavmatrix.uta.edu/cse_facpubs/4)

**Egocentric (head-worn)**
- Ego4D: 3,670 h in the TPAMI 2025 version (3,025 h in the 2021 preprint). Access needs license approval (about 48 h), then AWS credentials valid 14 days. — [hyak.uw.edu docs](https://hyak.uw.edu/docs/data-commons/ego4d); [arXiv 2110.07058](https://arxiv.org/abs/2110.07058v1)
- EgoObjects:
  - 114k frames (79k train, 5.7k val, 29.5k test) sampled at 1 fps from 9k+ videos, indoor objects.
  - 368 categories, with boxes, instance IDs and metadata.
  - About 250 participants worldwide.
  - Image zip is about 40 GB. MIT License (repo).
  - [EgoObjects GitHub](https://github.com/facebookresearch/EgoObjects); [arXiv 2309.08816](https://arxiv.org/abs/2309.08816v1)
- Aria Digital Twin (ADT):
  - The project page says 200 sequences, about 400 min, 398 objects, 2 indoor scenes in Meta offices.
  - Annotations: 2D boxes, 2D instance segmentation, depth maps, 3D object poses.
  - Access by license agreement.
  - [ADT page](https://www.projectaria.com/datasets/adt/). The HF card lists about 236 sequences and about 700 GB. — [HF](https://huggingface.co/datasets/projectaria/aria-digital-twin)
- Aria Synthetic Environments (ASE): 100k procedurally generated apartment interiors, about 8k 3D objects. Ground truth: trajectory, 3D floor plan, 2D instance segmentation, range map. ASE license agreement (2023-04-07) requires Meta attribution. — [HF ASE](https://huggingface.co/datasets/projectaria/aria-synthetic-environments); [ASE license](https://www.projectaria.com/datasets/ase/license/)
- Aria Everyday Activities (AEA): license limited to non-commercial research. — [AEA license](https://www.projectaria.com/datasets/aea/license/)
- HD-EPIC: 41 h in 9 kitchens, Aria glasses, Blender digital twins of 413 kitchen fixtures. — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/html/Perrett_HD-EPIC_A_Highly-Detailed_Egocentric_Video_Dataset_CVPR_2025_paper.html)
- Walking Tours (DoRA, ICLR 2024):
  - 10 videos, 4K at 60 fps, average 1 h 38 min (about 23 h total). City walks in Amsterdam, Bangkok, Chiang Mai, Istanbul, Kuala Lumpur, Singapore, Stockholm, Venice and Zurich, plus a safari.
  - CC-BY 4.0.
  - [HF Walking Tours](https://huggingface.co/datasets/shawshankvkt/Walking_Tours); [arXiv 2310.08584](https://arxiv.org/pdf/2310.08584v2)
- Walking Tours Semantic (WT-Sem):
  - Frames every 2 s: 25,910 train frames, 6,170 val frames (Rome, Torun, Poznan).
  - Masks are pseudo-labels from OpenSeeD fine-tuned on ADE20K.
  - CC-BY 4.0, 30.3 GB.
  - [HF WT-Sem](https://huggingface.co/datasets/agentic-learning-ai-lab/Walking-Tours-Semantic)

**Synthetic**
- TartanAir: 30 simulated environments (urban, indoor, natural) with stereo RGB, depth, segmentation and poses from AirSim. Microsoft's open-datasets page says MIT License. — [arXiv 2003.14338](https://arxiv.org/abs/2003.14338); [Azure Open Datasets](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-tartanair-simulation)

### Inferences
- **Viewpoint ranking for Glide (~1 m, forward, walking speed):**
  1. OpenLORIS (same RealSense family, ~1 m, RGB-D). Seats appear in the office/cafe scenes, but it is unlabeled. Its "market" and "home" scenes are not university spaces.
  2. CODa (Husky robot; camera height is in its Fig. 2 but not given in text). Probably below 1 m on the Husky, with the sensor mast likely higher **[unverified]**.
  3. JRDB (the cylinder rig sits around human head height on JackRabbot, roughly 1.2-1.6 m **[unverified]**). The 752x480 individual cameras are the right input for a 640x360 model, rather than the panorama.
  4. SCAND (Jackal is low, roughly 0.3-0.5 m; Spot body cameras are about 0.5-0.6 m **[unverified]**).
  5. Mohamed wheelchair set (68 cm, indoor corridors).
- Head-worn datasets (Ego4D, EgoObjects, Aria, MuSoHu, Walking Tours) are about 0.5-0.7 m higher than Glide and look further down onto seats. They are useful for a "new camera and height" stress test, not a like-for-like one.
- For "new buildings, similar robot", the best pair is **CODa indoor routes (UNB library, GDC classrooms, WCP cafeteria) plus JRDB indoor sequences**. Both are university campuses with lobbies and study areas full of chairs and benches.
- RECON (off-road) and TartanAir (mostly no public indoor seating at walking height) are poor fits. UZH-FPV (drone racing), TUM-VI (handheld VI rig) and ETH3D SLAM likely contain few seats or none **[unverified]**: skip them.

### Gaps
- Camera mounting heights for CODa, JRDB, SCAND and GO Stanford were not stated in the text I could read. CODa's Fig. 2 and the JRDB paper PDF (too large to fetch, >10 MB) are where to check.
- No verified information was gathered for EPIC-Kitchens (kitchens only, likely no benches), ScanNet/ScanNet++, Habitat/Gibson/HM3D rendered trajectories, the MIT Stata Center dataset, TUM-VI, ETH3D or UZH-FPV in this session.
- EgoWalk camera mount, resolution and license were not confirmed from the paper body.

## Which datasets already have seating labels?

### Takeaway
**CODa** is the only robot-navigation dataset found with explicit, separate **Chair, Bench and Couch** classes, as 3D boxes (projectable to 2D). **JRDB-PanoTrack** has 2D panoptic masks with a merged **chair/sofa** class and no bench. Of the egocentric sets, ADT, ASE and EgoObjects have instance labels, but their seating classes were not confirmed. WT-Sem has ADE20K-style pseudo-masks, which normally include chair/bench/sofa (unconfirmed). No dataset found labels wheelchairs or stools as seats. No public "find an empty seat" dataset for blind users was found.

### Cited Findings
- CODa: "Chair" (24), "Bench" (25), "Couch" (47) among its 53 3D-box classes. Chair is among the five most frequent classes. — [coda-devkit constants.py](https://github.com/ut-amrl/coda-devkit/blob/main/helpers/constants.py); [CODa paper](https://arxiv.org/html/2309.13549)
- JRDB-PanoTrack: 43 closed-world and 29 open-world classes. Seating-related: "chair/sofa" (closed-world #2) and "table" (#4). No bench, stool or wheelchair class; "crutch" is open-world. Evaluation uses stitched 360 images; individual-camera views and stitching code are provided. — [JRDB-PanoTrack page](https://jrdb.erc.monash.edu/dataset/panotrack); [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/html/Le_JRDB-PanoTrack_An_Open-world_Panoptic_Segmentation_and_Tracking_Robotic_Dataset_in_CVPR_2024_paper.html)
- ADT: 2D boxes, 2D instance segmentation and depth for 398 objects in 2 office-located scenes. The class list was not checked. — [ADT page](https://www.projectaria.com/datasets/adt/)
- EgoObjects: 368 categories with boxes. Whether chair/sofa/bench are included was not confirmed. — [EgoObjects GitHub](https://github.com/facebookresearch/EgoObjects)
- WT-Sem: OpenSeeD masks (ADE20K fine-tune). The class list is not shown on the card. — [HF WT-Sem](https://huggingface.co/datasets/agentic-learning-ai-lab/Walking-Tours-Semantic)
- BLV navigation video dataset (2024): 21 YouTube/Vimeo videos of blind or low-vision people navigating. Frame-level presence/absence labels for 90 objects, including "Bench" and "Chair". No boxes or masks. Released at anonymous.4open.science; license not stated. — [arXiv 2407.16777](https://arxiv.org/html/2407.16777v1)
- WearNavi (MIT, ICRA 2017): wearable depth camera that finds empty chairs geometrically (horizontal surface within a height range). 80% success with blind users. No released dataset found. — [WearNavi paper](https://arg-nctu.github.io/publications/wang-2017-icra-wearnavi.pdf); [Tech Briefs](https://www.techbriefs.com/component/content/article/26980-wearable-system-guides-visually-impaired-users)
- Head- vs cane-mounted camera study (2025): names "finding an empty seat in a crowded room" as a last-mile task. A study, not a labeled seat dataset. — [arXiv 2504.19345](https://arxiv.org/html/2504.19345v1)
- Roboflow "Occupied chair" (Empty/Occupied labels, CC BY 4.0): not egocentric or navigation data. — [Roboflow](https://universe.roboflow.com/object-detection-xxfkw/occupied-chair)

### Inferences
- **CODa is the strongest quantitative test.** Project its Chair/Bench/Couch 3D boxes into the RGB images to get 2D box or box-hull targets, then score heatmap hits per box (e.g. the fraction of boxes with peak heat above a threshold, and the heat mass outside boxes). The labels are boxes, not masks, so pixel IoU against a per-pixel heatmap will be loose. The project's Qwen+SAM auto-labeler could turn the projected boxes into masks.
- **JRDB-PanoTrack** gives true 2D masks for chair/sofa on per-camera 752x480 views. It is good for pixel-level evaluation, but benches would have to be hand-labeled.
- For egocentric sets without seating labels, run the existing Qwen+SAM labeler on a sampled subset (e.g. WT-Sem val frames, OpenLORIS cafe/office, SCAND indoor segments).
- Wheelchairs-as-seats and built-in wall benches are not a labeled class anywhere found. These need self-labeling.

### Gaps
- Exact CODa instance counts for Chair, Bench and Couch, and how many fall in the indoor routes, were not found.
- Class lists for EgoObjects, ADT and ASE were not verified. ASE ships instance segmentation, but semantic class names were not confirmed.
- No public assistive dataset (smart cane, guide robot, wheelchair) with seat/bench masks was found.

## Licenses, access and download sizes (2025-2026)

### Takeaway
Most usable sets are research or non-commercial only and gated behind a form or login: CODa (CC BY-NC-SA 4.0 plus terms), JRDB (CC BY-NC-SA 3.0, login), Ego4D/Aria (Meta agreements), OpenLORIS (form). EgoObjects (MIT, about 40 GB of images) and Walking Tours / WT-Sem (CC-BY 4.0, WT-Sem 30.3 GB) are the most permissive. SCAND and MuSoHu are on the Texas Data Repository / Dataverse, but their licenses were not confirmed. Download sizes were mostly not published on the pages checked.

### Cited Findings
- CODa: CC BY-NC-SA 4.0 plus Dataset Terms, Texas Data Repository DOI 10.18738/T8/BBOQMV. Size not stated. — [CODa site](https://amrl.cs.utexas.edu/coda/)
- JRDB: CC BY-NC-SA 3.0, registration and login required. — [JRDB site](https://jrdb.erc.monash.edu/)
- SCAND: Texas Data Repository doi:10.18738/T8/0PRYRH. License not stated on the project page. — [SCAND page](https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html)
- MuSoHu: ROS bags via a Dataverse listing. License and size not stated. — [MuSoHu page](https://people.cs.gmu.edu/~xiao/Research/MuSoHu/)
- OpenLORIS-Scene: Google Drive or Baidu after a form. License not stated. — [OpenLORIS page](https://lifelong-robotic-vision.github.io/dataset/scene.html)
- EgoObjects: MIT License, images zip about 40 GB, download from Meta AI. — [EgoObjects GitHub](https://github.com/facebookresearch/EgoObjects)
- Ego4D: signed license, about 48 h approval, AWS credentials that expire after 14 days. Commercial terms disputed by third parties; check the official text. — [hyak.uw.edu](https://hyak.uw.edu/docs/data-commons/ego4d); [cloudpano blog (third-party)](https://www.cloudpano.com/blog/is-ego4d-free-for-commercial-use)
- ADT: license agreement; email and agree before download. About 700 GB per the HF card. Terms restrict redistribution of data and derivatives. — [ADT page](https://www.projectaria.com/datasets/adt/); [ADT license](https://www.projectaria.com/datasets/adt/license/); [HF ADT](https://huggingface.co/datasets/projectaria/aria-digital-twin)
- ASE: license agreement (2023-04-07) with Meta attribution required. — [ASE license](https://www.projectaria.com/datasets/ase/license/)
- AEA: non-commercial research only. — [AEA license](https://www.projectaria.com/datasets/aea/license/)
- Walking Tours: CC-BY 4.0 on HF. WT-Sem: CC-BY 4.0, 30.3 GB. — [HF WT](https://huggingface.co/datasets/shawshankvkt/Walking_Tours); [HF WT-Sem](https://huggingface.co/datasets/agentic-learning-ai-lab/Walking-Tours-Semantic)
- TartanAir: MIT per the Azure Open Datasets listing (which notes the original terms apply). — [Azure Open Datasets](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-tartanair-simulation)
- Wheelchair indoor segmentation set: Mendeley Data (Mohamed, 2021, V1). License not captured. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8749214/)

### Inferences
- For an academic course project, all of the non-commercial licenses (CODa, JRDB, Aria, Ego4D) are acceptable. Redistributing derived labels from ADT or JRDB publicly would need care: ADT terms restrict derivatives, and JRDB is ShareAlike.
- Practical first picks by effort versus value:
  1. CODa: download only the indoor-route sequences and the Chair/Bench/Couch boxes.
  2. JRDB-PanoTrack: chair/sofa masks.
  3. OpenLORIS-Scene cafe/office: same sensor, self-label with Qwen+SAM.
  4. WT-Sem val or EgoObjects: a fast appearance-shift check with permissive licenses.

### Gaps
- Download sizes for CODa, JRDB, SCAND, MuSoHu, OpenLORIS and Ego4D were not found on the pages fetched.
- HD-EPIC, EPIC-Kitchens, GO Stanford, SCAND and MuSoHu licenses were not confirmed.
- ADT sequence count conflicts: 200 sequences / about 400 min on projectaria.com versus about 236 sequences on the HF card.
