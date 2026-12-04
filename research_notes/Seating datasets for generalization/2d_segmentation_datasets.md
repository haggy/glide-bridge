# Large 2D segmentation/detection datasets with seating classes (for testing how well the sittability model generalizes)

Method note: I took class names and IDs from the primary class lists, downloaded on 2026-12-04, not from memory. Those lists are detectron2 `builtin_meta.py` and `lvis_v1_categories.py`, CSAILVision `objectInfo150.csv` and `sceneCategories.txt`, the Open Images V7 boxable class CSV and the V5 segmentation class list, the mmdet `objects365.py`, mmseg `mapillary.py` and `pascal_context.py`, cityscapesScripts `labels.py`, bdd100k `label.py`, cocostuff `labels.md`, MaskFormer `register_ade20k_full.py`, and Places365 `categories_places365.txt`. I also computed the COCO and Open Images instance counts myself, from the official annotation files (COCO `annotations_trainval2017.zip`; Open Images `oidv6-train-annotations-bbox.csv`, `validation-annotations-bbox.csv` and `*-annotations-object-segmentation.csv`). Items marked **[unverified]** come from memory or secondary sources and should be checked.

## Q1. What each dataset contains: seating classes (exact names/IDs), label types, counts, scenes, viewpoint, license, access

### Takeaway
Six datasets give per-pixel masks of seats: COCO, LVIS, ADE20K (150 and full), EntitySeg, PASCAL-Context and SUN2012. For an indoor, roughly eye-level test set, ADE20K-150 (SceneChallenge) is the best fit: it has a scene label for every image, its classes include chair / armchair / swivel chair / seat / sofa / bench / stool / ottoman, and it downloads without registration. COCO and LVIS have the most instances. Open Images has many seating boxes, but its masks cover only Couch, Loveseat, Sofa bed and Studio couch: Chair, Bench, Stool and Wheelchair are not among its 350 mask classes. Cityscapes and BDD100K have no seating class. Mapillary Vistas has `Bench` but is street-level outdoor.

### Cited Findings

**COCO 2017 (instances; panoptic; stuff)**
- Seating thing classes: `bench` id 15, `chair` id 62, `couch` id 63 (all `isthing: 1`). The same three ids appear in COCO-Stuff's label list (15 bench, 62 chair, 63 couch), and COCO-Stuff adds no other seat class — [detectron2 builtin_meta.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/builtin_meta.py); [cocostuff labels.md](https://github.com/nightrome/cocostuff/blob/master/labels.md)
- Counts I computed from `instances_*2017.json` (instances / images / iscrowd):
  - train2017 (118,287 images): chair 38,491 / 12,774 / 418; bench 9,838 / 5,570 / 18; couch 5,779 / 4,423 / 0.
  - val2017 (5,000 images): chair 1,791 / 580 / 20; bench 413 / 235 / 2; couch 261 / 195 / 0.
  - Source: [COCO annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip)
- Label type: polygon instance masks (RLE for crowd regions), plus boxes. The panoptic version uses the same thing classes — [detectron2 builtin_meta.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/builtin_meta.py)
- Image licenses, from the `licenses` field in `instances_train2017.json`:
  - Images are Flickr CC images, and most are NonCommercial: BY-NC-SA 32,878; BY-NC 16,397; BY-NC-ND 32,184; BY 19,470; BY-SA 10,901; BY-ND 5,992; "No known copyright restrictions" 465.
  - val2017: BY-NC-SA 1,431, BY-NC 630, BY-NC-ND 1,414, BY 857, BY-SA 417, BY-ND 246, no-known 5.
  - Source: [COCO annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip)
- Annotation license: CC BY 4.0 on the COCO Terms of Use **[unverified: the terms page did not render when fetched]** — [cocodataset.org](https://cocodataset.org/#termsofuse). There is no signup, and the annotation zip is 253 MB (measured).
- Images are internet photos, a mix of indoor and outdoor. COCO has no scene label (see Q3).

**LVIS v1 (on COCO 2017 images)**
- Seating classes as `id name (frequency, LVIS v1 train image_count)`:
  - 19 armchair (f, 561)
  - 90 bench (f, 1,922)
  - 232 chair (f, 1,927)
  - 301 sofa_bed (r, 4)
  - 358 deck_chair / beach_chair (f, 236)
  - 420 electric_chair (r, 1)
  - 464 folding_chair (c, 67)
  - 468 footstool / footrest (c, 27)
  - 480 futon (r, 10)
  - 558 highchair / feeding_chair (c, 90)
  - 656 loveseat (c, 28)
  - 710 music_stool / piano_stool (r, 6)
  - 738 ottoman / pouf / pouffe / hassock (f, 121)
  - 795 pew_(church_bench) / church_bench (c, 14)
  - 878 recliner / reclining_chair / lounger_(chair) (c, 18)
  - 889 rocking_chair (c, 55)
  - 982 sofa / couch / lounge (f, 1,899)
  - 1013 step_stool (c, 36)
  - 1018 stool (f, 297)
  - **1179 wheelchair (c, 87)**
  - Sources: [detectron2 lvis_v1_categories.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py); [lvis_v1_category_image_count.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_category_image_count.py)
- Label type: polygon instance masks. LVIS is federated, meaning each image is exhaustively labeled only for some categories (negative / not-exhaustive lists). Images are the COCO ones, so COCO's image licenses apply — [detectron2 lvis_v1_categories.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py)

**PACO (Parts and Attributes of Common Objects)**
- 75 object categories, 456 part categories and 55 attributes; 641K part masks on 260K objects. Images come from LVIS (COCO images) and from Ego4D frames.
- Annotations: `paco_lvis_v1.zip` and `paco_ego4d_v1.zip` from dl.fbaipublicfiles. The Ego4D frames need the Ego4D agreement (up to 48 h for credentials). The repo is MIT-licensed.
- The README doesn't list the 75 categories, so I couldn't confirm that chair/bench/stool/couch are among them.
- Source: [PACO GitHub](https://github.com/facebookresearch/paco)

**ADE20K: SceneParsing 150 (ADEChallengeData2016)**
- Seating classes as `Idx (1-based in objectInfo150.csv), name, #train images, #val images`:
  - 20 chair (3,261 / 318)
  - 24 sofa;couch;lounge (1,191 / 106)
  - 31 armchair (1,172 / 98)
  - 32 seat (1,292 / 184)
  - 52 grandstand;covered stand (130 / 12, stuff)
  - 66 "toilet;...;stool;throne" (this is the toilet class, not a stool)
  - 70 bench (659 / 66)
  - 76 swivel chair (324 / 33)
  - 98 ottoman;pouf;pouffe;puff;hassock (307 / 31)
  - 111 stool (465 / 49)
  - The 0-based trainIds are Idx−1 (chair=19, etc.).
  - Source: [objectInfo150.csv](https://github.com/CSAILVision/sceneparsing/blob/master/objectInfo150.csv)
- Label type: semantic masks (one class per pixel), 20,210 train and 2,000 val images. Every image has a scene category in `sceneCategories.txt`, for example `ADE_train_00000001 airport_terminal`; the file has 22,210 lines — [sceneCategories.txt](https://github.com/CSAILVision/sceneparsing/blob/master/sceneCategories.txt)
- The challenge zip at `http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip` answered an HTTP range request (206) without login, so no registration appears to be needed (checked 2026-12-04).

**ADE20K full (2021 release; ADE20K-847 / "full")**
- 25,574 train and 2,000 val images, with object masks and part masks (`*_seg.png`, `*_seg_parts.png`) and per-instance objects. Registration and agreement to the Terms of Use are required; the site doesn't state a specific license — [ADE20K site](https://ade20k.csail.mit.edu/)
- Seating classes in the 847-class split, as "name" (raw ADE id, trainId):
  - chair (471, 18)
  - sofa, couch, lounge (2473, 21)
  - armchair (57, 29)
  - seat (2272, 34)
  - grandstand, covered stand (1121, 60)
  - swivel chair (2679, 81)
  - bench (181, 83)
  - ottoman... (1702, 126)
  - stool (2586, 133)
  - deck chair, beach chair (704, 297)
  - rocking chair, rocker (3104, 319)
  - bleachers (209, 328)
  - hairdresser chair (1164, 330)
  - sofa bed (2472, 404)
  - **wheelchair (3037, 538)**
  - throne (2758, 550)
  - chair desk (472, 551)
  - dental chair (718, 616)
  - Ones to exclude, which are not seats: workbench 3088, lab bench 1383, baby buggy 79.
  - Source: [MaskFormer register_ade20k_full.py](https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/data/datasets/register_ade20k_full.py)
- The full ADE index (pkl) has 3,000+ raw classes and instance masks; the 847-class list above is the commonly used subset **[raw class count from memory]**.

**Open Images V7**
- Boxable seating classes:
  - Bench `/m/0cvnqh`
  - Chair `/m/01mzpv`
  - Couch `/m/02crq1` (masks)
  - Loveseat `/m/0703r8` (masks)
  - Sofa bed `/m/03m3pdh` (masks)
  - Studio couch `/m/026qbn5` (masks)
  - Stool `/m/0fqt361`
  - Wheelchair `/m/0qmmr`
  - Training bench `/m/076lb9` (gym equipment)
  - Seat belt `/m/0dkzw` also has masks but is not a seat.
  - Chair, Bench, Stool and Wheelchair are **not** in the 350-class segmentation list.
  - Sources: [oidv7-class-descriptions-boxable.csv](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv); [classes-segmentation.txt](https://storage.googleapis.com/openimages/v5/classes-segmentation.txt)
- Box counts I computed (train boxes / train images; val boxes):
  - Chair 132,483 / 25,504; val 827
  - Bench 7,229 / 3,630; val 9
  - Couch 4,259 / 3,321; val 61
  - Studio couch 1,889 / 1,133; val 58
  - Sofa bed 1,501 / 1,132; val 61
  - Wheelchair 1,464 / 882; val 117
  - Stool 1,254 / 576; val 32
  - Loveseat 631 / 511; val 22
  - Source: [oidv6 train bbox csv](https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv) (V7 reuses V6 boxes)
- Mask counts I computed (train; val): Couch 4,072; 60. Studio couch 1,820; 54. Sofa bed 1,441; 55. Loveseat 614; 22 — [train-annotations-object-segmentation.csv](https://storage.googleapis.com/openimages/v5/train-annotations-object-segmentation.csv)
- Totals: about 9M train images; 1.74M train images with boxes (14.6M boxes, 600 classes); masks on 944K train images (2.69M masks, 350 classes). Val has 41,620 images and test 125,436.
- Licenses: annotations CC BY 4.0 (Google LLC); images listed as CC BY 2.0, with no warranty, so check each image.
- Source: [Open Images V7 facts](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- Size: the train bbox CSV is 2.26 GB and the train segmentation CSV 807 MB (measured). Images can be fetched per ID, so a seat-filtered subset is practical.

**Objects365 (v1/v2)**
- Seating classes as 0-based index in the mmdet list:
  - v1: chair 2, bench 26, stool 36, couch 38, wheelchair 220
  - v2: Chair 2, Bench 24, Stool 47, Couch 50, Wheelchair 192
  - Source: [mmdet objects365.py](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/datasets/objects365.py)
- Boxes only. Ultralytics lists 1,822,289 train+val images — [Ultralytics Objects365 docs](https://docs.ultralytics.com/datasets/detect/objects365)
- License: a third-party listing says Non-Commercial; I didn't find the official terms (objects365.org) — [hyper.ai](https://hyper.ai/en/datasets/17725) **[unverified]**

**PASCAL-Context**
- 59/60-class split: `bench`, `chair`, `sofa` (0-based in the 60-class list with background: bench 5, chair 17, sofa 49; in the 59-class list: 4, 16, 48). Semantic masks on PASCAL VOC 2010 images (Flickr) — [mmseg pascal_context.py](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/datasets/pascal_context.py)

**Cityscapes**
- Verified: no bench or any seat class. The label set is unlabeled, ego vehicle, … static, dynamic, …, road … bicycle, license plate; benches would fall under `static` — [cityscapesScripts labels.py](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py)

**BDD100K**
- Verified: no seat class in the segmentation label list (road/sidewalk/…/banner/billboard/street light/traffic cone…) — [bdd100k label.py](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/label/label.py)

**Mapillary Vistas**
- Verified: `Bench` is in both the v1.2 (66-class) and v2.0 (124-class) lists, with no other seat class — [mmseg mapillary.py](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/datasets/mapillary.py)
- Street-level images, instance + panoptic masks, outdoor. License CC BY-NC-SA 4.0 with registration **[unverified, from memory]**.

**SA-1B**
- 11M images and 1.1B automatically generated masks, average 1500×2250 px. "No class labels for the images or mask annotations". Research-only Data License; images licensed from a photo company — [Meta SA-1B](https://ai.meta.com/datasets/segment-anything/)

**EntitySeg (Adobe, ICCV 2023)**
- Entity (class-agnostic) masks, plus class-aware labels used for the panoptic/semantic tasks, on high-resolution in-the-wild images.
- Annotations are under the Adobe Research License (non-commercial research). Adobe doesn't own the images, which come from source URLs; a mirror is on Hugging Face (`qqlu1992/Adobe_EntitySeg`).
- Sources: [EntitySeg-Dataset](https://github.com/adobe-research/EntitySeg-Dataset); [qqlu/Entity Entityv2 README](https://github.com/qqlu/Entity/blob/main/Entityv2/README.md); [arXiv 2211.05776](https://arxiv.org/abs/2211.05776)
- Image count and class list not retrieved (about 33K images, about 2700×3200 px **[unverified, from memory]**).

**SUN2012 (LabelMe-style polygons)**
- 16,873 images; a 7.3 GB tar and a 5.9 GB PASCAL-format tar; the full set comes via the LabelMe toolbox `SUNinstall` (it changes over time) — [SUN download page](https://groups.csail.mit.edu/vision/SUN/js/download.html); [MIT mirror](https://people.csail.mit.edu/aespielberg/SUN2012/)
- Free-text polygon names (chair, bench, … not normalized) and scene categories from the SUN 397/908 taxonomy. ADE20K's scene categories derive from SUN/Places — [ADE20K site](https://ade20k.csail.mit.edu/)

**Places365 / MIT Indoor67**
- Scene labels only, with no masks. Relevant Places365 categories (index):
  - airport_terminal 2, atrium/public 25, auditorium 27, bus_interior 70, bus_station/indoor 71
  - cafeteria 75, classroom 92, conference_center 101, conference_room 102, corridor 106
  - elevator_lobby 130, entrance_hall 134, food_court 148, hospital_room 179, lecture_room 210
  - library/indoor 212, lobby 217, museum/indoor 236, reception 280, shopping_mall/indoor 302
  - subway_station/platform 320, train_interior 336, train_station/platform 337, waiting_room 352
  - Source: [categories_places365.txt](https://github.com/CSAILVision/places365/blob/master/categories_places365.txt)
- These are useful for scene-filtering unlabeled images or for running a Places classifier on COCO/Open Images to pick indoor public scenes.

## Q2. Which datasets have instance masks for benches and wheelchairs?

### Takeaway
Wheelchair masks exist only in LVIS (id 1179, about 87 train images, polygons) and ADE20K-full (`wheelchair` id 3037). Open Images and Objects365 have wheelchairs as boxes only. Bench instance masks are plentiful in COCO (9,838 train / 413 val), in LVIS (id 90 bench, plus 795 pew), and in ADE20K (bench id 70 in the 150 set as semantic masks; instances in the full release). Mapillary has benches only outdoors.

### Cited Findings
- LVIS `wheelchair` id 1179 (common, 87 train images); `bench` 90 (1,922 images); `pew_(church_bench)` 795 (14) — [lvis_v1_categories.py](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_categories.py); [image counts](https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/lvis_v1_category_image_count.py)
- ADE20K-full: `wheelchair` (3037, trainId 538), `bench` (181, 83) — [register_ade20k_full.py](https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/data/datasets/register_ade20k_full.py)
- COCO bench 9,838 train / 413 val instances (my count) — [COCO annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip)
- Open Images Wheelchair: 1,464 train boxes and 117 val boxes, no masks. Bench: 7,229 train boxes and only 9 val boxes, no masks — [classes-segmentation.txt](https://storage.googleapis.com/openimages/v5/classes-segmentation.txt); [bbox csv](https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv)
- Objects365 has wheelchair and bench as boxes only — [mmdet objects365.py](https://github.com/open-mmlab/mmdetection/blob/main/mmdet/datasets/objects365.py)

### Inferences
- A wheelchair test is small in any dataset: LVIS gives fewer than 100 images. Open Images boxes could be turned into pseudo-masks with SAM (box prompt) for a larger but noisier wheelchair/bench set. Report those results separately as "box-prompted SAM masks".
- LVIS is federated, so a missing wheelchair label on a COCO image doesn't mean absence. When scoring false positives, use only images where the category is in `neg_category_ids` or annotated.

### Gaps
- I didn't retrieve the instance count for wheelchair and bench in the ADE20K-full index (it requires registration and the pkl).

## Q3. Which datasets allow filtering to indoor public spaces (lobby, corridor, classroom, waiting room, airport, station)?

### Takeaway
ADE20K is the only seat-mask dataset with a per-image scene label. COCO, LVIS and Open Images have no scene field; you'd filter them by co-occurring classes or by running a Places365 classifier. SUN2012 also has scene categories.

### Cited Findings
- My counts from ADE `sceneCategories.txt` (train / val):
  - conference_room 168 / 16, corridor 123 / 14, airport_terminal 107 / 11, waiting_room 96 / 10, office 132 / 13
  - lobby 59 / 6, reception 57 / 6, classroom 46 / 5, museum_indoor 42 / 4, auditorium 36 / 3
  - subway_interior 27 / 2, bus_interior 25 / 3, library_indoor 22 / 2, shopping_mall_indoor 19 / 2, atrium_public 17 / 2
  - hospital_room 17 / 1, lecture_room 16 / 2, hospital 13 / 1, elevator_lobby 11 / 1, cafeteria 9 / 1
  - food_court 10 / 1, entrance_hall 9 / 1, dining_hall 9 / 1, bus_station_indoor 4 / 0
  - Source: [sceneCategories.txt](https://github.com/CSAILVision/sceneparsing/blob/master/sceneCategories.txt)
- The Places365 categories listed in Q1 match the robot's environments — [categories_places365.txt](https://github.com/CSAILVision/places365/blob/master/categories_places365.txt)

### Inferences
- An ADE20K "indoor public" subset (corridor, lobby, waiting_room, airport_terminal, classroom, lecture_room, auditorium, reception, conference_room, library, cafeteria, food_court, atrium_public, elevator_lobby, entrance_hall, hospital, museum_indoor, shopping_mall_indoor) gives roughly 900 train and about 85 val images with semantic seat masks. The val subset alone is small; using train images is fine since our model never trained on ADE.
- Map the ADE 150 classes to our target: chair, armchair, swivel chair, seat, sofa, bench, stool, ottoman → sittable. Exclude toilet (66) and grandstand (52), or score them separately. `seat` in ADE often means theatre/vehicle seats (rows in auditoria), which matters for auditorium and bus scenes.
- Viewpoint: ADE and SUN are mostly human-height photos of whole scenes, closer to a 1 m handle camera than COCO's object-centric close-ups. A horizon/camera-pitch filter is still needed. Open Images and COCO are internet photos with varied viewpoints. Mapillary, Cityscapes and BDD are vehicle or street-level outdoor.

### Gaps
- No dataset found gives the camera height or pitch. A filter would have to be estimated (for example with a monocular horizon estimator), and I didn't research one.

## Q4. Licenses: which allow research use without signup; annotation vs image license

### Takeaway
No signup: COCO/LVIS (annotations CC BY 4.0 **[COCO terms unverified]**; images are Flickr CC, mostly NC), Open Images (annotations CC BY 4.0, images CC BY 2.0 per Google), the ADEChallenge 150 zip (direct download worked), PASCAL-Context and Places365. Signup or agreement required: full ADE20K (Terms of Use form), Cityscapes and Mapillary **[from memory]**, PACO-Ego4D frames (Ego4D agreement), SA-1B (research-only Data License). EntitySeg annotations are under the Adobe Research License (non-commercial), and the images are third-party.

### Cited Findings
- COCO image licenses per image (counts in Q1); 465 train images are "No known copyright restrictions" and none are US Gov — [COCO annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip)
- Open Images: annotations CC BY 4.0, images CC BY 2.0, no warranty — [OI V7 facts](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- ADE20K full needs registration and Terms of Use — [ADE20K site](https://ade20k.csail.mit.edu/)
- EntitySeg is under the Adobe Research License (non-commercial) — [EntitySeg-Dataset](https://github.com/adobe-research/EntitySeg-Dataset)
- SA-1B is research-only — [Meta SA-1B](https://ai.meta.com/datasets/segment-anything/)
- PACO repo is MIT, and the Ego4D frames need the Ego4D agreement — [PACO GitHub](https://github.com/facebookresearch/paco)

### Inferences
- For a course project's held-out evaluation, every option above is acceptable. For figures in the report, prefer CC BY / no-known-restriction COCO images or Open Images images.

### Gaps
- I couldn't render the COCO terms page, couldn't find the official Objects365 license, and didn't fetch the Cityscapes, Mapillary or PASCAL-Context license pages.
