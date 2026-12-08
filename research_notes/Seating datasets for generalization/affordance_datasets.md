# Affordance datasets with a "sit" / "sit on" label, for testing a sittability heatmap model

Scope: datasets with sitting labelled as an affordance or as a human-scene interaction, to test whether
a per-pixel sittability model (640x360 forward RGB-D, ~1 m height, hallways/lobbies/classrooms, trained on
Qwen+SAM whole-object seat masks) generalizes beyond chairs. Research done 2026-12-04, about 20 tool calls.
Items marked **[unverified]** come from background knowledge and were NOT confirmed against a primary
source in this session. Treat them as leads, not facts.

## Which datasets provide pixel-level "sit" labels on whole scenes (not object crops)?

### Takeaway
Only **ADE-Affordance** gives dense "sit" labels on whole-scene images: per-object-instance labels on ADE20K's
instance masks, so you get pixel masks of every sittable segment in a full indoor/outdoor scene, plus
"exception" labels (occupied, socially forbidden, etc.). Everything else is object-centric (AGD20K, PAD/PADv2,
3D AffordanceNet), pose-based (Sitcoms, PROX), box-level (HICO-DET/V-COCO) or language/point-based
(ReasonSeg, RoboAfford). ADE-Affordance is the best fit for a "does it generalize beyond chair" test, and its
label structure is close to our whole-object seat-mask targets.

### Cited Findings

**ADE-Affordance (Chuang, Li, Torralba, Fidler, CVPR 2018, "Learning to Act Properly")**
- Built on ADE20K, which spans "indoor scenes such as airport terminal or living room, to outdoor scenes
  such as street scene or zoo" and covers 900 scene types with dense instance masks — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- Three actions: **sit, run, grasp**. A knowledge base of action-object pairs was crowdsourced over ADE20K's
  150 classes; e.g. "floor is linked to run and sit" — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- 10,000 ADE images were selected; split 8,011 train / 1,000 val / 1,000 test; test has 3 annotators per
  image, train/val one — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- Seven relationship labels per (action, object instance): Positive, Firmly Negative, and five exceptions
  (Object Non-functional, Physical Obstacle, Socially Awkward, Socially Forbidden, Dangerous). Annotators could
  also flip KB-negative objects to positive ("could in fact afford an action"), which catches non-standard
  seats. Exceptions get free-text explanation + consequence — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- For sit: 52.2% of images contain at least one exception object; 23.2% of objects of KB classes are
  exceptions; 4.33% of all objects — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- Format: per-image `.txt` lines `objectID # sit # run # grasp` (single-digit labels); object IDs equal ADE20K
  instance IDs, so masks come from ADE20K itself; `.json` for explanations; a `file_path` map to the original
  ADE20K images. Download link on the project page: `.../learning2act/dataset/ade-affordance.zip` (updated
  Jul 2018). No license stated; images/segmentations must be fetched from ADE20K — [project page](https://www.cs.utoronto.ca/~cychuang/learning2act)
- Papers with Code has an entry — [PwC](https://astro.paperswithcode.com/dataset/ade-affordance)

**AGD20K (Luo et al., CVPR 2022, "Learning Affordance Grounding from Exocentric Images") — the OOAL benchmark**
- 20,061 exocentric + 3,755 egocentric images, 36 affordance classes — [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- Exocentric images mostly from HICO (selected by verb) and COCO (by object), plus 2,112 from free-license
  sites; egocentric images from the Internet "with free use license according to object categories" — [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- Test labels: annotators click points on interaction regions (denser where interaction is more frequent);
  heatmaps are derived from the points. Metrics KLD / SIM / NSS (saliency-style, not IoU) — [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- "Sit on" is one class; the paper's Fig. 4 shows sit-on with Bench, Couch, Skateboard, Surfboard, Snowboard
  and the text says sit-on "contains objects with different appearances ('bed' and 'chair')". Seen/Unseen
  splits (Unseen = disjoint object categories) — [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- Repo code is MIT; no dataset license stated; download is not on the README page fetched — [GitHub Cross-View-AG](https://github.com/lhc1224/Cross-View-AG)

**PAD / PADv2 (Luo et al., OSAD-Net IJCAI 2021; OS-AD IJCV)**
- PADv2: ~30k images, 39 affordance and 103 object categories, affordance masks "as well as depth
  information"; Google Drive + Baidu Pan (part 2 Baidu-only, code r8a3); repo code MIT, dataset license not
  stated — [GitHub OSAD_Net](https://github.com/lhc1224/OSAD_Net), [arXiv 2108.03658](https://arxiv.org/abs/2108.03658)

**Binge Watching / Sitcom Affordance (Wang, Girdhar, Gupta, CVPR 2017)**
- 100M+ frames from seven sitcoms mined; empty-scene frames matched with frames containing people; poses
  transferred to empty scenes and manually scaled/translated by annotators; final set 28,882 poses in 11,449
  indoor scenes (train 25,010 poses/10,009 scenes on six shows; test on Friends: 3,872 real poses/1,490 scenes
  + 9,572 artificial negatives); 17-joint 2D keypoints; 30 pose clusters — [ar5iv 1804.03080](https://ar5iv.labs.arxiv.org/html/1804.03080)
- Released as a Google Drive file from the project page; no license stated — [project page](https://xiaolonw.github.io/affordance.html)

**PROX (Hassan et al., ICCV 2019)**
- Qualitative set ~100K RGB-D frames, 20 subjects, 12 indoor scenes (with scene scans, calibration, SMPL-X
  fits); Quantitative set 180 RGB-D frames; registration + license acceptance required; non-commercial
  research only — [PROX site](https://prox.is.tue.mpg.de/), [GitHub](https://github.com/mohamedhassanmus/prox)
- PROX-E is described as manual semantic labels on the PROX scene meshes, not a separate image set; no
  separate download found — [search summary of arXiv 2207.12824 etc.](https://arxiv.org/pdf/2207.12824)

**3D AffordanceNet (Deng et al., CVPR 2021)**
- 22,949 shapes, 23 categories (from PartNet), 18 affordance classes, 56,307 per-point affordance score
  annotations, at most 5 affordances per category; tasks: full-shape, partial-view, rotation-invariant,
  semi-supervised — [arXiv 2103.16397](https://arxiv.org/pdf/2103.16397), [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Deng_3D_AffordanceNet_A_Benchmark_for_Visual_Object_Affordance_Understanding_CVPR_2021_paper.html), [GitHub](https://github.com/Gorilla-Lab-SCUT/AffordanceNet)

**SceneFun3D (Delitzas et al., CVPR 2024)** — no sit
- 14.8k annotations of functional interactive elements in 710 laser-scanned scenes, 9 affordance categories
  (rotate, key_press, tip_push, hook_turn, hook_pull, pinch_pull, plug_in, unplug, ...); non-commercial
  (inherits ARKitScenes CC BY-NC-SA 4.0) — [HF card](https://huggingface.co/datasets/seasert/SceneFun3D), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Delitzas_SceneFun3D_Fine-Grained_Functionality_and_Affordance_Understanding_in_3D_Scenes_CVPR_2024_paper.pdf)

**ReasonSeg (LISA, Lai et al., CVPR 2024)**
- 1,218 image-instruction-mask samples (239 train / 200 val / 779 test); implicit reasoning queries with a
  pixel mask answer; Google Drive download — [arXiv 2308.00692](https://arxiv.org/abs/2308.00692), [GitHub LISA](https://github.com/JIA-Lab-research/LISA)
- License only from a secondary source (PixelThink lists Apache 2.0) — [arXiv 2505.23727](https://arxiv.org/pdf/2505.23727)

**HICO-DET**
- 600 HOI categories over 117 verbs and 80 COCO objects, 150K+ annotated human-object pairs (boxes);
  "sit on" exists as a verb (examples: chair, bench) — [HICO paper](https://www.cs.princeton.edu/~jiadeng/paper/chao_iccv2015.pdf), [Buffalo zero-shot HOI paper](https://cse.buffalo.edu/~jsyuan/papers/2020/05225.pdf)

**RoboAfford / RoboAfford++ (2025)**
- 2.0M QA pairs with 2D point answers; tasks: object affordance recognition/prediction and spatial
  affordance localization; RoboAfford-Eval 338 samples. Searches found no sitting/seating content (spatial
  tasks are placement/free space) — [arXiv 2511.12436](https://arxiv.org/html/2511.12436v1), [project](https://roboafford-dataset.github.io)

### Inferences
- **Best direct test: ADE-Affordance.** Whole-scene images, instance masks for every sittable segment
  (rasterize ADE20K masks of objects labelled Positive for sit). Can score IoU/AP of our heatmap vs. the union
  of sit-positive masks, and separately check whether we fire on "exception" seats (occupied chairs, seats
  behind obstacles), which our whole-object labeller probably does not model. Caveat: the KB includes `floor`
  and similar surfaces for sit, which is not our notion of a seat reachable by a mobility-aid user; filter
  by class (keep chair/bench/sofa/bed/stool/step/wall-ledge/table...) before scoring. Viewpoints are photographer
  eye-level, mixed indoor/outdoor, not ~1 m forward robot views.
- **AGD20K (and OOAL's numbers) measure something different**: object-centric egocentric crops with
  point-derived Gaussian heatmaps over the *contact part* (seat surface), scored with KLD/SIM/NSS. Our model
  predicts whole objects in full scenes, so AGD20K numbers will penalize us for covering the backrest/legs.
  Useful only as a qualitative cross-category check (bed, couch, bench, bikes/boards).
- **PADv2**: masks + depth, but object-centric, one-shot (support images) protocol; whether "sit" is among
  the 39 affordances was not verified (see Gaps).
- **Sitcom dataset**: whole indoor scenes with plausible sitting poses (hip/knee keypoints mark where a person
  sat). Could convert pose pelvis/hip locations into point labels and test "is the heatmap high where people
  actually sat". Includes sitting on beds, sofas, counters, stairs (inferred from sitcom content, not verified).
  TV-camera viewpoint and home interiors.
- **PROX**: real RGB-D sequences of people sitting on sofas/chairs/beds/tables in 12 rooms; body-scene contact
  could be projected into the Kinect RGB view to give "sat-here" pixels. Small scene count; non-commercial.
- **ReasonSeg**: tiny and generic; could hand-pick any sitting-related queries but count is unknown.
- **HICO-DET / V-COCO**: box-level, person present on the object (occupied seat), biased to chairs;
  weak fit for per-pixel unoccupied-seat prediction.
- 3D AffordanceNet / SceneFun3D / AffordPose / Where2Act / IIT-AFF / UMD: not useful for an RGB scene test
  (point clouds of single shapes, or no sit class).

### Gaps
- AGD20K's exact `sit_on` object list could not be pulled from code; [unverified] it is approximately
  {bed, bench, bicycle, chair, couch, motorcycle, skateboard, snowboard, surfboard} (several of these confirmed
  in Fig. 4/text, see above). Also no dataset license located.
- PADv2's 39-affordance list was not readable (PDF too large to fetch); [unverified] I believe PAD/PADv2
  include a "sit" class with chair/sofa/bench-type objects. Check `divide_*` folder names after download.
- 3D AffordanceNet: [unverified] "sit" is one of the 18 affordances and appears on Chair, Bed, Table(?),
  Bag? etc. Need the paper's Table 1 (PDF exceeded fetch limit).
- ADE-Affordance: current liveness of the zip link was not tested; exact list of sit-KB classes is in Fig. 2
  of the paper (image, not text-extractable).
- HICO-DET "sit_on" object list: could not download `hico_list_hoi.txt`. [unverified] sit_on pairs include
  chair, couch, bench, bed, toilet, dining table, bicycle, motorcycle, horse, elephant, skateboard, surfboard,
  skis, boat, airplane, train... V-COCO has a `sit` action with an instrument role [unverified].
- Not researched/verified this session: IIT-AFF and UMD (both [unverified] have no sit class: IIT-AFF = contain,
  cut, display, engine, grasp, hit, pound, support, w-grasp; UMD = grasp, cut, scoop, contain, pound, support,
  wrap-grasp), AffordPose (hand-object poses, no sit [unverified]), Where2Act (articulation push/pull, no sit),
  SWiG/imSitu ("sitting" verb with a place/surface role, box-level grounding [unverified]), Affordance-R1,
  ManipVQA, AffordanceLLM benchmarks (built on AGD20K [unverified]), RoboRefIt, Where2Place, RefSpatial
  (placement/free-space pointing, no sitting found), POSA (Hassan et al. CVPR 2021, per-vertex body contact
  + semantics on PROX).
- Grabner, Gall, Van Gool "What makes a chair a chair?" (CVPR 2011): cited in AGD20K references; [unverified]
  it imagines a 3D human sitting pose on depth scans to detect sittable objects and has a small labelled
  3D-scan set; dataset availability unknown.

## Which cover non-chair sittable surfaces?

### Takeaway
ADE-Affordance (open KB with annotator additions: floor, and any object annotators flag as sittable) and the
Sitcom dataset (wherever people actually sat in TV homes) are the only verified sources with non-chair sitting
in full scenes. AGD20K covers non-chair *objects* (bed, couch, bench, boards/bikes) but as object crops.
No dataset found specifically labels ledges, steps or low walls as sittable.

### Cited Findings
- ADE-Affordance KB links `floor` to sit, and annotators could mark any KB-negative object as positive if it
  "could in fact afford an action" — [arXiv 1712.07576](https://arxiv.org/pdf/1712.07576)
- AGD20K sit-on includes bench, couch, bed, chair, skateboard, surfboard, snowboard (figure/text) — [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- Sitcom dataset: poses in 11,449 indoor scenes from 7 sitcoms, 30 pose clusters (sitting and standing
  among them) — [ar5iv 1804.03080](https://ar5iv.labs.arxiv.org/html/1804.03080)
- PROX: 12 real indoor scenes with people interacting (sitting) captured in RGB-D — [PROX site](https://prox.is.tue.mpg.de/)

### Inferences
- For ledges/steps/low walls in campus settings, the realistic path is to filter ADE-Affordance by ADE20K
  class (stairs/step, wall, railing, countertop, table, bed, ottoman, cushion, etc.) and check their sit
  labels; or curate a small hand-labelled set from our own bags.
- ADE20K's scene coverage (airport terminal, lobby, classroom, corridor categories) overlaps our deployment
  domain better than AGD20K's HICO/COCO crops.

### Gaps
- No primary-source verification of which ADE20K classes ended up sit-positive (Fig. 2 of the paper).
- Sitting/standing breakdown of sitcom poses not reported in the fetched text.

## Licenses and current availability (2025-2026)

### Takeaway
Most affordance datasets state no dataset license (only code licenses), and they inherit source-image terms
(ADE20K, HICO/COCO, TV frames). PROX and SceneFun3D are explicitly non-commercial. All are research-use
downloadable; none needs commercial use for a course project.

### Cited Findings
- ADE-Affordance: zip on Toronto project page (updated Jul 2018), no license stated; ADE20K images separate — [project page](https://www.cs.utoronto.ca/~cychuang/learning2act)
- AGD20K: repo MIT (code); dataset license not stated; images "free use license" for ego set — [GitHub](https://github.com/lhc1224/Cross-View-AG), [arXiv 2203.09905](https://arxiv.org/pdf/2203.09905)
- PAD/PADv2: Google Drive + Baidu Pan; code MIT; no dataset license — [GitHub](https://github.com/lhc1224/OSAD_Net)
- Sitcoms: single Google Drive file; no license — [project page](https://xiaolonw.github.io/affordance.html)
- PROX: register + accept license; non-commercial scientific research only — [PROX site](https://prox.is.tue.mpg.de/), [GitHub](https://github.com/mohamedhassanmus/prox)
- SceneFun3D: non-commercial research (from ARKitScenes CC BY-NC-SA 4.0) — [HF card](https://huggingface.co/datasets/seasert/SceneFun3D)
- ReasonSeg: Google Drive; Apache 2.0 per a secondary source only — [GitHub LISA](https://github.com/JIA-Lab-research/LISA), [PixelThink](https://arxiv.org/pdf/2505.23727)

### Inferences
- Google Drive / university-hosted links from 2017-2018 (ADE-Affordance, Sitcoms) may have rotted; test
  before planning around them.

### Gaps
- Link liveness not checked for any dataset. ADE20K's own current terms (registration on the MIT site) not
  re-checked. HICO-DET and 3D AffordanceNet license terms not verified.
