# Household datasets, models and simulators for bed-making and cleaning (2026-11-02)

Newer research (2026-11-11): [NVIDIA GEAR and Human-1M](nvidia-gear-research.md), including release/licence boundaries,
[skill discovery](robot-skill-discovery.md) and [our capture-format audit](avp-linen-data-plan.md). The dated catalogue below is retained as historical evidence.

What exists that we can learn from or use to make a Unitree G1 or R1 strip and make a bed, handle sheets, duvet
covers and pillowcases, and clean a home, in MuJoCo first (docs/household-sim.md). Everything below was checked on
the date above, against the Hugging Face API (`meta/info.json`, `meta/tasks.parquet`, repo size), GitHub READMEs and
the project pages. Hours are computed as frames ÷ fps ÷ 3600. "Unknown" means the source does not say.

**Short answer.** Real humanoid bed-making data exists: Unitree's own WBT datasets have about 700 episodes (4.8 h)
of a teleoperated G1 spreading and straightening a duvet on a real bed, plus pillow and "bed clothes to laundry"
tasks, Apache-2.0, LeRobot v3.0. They are recorded with **five-finger BrainCo or Inspire hands, not Dex3**. Unitree's
13 Dex3 datasets are all table-top pick and place; none touch cloth. **Nobody has published data of a duvet going
into its cover or a pillow into its case**, for any robot. Kitchens: RoboCasa is MuJoCo-native and has a G1 with a
three-finger gripper, but pins MuJoCo 3.3.1, so it needs its own environment; its scenes can be exported as MJCF.

## Robot learning datasets (Unitree and general)

| Name | What it holds | Robots | Tasks relevant to us | Size | Licence | Format | How we could use it |
|---|---|---|---|---|---|---|---|
| [Unitree datasets on HF](https://huggingface.co/unitreerobotics) (205 repos) | Teleoperated demos, one task per repo | G1 (Dex1 gripper, Dex3, BrainCo, Inspire), R1 (Dex1), Z1 arms | see the rows below and the next table | 100K–10M frames per repo | Apache-2.0 (every dataset repo) | LeRobot v3.0 in all 29 repos checked, except `G1_Dex1_Fold_Towel` (v2.1) | Index; pick per task |
| `G1_Dex3_*` (13 repos, e.g. [ToastedBread](https://huggingface.co/datasets/unitreerobotics/G1_Dex3_ToastedBread_Dataset)) | Table-top pick, place, pour, stack: apple, bottle, charger, doll, gum, snack, tissue, toast, blocks, camera packaging | G1 + Dex3 (our hand) | none on cloth; `PickTissue` is the nearest | 3,152 episodes, 2,587,515 frames, 24.0 h; e.g. PickTissue 3.1 GB | Apache-2.0 | LeRobot v3.0, state/action 28-dim, 2 head cameras, 30 fps | Only Dex3 data that exists: grasp poses and finger closure ranges for our simulated hand |
| [UnifoLM WBT collection](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset) (`G1_WBT_*`, 55 repos) | Whole-body teleop (legs, waist, arms, hands, base pose, base velocity command) in real rooms | G1 + BrainCo Revo2 or Inspire hands (6 channels per hand), one Dex1 | bed, pillow, laundry, wiping, dishwasher, living-room tidying (next table) | typically 100–300 episodes, 4–18 GB each | Apache-2.0 | LeRobot v3.0, AV1 480×640 30 fps, head stereo + 2 wrist (+IR) cameras; state split into `lower_body` [15], `left_arm`/`right_arm` [7], `hand_state` [12], EE poses, `base_command` [4] | Joint trajectories of a G1 doing housework while standing and stepping: replay in our MuJoCo G1 for reach, timing and balance |
| [HIW-500](https://huggingface.co/datasets/BitRobot/HIW-500-LeRobot) (BitRobot, Hugging Face, Unitree, 2026-06-25) | Whole-body teleop in 12 real homes (Southeast Asia); 161 subtask labels, 148K+ subtask annotations | G1 29-DoF; hand type not stated (action has VR trigger/squeeze) | 11 tasks: clean up the room, clothes washing, hang hanger, hang keys, kitchen organization, move the pillow to the sofa from floor, trash to bin, restocking fridge, setting the table, sweep floor, building children table. **No bed-making** | 23,743 episodes, 40,839,947 frames = 378 h (card says "500+ hours"); 2.15 TB LeRobot, ~10 TB raw | CC-BY-4.0 | LeRobot v3.0 (head 480×1280 stereo, 2 wrist), raw ROS bag/MCAP in [HIW-500](https://huggingface.co/datasets/BitRobot/HIW-500) | Largest real-home humanoid set; sweeping and room tidying; pre-training scale, too big to download whole |
| [LeRobot](https://github.com/huggingface/lerobot) v0.6.1 | Library: dataset format, training (ACT, Diffusion, pi0/pi0.5, GR00T N1.7, SmolVLA, …), sim eval | G1 is a supported robot | — | — | Apache-2.0 | defines LeRobotDataset v3.0 | The common loader for every dataset here |
| [unitree_lerobot](https://github.com/unitreerobotics/unitree_lerobot) | Unitree's LeRobot fork (commit `0878c68`): conversion, replay, deployment, pi0.5 and GR00T | G1 + Dex1/Dex3/BrainCo/Inspire | — | — | NOASSERTION on GitHub | LeRobot v2.0+ | Train ACT/Diffusion on the Dex3 or WBT sets; replay a dataset on a robot or in Isaac Lab |
| [Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment), [DROID](https://github.com/droid-dataset/droid) | 1M+ episodes, 22 embodiments; 76K trajectories in 564 scenes | arms | general table-top | large | see each | RLDS | Background pre-training only; no humanoids |
| [Robot Learning in Homes](https://github.com/lerrel/home_dataset) (Gupta et al. 2018) | 28,874 grasp attempts, 18.6 % success, RGB + depth per attempt | low-cost arm on a mobile base | grasping in homes | ~30 GB full, 1.2 GB sample, 5.3 GB patches | none stated | jpg + Python 2 pickle | Not worth it now: old, grasp-only |

## Humanoid and bimanual cloth, bed-making and cleaning

Frames from three bed datasets (head camera, 5, 12 and 20 s into the first video file) show a G1 with BrainCo hands
gripping the edge of a white duvet (already in its cover) and a flat sheet, pulling it across a double bed and
straightening it; pillows are already in their cases. Three frames per dataset, so this does not rule out other
sub-steps, but the task strings are only "Make the bed", "Make the bed neatly" and "Making the bed."

| Name | What it holds | Robots | Tasks relevant to us | Size | Licence | Format | How we could use it |
|---|---|---|---|---|---|---|---|
| [G1_WBT_Brainco_Make_Bed](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Make_Bed) | "Make the bed" | G1 + BrainCo | spreading duvet/sheet | 200 ep, 120,324 frames, 1.11 h, 4.49 GB | Apache-2.0 | LeRobot v3.0 WBT (+ wrist IR) | Primary reference for our spread-sheet step |
| [G1_WBT_Brainco_Make_The_Bed](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Make_The_Bed) | "Make the bed neatly" (hotel-style room) | G1 + BrainCo | spreading and squaring a duvet | 300 ep, 206,992 frames, 1.92 h, 7.44 GB | Apache-2.0 | LeRobot v3.0 WBT | The worked example in UnifoLM-WLA's fine-tuning docs |
| [G1_WBT_Brainco_Tidy_The_Bed](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Tidy_The_Bed) | "Making the bed." | G1 + BrainCo | duvet and pillows | 200 ep, 194,275 frames, 1.80 h, 7.95 GB | Apache-2.0 | LeRobot v3.0 WBT | As above, a third room |
| [..._Tidy_The_Bed_And_Pick_Cloth_On_Bed_And_Put_In_Laundry](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Tidy_The_Bed_And_Pick_Cloth_On_Bed_And_Put_In_Laundry) | bed, then clothes to laundry basket | G1 + BrainCo | long-horizon bed + laundry | 187 ep, 165,329 frames, 1.53 h, 7.27 GB | Apache-2.0 | LeRobot v3.0 WBT | Sequencing of two sub-tasks |
| `G1_WBT_{Brainco,Inspire}_Pick_Cloth_On_Bed_And_Put_In_Laundry` ([BrainCo](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Pick_Cloth_On_Bed_And_Put_In_Laundry)) | "Pick up bed clothes into laundry basket." | G1 + BrainCo / Inspire | closest to our strip-bed step | BrainCo 200 ep, 1.54 h, 7.02 GB; Inspire 200 ep, 1.82 h, 9.18 GB | Apache-2.0 | LeRobot v3.0 WBT | Compare with our sheet-to-basket run (reach, carry, steps) |
| `G1_WBT_Brainco_Pickup_Pillow` ([link](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Pickup_Pillow)), `G1_WBT_Inspire_Pickup_Pillow_MainCamOnly` | "Pick up the pillow and place it on the sofa" | G1 + BrainCo / Inspire | pillow handling (not into a case) | BrainCo 300 ep, 1.65 h, 8.87 GB; Inspire 5.5 GB | Apache-2.0 | LeRobot v3.0 (Inspire one: no `info.json` found) | Pillow grasps |
| Other `G1_WBT_*` cleaning | `Inspire_Clean_Living_Room` ("Wipe the table with a cloth and put it in the basket", 200 ep, 1.79 h, 13.7 GB), `Brainco_Put_Sink_Towel` (200 ep, 3.36 h, 18.5 GB), `Hang_Up_Clothes`, `Put_Clothes_Into_Washing_Machine`, `Laundry_Basket_Washer`, `Put_Plate_Into_Dishwasher` | G1 + BrainCo / Inspire | counter wiping, towels, laundry, dishwasher | 100K–1M frames each | Apache-2.0 | LeRobot v3.0 WBT | Kitchen and laundry references |
| [G1_Dex1_FoldTowel](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_FoldTowel), [G1_Dex1_Fold_Towel](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Fold_Towel), [G1_Dex1_Wipe_Table](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Wipe_Table) | towel folding at a table; wiping water with a rag | G1 + Dex1 two-finger gripper | towel fold, wipe | FoldTowel 1,053 ep, 7.54 h, 28.8 GB; Fold_Towel 200 ep, 2.88 h, 10.8 GB (v2.1); Wipe_Table 930 ep, 3.18 h, 18.2 GB | Apache-2.0 | LeRobot v3.0 / v2.1 | Most towel-folding data on a G1; gripper, not hand |
| [R1_Dex1_Fold_Towel](https://huggingface.co/datasets/unitreerobotics/R1_Dex1_Fold_Towel) | "Fold the towel" | R1 (`Unitree_R1_A7_Dex1`) + Dex1 | the only R1 cloth data | 29 ep, 28,850 frames, 0.27 h, 1.43 GB | Apache-2.0 | LeRobot v3.0, state/action 16-dim, 4 cameras | R1 arm reach and posture while folding; too small to train on |
| [Z1_Dual_Dex1_FoldClothes](https://huggingface.co/datasets/unitreerobotics/Z1_Dual_Dex1_FoldClothes_Dataset) | clothes folding | two Z1 arms | folding | 83 ep, 2.71 h, 6.21 GB | Apache-2.0 | LeRobot v3.0, 14-dim | Bimanual folding strategy only |
| [XRZero-G0-3K](https://huggingface.co/datasets/x-square-robot/XRZero-G0-3K) ([paper 2604.13001](https://arxiv.org/abs/2604.13001), [repo](https://github.com/X-Square-Robot/XRZero-G0)) | Robot-free demos: a person with a VR headset, top camera and two handheld grippers. Paper: 2,000 h, 3,000 tasks; HF holds 20 task folders | none (transfers zero-shot to a dual-gripper robot per the paper) | `fold_towel` (48 ep), `put_the_towel_on_hook` (270), `soak_and_clean_spilled_liquid_with_sponge` (182), `white_sock_picking` (147) | 34.0 GB on HF | **unknown** (no card, no repo licence) | LeRobot v3.0, 14-dim, 3 cameras | Idea, not data: cheap human-held-gripper collection mixed 10:1 with robot data |
| [lerobot/full_folding](https://huggingface.co/datasets/lerobot/full_folding), [high_quality_folding](https://huggingface.co/datasets/lerobot/high_quality_folding) | "Fold the T-shirt properly" | OpenArm bimanual | garment folding | 5,688 ep, 130.8 h, 486 GB; 1,200 ep, 30.1 h, 90.2 GB | Apache-2.0 | LeRobot v3.0, 16-dim, 720p | Largest open folding sets; arms, not humanoid |
| [lerobot/xvla-soft-fold](https://huggingface.co/datasets/lerobot/xvla-soft-fold) | "fold the cloth" | Franka | cloth folding | 1,542 ep, 39.6 h, 53.6 GB | Apache-2.0 | LeRobot v3.0, 20 fps | Same |
| [lerobot/aloha_static_towel](https://huggingface.co/datasets/lerobot/aloha_static_towel), [unitreeh1_fold_clothes](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes) | towel; "Fold the sweatshirt." | ALOHA; Unitree H1 | folding | 50 ep, 0.14 h, 0.59 GB; 38 ep, 0.11 h, 0.97 GB | Apache-2.0 | LeRobot v3.0, 50 fps | Small test sets for a training pipeline |
| [openpi](https://github.com/Physical-Intelligence/openpi) π0-ALOHA-towel | Model checkpoint, fine-tuned on Physical Intelligence's internal ALOHA data; "can fold diverse towels 0-shot on ALOHA" | ALOHA | towel folding | inference > 8 GB GPU, LoRA > 22.5 GB, full > 70 GB | Apache-2.0 (code) | JAX/PyTorch | Only open folding policy; their laundry data is not released |
| [BEHAVIOR-1K](https://behavior.stanford.edu/) task defs [`making_the_bed-0`](https://behavior.stanford.edu/knowledgebase/tasks/making_the_bed-0.html), [`changing_sheets-0`](https://behavior.stanford.edu/knowledgebase/tasks/changing_sheets-0.html) | BDDL goals: blanket overlaid on bed and pillow on bed; old sheet to floor, new sheet overlaid on bed. Sheet synset marked "Planned" | any (OmniGibson) | exactly our task, as a goal spec | 17 matching scenes each | MIT (repo) | BDDL | Copy the goal predicates for our success checks. **Not in the 2026 challenge demos** (next table) |
| Seita et al. [bed-making](https://arxiv.org/abs/1809.09810), Laskey et al. [DART bed-making](https://arxiv.org/abs/1711.02525) | Blanket-coverage bed-making from depth images: 92 % coverage over 193 beds; 96 % with 50 demos | Toyota HSR, Fetch | pulling a blanket to cover a bed | small, not on HF | unknown | — | Coverage metric (fraction of mattress covered) for our spread-sheet score |
| [Household Cloth Object Set](https://www.iri.upc.edu/groups/perception/ClothObjectSet) (UPC, RA-L 2022) | Benchmark set of real cloth items, RGB-D; lists bed making and pillowcase fitting among its tasks | any | bed making, pillowcase | unknown | unknown | — | Physical cloth sizes and task protocols; not read in full |
| [GarmentLab](https://arxiv.org/abs/2411.01200) (NeurIPS 2024), [DexGarmentLab](https://arxiv.org/abs/2505.11032) (NeurIPS 2025) | Cloth simulation benchmarks: 20 tasks / 15 scenarios, ClothesNet garments (DexGarmentLab: 2,500+ garments, 8 categories), dexterous bimanual hands, automatic demo generation | sim hands and grippers | garment folding, hanging | unknown | unknown (not checked) | Isaac Sim | If MuJoCo flex cloth fails: the reference for cloth in Isaac Sim with hands |

## Home layouts and object datasets

| Name | What it holds | Robots | Tasks relevant to us | Size | Licence | Format | How we could use it |
|---|---|---|---|---|---|---|---|
| [Robot@Home](https://mapir.isa.uma.es/robothome-dataset/) / [Robot@Home2](https://github.com/goyoambrosio/RobotAtHome2) ([Zenodo](https://doi.org/10.5281/zenodo.7811795)) | 5 real apartments, 36 rooms, 81 sequences (~75 min), 87K+ observations (69K+ RGB-D at 320×240, 18K+ laser scans), 72 reconstructed 3D scenes, 41 2D maps, ~1,900 labelled objects in 157 categories | wheeled robot, 4 RGB-D + 2D laser | real apartment geometry, room labels | 12.5 GB files + 0.52 GB SQLite db | CC-BY-4.0 (Zenodo); package MIT | SQLite + png + plain-text point clouds | Real room sizes and furniture placement. **Point clouds, not meshes**: needs wall extraction (Sigma-FP) or hand-modelling to become MuJoCo geoms |
| [Sigma-FP](https://mapir.isa.uma.es/sigma-fp-3d-floor-plan-reconstruction/) ([code](https://github.com/MAPIRlab/Sigma-FP)) | Method: RGB-D sequence → 3D walls with doors and windows | wheeled robot | floor plans from our own RGB-D walk | — | none stated | ROS package; output format not stated | Only if we scan a real apartment with the robot's camera |
| [HouseExpo](https://github.com/TeaganLi/HouseExpo) | 35,126 2D floor plans, 252,550 rooms with category labels | — (2D sim for SLAM) | apartment layouts | small (json.tar.gz in repo) | MIT (repo) | JSON: wall vertices in metres + room bounding boxes | Easiest path to many layouts: extrude each wall segment to a MuJoCo box. Caveat: derived from SUNCG, which its owners withdrew; check provenance before anything we ship |
| [OpenSmartHomeData](https://github.com/TechnicalBuildingSystems/OpenSmartHomeData) | One real flat (Fraunhofer IBP, Nürnberg) as IFC and Revit models, plus room sensor time series | — | one realistic apartment | `04_Flat.ifc` 263 KB | CC BY-SA 4.0 | IFC, Revit, RDF/TTL, CSV | IFC → mesh with IfcOpenShell → MuJoCo; share-alike applies to the derived scene |
| [NVIDIA SimReady](humanoid-sim-resources.md) | Furniture, bedding (rigid), cleaning props; some whole-home sets | — | bed, counter, sink props | see that doc | CC-BY-4.0 (NVIDIA set); NC for some home sets | OpenUSD with MuJoCo payloads | Already our prop source |
| [Kairos-HomeWorld](https://kairos-homeworld.github.io/) (Daxiao Robotics, ECCV 2026, [arXiv 2606.06390](https://arxiv.org/abs/2606.06390)) | Text prompt → floor plan → furnished whole-home scene; trained on ~300K real floor plans; 5K scenes "to be released" | — | apartment layouts | — | unknown | not stated | Watch: code and data both "coming soon" on 2026-11-02 |
| [HomeObjects-3K](https://platform.ultralytics.com/ultralytics/datasets/homeobjects-3k) (Ultralytics) | 2,686 images (2,283 train, 403 val), 22,275 annotations, 12 classes (names not shown on the page) | — | object detection indoors | 769.9 MB | AGPL-3.0 | YOLO detection | Not for sim; AGPL would bind any model we ship |
| [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2021) | 100 h head-mounted video in 45 kitchens, ~90K action segments, 97 verbs, 300 nouns | none (people) | kitchen activity | ~740 GB–1.1 TB | CC BY-NC 4.0 | video + CSV | Human wiping/washing motion only; non-commercial |

## Simulation frameworks, benchmarks and models

| Name | What it holds | Robots | Tasks relevant to us | Size | Licence | Format | How we could use it |
|---|---|---|---|---|---|---|---|
| [RoboCasa / RoboCasa365](https://github.com/robocasa/robocasa) v1.0.1 ([site](https://robocasa.ai/)) | MuJoCo kitchens: 2,500 pretraining + 10 target scenes, each a (layout, style) pair; 456 fixtures in 16 categories (cabinets, drawers, appliances, sinks); 3,200+ objects in 150+ categories (Objaverse 1.0, Lightwheel, Luma AI-generated); 365 tasks | default PandaOmron (Franka on a mobile base); robosuite has GR1 (fixed lower body / floating body); RoboCasa defines spawn offsets for `G1`, `G1FloatingBody`, `G1FixedLowerBody`; the G1 model with `g1_three_finger_gripper` is in [robosuite_models](https://github.com/ARISE-Initiative/robosuite_models) (MIT) | counter/sink tasks, kitchen layouts | assets ~10 GB; 2,200+ h demos (482 h human pretrain, 1,615 h MimicGen, 193 h target) | code MIT; assets and datasets CC BY 4.0 | MJCF; datasets in LeRobot format | Kitchen scenes for our counter-wiping task (details below) |
| [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) / OmniGibson | 1,000 activities, 50 interactive scenes, 10,000+ objects; 2026 challenge: [20,000 demos](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos), 100 tasks, 210,916,774 frames (1,953 h), 3.27 TB | `R1Pro` (Galaxea R1 Pro, not the Unitree R1) | `tidying_bedroom`, `scrubbing_bathroom_floor`, `sweeping_garage`, … ; **no bed-making among the 100** | 3.27 TB demos, 1.44 TB raw | MIT (repo and HF datasets) | Isaac Sim; LeRobot v3.0 (customised) | Task definitions and success predicates; whole-home scenes; would need Isaac Sim, not MuJoCo |
| [UnifoLM-WLA-1.0](https://github.com/unitreerobotics/unifolm-wla) ([Base](https://huggingface.co/unitreerobotics/UnifoLM-WLA-1.0-Base), 2026-09-28) | 6B humanoid foundation model; unified 54-dim action / 60-dim state with masks; fine-tune and LoRA code | G1 Dex1 and G1 WBT (BrainCo/Inspire) | its fine-tune docs use `G1_WBT_Brainco_Make_The_Bed` | default config fits one 24 GB GPU (action expert, VLM frozen) | Apache-2.0 | LeRobot v3.0 input | The model to fine-tune on the bed data; Dex3 is not one of its configs (`unitree_base` = Dex1, `unitree_fullbody_base` = WBT) |
| [UnifoLM-VLA-0](https://github.com/unitreerobotics/unifolm-vla) ([VLA-Base](https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base), [VLM-Base](https://huggingface.co/unitreerobotics/UnifoLM-VLM-Base)) | VLA trained on 12 G1 Dex1 datasets incl. Fold_Towel and Wipe_Table | G1 Dex1 | towel, wiping | CUDA 12.4 | **CC BY-NC-SA 4.0** (model card) | needs LeRobot v2.1 → HDF5 → RLDS | Non-commercial; skip unless WLA fails |
| [UnifoLM-WMA-0](https://github.com/unitreerobotics/unifolm-world-model-action) | World-model + action; Base on Open-X, Dual on 5 Unitree sets (Z1, G1 Dex1) | Z1, G1 Dex1 | none on cloth | — | HF tag apache-2.0, model card text **CC BY-NC-SA 4.0** (conflict) | LeRobot v2.1 → own h5 | Not for us now |
| [UnifoLM-ER-1](https://huggingface.co/unitreerobotics/UnifoLM-ER-1) (4B, on Qwen3-VL-4B) | Spatial/embodied reasoning VLM (pointing, 3D detection, trajectories) | — | "where is the pillow / corner of the sheet" | 4B | Apache-2.0 | HF transformers | Pointing at sheet corners for the grasp planner |
| [ACE-Brain-0](https://github.com/DAXIAORobotics/ACE-Brain-0), [-0.5](https://github.com/DAXIAORobotics/ACE-Brain-0.5), [-0.6](https://github.com/DAXIAORobotics/ACE-Brain-0.6) (Daxiao Robotics) | Embodied VLMs: 8B (0, 0.5) and 9B (0.6, on Qwen3.5-9B, ~1.5M grounding samples); 0.5 adds planning, action and progress estimation (LIBERO 98.2 %) | — | spatial grounding, progress estimation | 8–9B | repos: 0 Apache-2.0, 0.5 none, 0.6 Apache-2.0; HF weights did not resolve publicly from the API | HF transformers | Progress/"is the bed made?" judge; no household or cloth data |
| [unitree_sim_isaaclab](https://github.com/unitreerobotics/unitree_sim_isaaclab) | Unitree's Isaac Lab tasks, G1 with Dex1/Dex3/Inspire | G1 | pick-place only | — | NOASSERTION | Isaac Lab | GPU fallback if MuJoCo cloth is too slow |
| [GR00T](https://github.com/NVIDIA/Isaac-GR00T) N1.6/N1.7 | NVIDIA VLA; `UNITREE_G1` is a registered embodiment; community G1 fine-tunes exist | G1 | none on cloth | — | not checked | GR00T-flavoured LeRobot v2 | Alternative to WLA via `unitree_lerobot` |

### RoboCasa with our MuJoCo 3.17 setup (question d)

- **Versions clash.** RoboCasa 1.0.1 pins `mujoco==3.3.1` and `numpy==2.2.5`; robosuite (master) requires
  `mujoco>=3.3.0,<3.10` ("3.10 changed mj_fullM signature; breaks controllers"). Our household sim runs MuJoCo
  3.17.0 (`sim/household/.venv`). RoboCasa cannot live in our environment; install it in its own conda env
  (`conda create -n robocasa python=3.11`, robosuite master, `pip install -e .`, then
  `python -m robocasa.scripts.download_kitchen_assets`, ~10 GB).
- **Use the scenes, not the framework.** Kitchens are MJCF assembled from a layout (floor plan of fixtures) and a
  style (textures, handles, appliance types). Build a scene in the RoboCasa env, write out the composed model
  (robosuite's `env.model.get_xml()`), copy the referenced fixture and object mesh folders, and load that XML in our
  3.17 sim with our own G1/R1. Not tried yet; expect to fix attributes removed between 3.3 and 3.17.
- **Robots.** RoboCasa's G1 is an arm-and-hand manipulator with a floating or fixed lower body (by its names
  `G1FloatingBody`, `G1FixedLowerBody`): no walking or balance. Our walking policies and Unitree's models stay ours;
  RoboCasa contributes rooms and objects. Its three-finger G1 gripper model (robosuite_models, MIT, last change
  2024-10-30) is a second Dex3 model to compare with Unitree's.
- **Tasks.** RoboCasa's tasks are scripted in Python against robosuite; their success checks (object on counter, in
  sink, door open) are worth copying as ideas. Its 2,200 h of demos are for a Franka on a mobile base, not a humanoid.
- **Licence.** Code MIT, assets and datasets CC BY 4.0 per the README; the objects come from Objaverse 1.0 (per-object
  licences in Objaverse), Lightwheel and Luma; check per object before shipping anything.

## Lists and indexes

| Name | What it holds | How we could use it |
|---|---|---|
| [Hugging Face: unitreerobotics](https://huggingface.co/unitreerobotics) and its collections (WBT, Dex1, Brainco, R1 Dex1, WLA-1.0, UniBot-V1 challenge) | All Unitree data and models | Check monthly; the WBT set grew on 2026-09-30 and 2026-10-14 |
| [awesome-open-source-robotics](https://github.com/Growbotics-AI/awesome-open-source-robotics) | Curated list; datasets section has only Open X-Embodiment and DROID; simulators include MuJoCo, ManiSkill, Isaac; links Assistive Gym and SOFA | Low value for us |
| [awesome-robotics-datasets](https://github.com/mint-lab/awesome-robotics-datasets) (last push 2021) | SLAM, driving and indoor-mapping datasets | Nothing for manipulation or cloth |
| [10 open-source robotics datasets](https://analyticsindiamag.com/ai-trends/10-open-source-datasets-to-learn-robotics) (Analytics India Mag) | Pushing, grasping, YCB, Robot@Home, Fukuoka, … | Only Robot@Home is relevant |
| [Open Robotics](https://www.openrobotics.org/), [osrf on GitHub](https://github.com/osrf) | ROS, Gazebo, Open-RMF, ros-controls; docker images, demos | No datasets or household sims; ros-controls can drive MuJoCo |

## What to use first

1. **Download `G1_WBT_Brainco_Make_The_Bed` (7.4 GB) and `G1_WBT_Brainco_Pick_Cloth_On_Bed_And_Put_In_Laundry`
   (7.0 GB).** Replay the recorded leg, waist and arm joints (30 fps) on our MuJoCo G1 with our cloth on the bed. This
   gives real reach, stance width, step pattern and timing for "spread a duvet" and "strip and carry" to compare
   against our scripted runs, and shows where the G1 must step along the bed. The hand channels (6 per hand, BrainCo)
   must be mapped to Dex3 (7 joints per hand) by hand: open/close per finger group.
2. **Fine-tune UnifoLM-WLA-1.0-Base on the three bed datasets** (Make_Bed, Make_The_Bed, Tidy_The_Bed: 700 episodes,
   4.8 h, ~20 GB) on a rented 24 GB+ GPU, following its `train_action_expert` doc. Apache-2.0. It is image-conditioned
   on real camera views, so in sim it is a research step, not a drop-in; first check open-loop action error on held-out
   episodes.
3. **Score our sheet steps with existing definitions:** BEHAVIOR's `changing_sheets-0` (old sheet off the bed, new
   sheet overlaid) and `making_the_bed-0` (blanket overlaid, pillow on bed) as pass/fail, plus Seita et al.'s blanket
   coverage fraction as the continuous score.
4. **Kitchen: export 2–3 RoboCasa kitchens to MJCF** from a separate conda env and load them with our G1 for the
   counter-wiping task; use `G1_WBT_Inspire_Clean_Living_Room` and `G1_Dex1_Wipe_Table` as motion references.
5. **Apartment layout: one realistic flat from OpenSmartHomeData's IFC** (CC BY-SA) or a handful of HouseExpo plans
   extruded to walls, so the robot walks real distances and doorways between bedroom and kitchen.
6. **Keep duvet-into-cover and pillow-into-case as a documented negative.** No dataset, model or simulator benchmark
   found covers them; only the UPC cloth set names pillowcase fitting as a task.

## Not useful / could not read

| Source | Why |
|---|---|
| [sciencedirect S2352711023001863](https://www.sciencedirect.com/science/article/pii/S2352711023001863), [researchgate Robot@Home](https://www.researchgate.net/publication/315061540_RobotHome_a_robotic_dataset_for_semantic_mapping_of_home_environments), [dl.acm 10.1177/0278364917695640](https://dl.acm.org/doi/10.1177/0278364917695640), [mdpi Sensors 22/21/8109](https://www.mdpi.com/1424-8220/22/21/8109) | HTTP 403. The first three are the Robot@Home / Robot@Home2 papers, covered from the GitHub README, MAPIR page and Zenodo record; the MDPI paper was not identified |
| [ofweek article](https://robot.ofweek.com/2026-06/ART-8321203-8220-30689838.html) | Chinese text came back mis-encoded; readable parts describe Kairos-HomeWorld (covered above via its project page) |
| [Baidu Baike ACE-Brain-0.5](https://baike.baidu.com/en/item/ACE-Brain-0.5/4888343) | Read; no household or cloth data, no links; covered via the GitHub repos |
| [inforcapital: Daxiao Robotics](https://inforcapital.com/companies/daxiao-robotics/) | Company profile (founded 2025, angel rounds 2026-02 and 2026-06); no datasets |
| [robotics.growbotics.ai](https://robotics.growbotics.ai/) | JavaScript-only page; used its GitHub list instead |
| [unidata robotic household activities](https://unidata.pro/datasets/robotic-household-activities/) | Commercial (price on request); 1,000 h of people doing cleaning, laundry folding, dishwashing with head video + 7 IMUs; no robot data, no bed-making |
| HomeObjects-3K, EPIC-KITCHENS-100 | Detection images (AGPL-3.0) and egocentric human video (CC BY-NC); not simulation inputs |
| AgiBot World, Galaxea Open-World | Not opened; search results (aggregators only) give CC BY-NC-SA 4.0 and no confirmed bed or cloth tasks |
| [Robot Learning in Homes](https://github.com/lerrel/home_dataset), Robot@Home laser/RGB-D for learning | Old grasp/mapping data; no manipulation of cloth |
| UnifoLM-VLA-0, UnifoLM-WMA-0 | Usable code, but non-commercial model licence and no cloth-on-bed training |
