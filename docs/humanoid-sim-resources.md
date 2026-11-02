# Humanoid resources: where to find robots, news and simulation assets (2026-11-02)

Two outside resources for the household simulation work (docs/household-sim.md). What is below was checked on the
date above; both sites change often.

## Cyborgs of Earth: robots, news, rankings

<https://cyborgsofearth.com/humanoids>: an independent humanoid-robotics site. Use it to see which humanoids exist,
how far each has really got, and what happened this month.

| Section | What it holds |
|---|---|
| Rankings | the monthly *Cyborg Index*, monthly movers, a capability dashboard and a side-by-side compare tool (about 40 measures) |
| Humanoids | per-robot reports, a directory, and "how they work" pages that split each robot into sensing, reasoning, action, control and learning, each marked *Named* (vendor named the model), *Partner*, *Confirmed but unnamed* or *Not disclosed* |
| Intelligence | industry reports, deployments, incidents, a Physical AI Atlas, a "ProofRoom" |
| News | research, company news, people moves, deployments, incidents; each item links its source |
| Watch, Jobs, Learn | videos and interviews; open roles and a role atlas; essays on body, brain and deployment |

Directory filters: status (has report / tracking only), morphology, evidence floor (*Reported*, *Demo*, *Validated*),
sort by newest or most signals. Every ranking claim is graded by its evidence and traced to a public source, which is
the reason to prefer it over vendor pages.

On 2026-11-02 it had full reports for 12 robots: Agibot A2, Apptronik Apollo, Boston Dynamics Atlas (electric),
Figure 03, Fourier GR-2, Kepler K2, NEURA 4NE-1, 1X NEO, Tesla Optimus, UBTech Walker S, **Unitree H2**, XPeng IRON.
**Unitree R1 and G1 had no report**, and the pages showed no prices or hand specifications. For R1/G1 specs use
Unitree's own pages and docs/unitree-r1-developer.md.

## NVIDIA SimReady: simulation-ready 3D assets

<https://docs.omniverse.nvidia.com/simready/latest/simready-central.html>: SimReady is NVIDIA's standard for 3D
assets that carry physics, not just looks. The *Central Library* is an index; the assets live on Hugging Face under
their owners.

- **Format:** OpenUSD packages with physics materials (friction per material), collision, mass, a licence and
  validation results. Many packages carry **three physics variants: PhysX (Isaac Sim), Newton, and MuJoCo**
  (`simready_usd/payloads/{PhysX,Newton,MuJoCo}/enabled.usda`), so they are not tied to Isaac Sim.
- **Find:** the Space <https://huggingface.co/spaces/nvidia/simready-central> (browse), the search endpoint
  <https://nvidia-simready-central.hf.space> (natural language), `pip install simready-search`, or Isaac Sim 6.0's
  Content Browser "Asset Search" extension.
- **Licence:** chosen per owner. NVIDIA's own set is CC-BY-4.0; some community sets are non-commercial. Check each
  package's `.metadata/LICENSE.txt` before using it in anything we ship.

Sets that matter for an apartment (Hugging Face datasets, checked 2026-11-02):

| Dataset | Licence | What's useful |
|---|---|---|
| `nvidia/simready-assets` | CC-BY-4.0 | 2,677 assets. Household: `bedding_a01`, `bed_hospital_standard_a01/a02`, `table_bedside_b01`, `lamp_table_bedside_a01`, `sofa_soft_b01-03`, `appliance_dishwasher_a01`, `fixture_counter_a01`, `fixture_sink_basin_a01`, `facilitySystem_kitchenette_module_a01`, kitchenware (bowls, mugs, pans, kettles, knives, cutting boards), `cleaning_cloth_a01/a02`, `cleaning_sponge_*`, `cleaning_towel_a01`, microfiber towels, `bucket_mop_a01`, `serviceTool_vacuum_cleaner_a01/b01`, toilet and bathroom sink |
| `imagineio/PhysicalAI-SimReady-Homes` | CC-BY-NC-4.0, gated | whole apartment layouts (e.g. `scandinavian_3bed`: floor plan, scene graph) |
| `imagineio/PhysicalAI-SimReady-Kitchens-v1/v2`, `Aperdata-tech/Aperdata-SimReady-Kitchen-01` | see card | kitchens |
| `Yootta/World-SimReady-Home` | CC-BY-NC-SA-4.0, gated | home scenes |
| `nvidia/PhysicalAI-SimReady-Warehouse-01` | see card | warehouse (not for us) |

**The bedding and cloths are rigid.** `bedding_a01`'s MuJoCo payload is a fixed mesh with fabric friction materials
(sheet, blanket, pillow), not a deformable cloth. They are good furniture and props; a sheet the robot can pull,
spread or fold has to be simulated as cloth separately (MuJoCo `flexcomp`, docs/household-sim.md).

## Robot models and the manufacturer's software

| What | Where | Licence | Notes |
|---|---|---|---|
| Unitree's MuJoCo simulator + SDK bridge | `unitreerobotics/unitree_mujoco` (`simulate_python/unitree_sdk2py_bridge.py`) | BSD-3 | robots: a2, as2, b2, b2w, **g1** (23/29 dof), go2, go2w, h1, h1_2, h2, **r1** (`R1_C++.xml`: the full R1, 7-joint arms, 3-joint waist, **no hands**; the same file is in `sim/mujoco-web`). The sim speaks the robot's DDS topics (`rt/lowcmd`, `rt/lowstate`), so code written against `unitree_sdk2` runs unchanged |
| G1 with hands (MuJoCo) | `google-deepmind/mujoco_menagerie/unitree_g1/g1_with_hands.xml` | BSD-3 (Unitree's) | DeepMind's cleaned copy of Unitree's `g1_29dof_rev_1_0` with three-finger hands |
| G1 policies | `unitreerobotics/unitree_rl_lab` (`deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx`) | Apache-2.0 | 29-joint walking policy; also mimic (dance) policies |
| G1/H1 legs policies | `unitreerobotics/unitree_rl_gym` (`deploy/pre_train/`) | BSD-3 | 12-joint legs, MuJoCo deploy script |
| G1 + Dex3/Inspire hands in Isaac Lab | `unitreerobotics/unitree_sim_isaaclab` | no licence stated | Unitree's own; pick-and-place tasks, DDS bridge; needs an NVIDIA GPU (Isaac Sim) |
| R1 policies (our copies) | `~/.cache/r1ai/policy-packs` | Unitree's | never in git (docs/community-firmware-and-sim.md) |
