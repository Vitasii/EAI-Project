# Related work and the scope of this project

Primary sources were checked on 2026-11-28. This review motivates the implemented
baseline and custom experiment. The project does not claim to reproduce the
published systems or inherit their reported success rates.

## Visually grounded manipulation

Chaumette and Hutchinson describe image-based and position-based visual servo
control, including calibration, feature geometry and stability issues [1]. This
project estimates positions from a calibrated RGB camera before planning in joint
space. It does **not** implement a continuous image-error servo loop. Known cube
height and camera intrinsics make the projection tractable; occlusion, lens
distortion and height changes violate these assumptions. The relevant next step
would be repeated localization with a verified control law, rather than treating
a single initial detection as permanent ground truth.

Transporter Networks preserve spatial structure when inferring manipulation
displacements and demonstrate multi-step rearrangement [2]. This is a stronger
alternative to hand-tuned color thresholds when appearances and object layouts
vary. Our detector exploits a much narrower setting: one red and one green cube,
known size, fixed camera, small yaw variation and simple lighting. Its transparent
geometry is useful for auditing a first physical baseline; it does not establish
the generality of learned rearrangement systems.

## Learning from demonstrations and action sequences

The LfD survey organizes choices about demonstrations, representation and policy
derivation [3]. In this project the expert dataset and the real demonstration
dataset have distinct roles: privileged simulation experts establish collection
feasibility, while real RGB/proprioception demonstrations train a deployment
candidate. A successful expert is not itself evidence that a learned visual
policy generalizes.

DAgger addresses the fact that a policy's own actions change its future input
distribution [4]. This explains why held-out action error alone is insufficient:
small errors can bring a robot to observations absent from the demonstrations.
We use episode-disjoint validation and separately report actual simulation
rollouts. We have not implemented DAgger, queried a real expert during execution,
or measured the real BC policy's closed-loop success. Collecting corrections
would require additional expert interaction.

ACT combines action chunks, a conditional generative model and temporal
ensembling for low-cost bimanual hardware [5]. It is especially relevant to the
six/twelve-joint course interface and multiview RGB. Our small CNN/spatial-softmax
BC predicts eight future joint targets; it has no transformer, CVAE or temporal
ensemble and must not be called ACT. Its lower complexity permits a complete
local training/inference check. A fair ACT comparison would need the same episode
split, preprocessing, training budget and real rollout protocol.

Diffusion Policy represents visuomotor action sequences through a conditional
denoising process and uses receding-horizon execution [6]. It offers a route to
multimodal action distributions where deterministic regression averages distinct
valid plans. The present BC candidate uses deterministic Huber regression; no
diffusion model was trained. Choosing diffusion would add inference/sampling
configuration and require another physical evaluation, not just checkpoint
conversion. The course's 8GB target GPU motivates measuring actual latency.

## Transfer and task sequencing

Domain randomization varies simulated renderings to reduce the gap to real
images [7]. Our benchmark randomizes initial positions and yaw, and real BC uses
brightness augmentation. That is not comprehensive sim-to-real randomization:
camera pose/distortion, textures, dynamics and contact parameters remain largely
fixed. High simulator success therefore cannot establish hardware success.
Direct training on the provided real data is a separate route that reduces some
appearance mismatch while retaining calibration and distribution-shift risks.

SayCan grounds high-level language choices in executable skills and affordances
[8]. Its distinction between a plausible instruction sequence and feasible robot
execution motivates our custom task. We use a narrow deterministic parser for
two explicit prompt orders and physical skills, not an LLM or learned affordance
model. The custom order predicate independently rejects a correct final layout
that was reached in the wrong requested order.

## Recent generalist policy alternatives

Recent generalist alternatives also change the comparison landscape. Pi0 uses a
pretrained vision-language backbone with a flow-matching action architecture and
multi-platform robot data [9]. SmolVLA targets a smaller community-data VLA and
decouples perception/action prediction from execution through asynchronous
inference [10]. These are relevant candidates for richer prompts and affordable
hardware. Their pretrained semantics do not automatically establish compatibility
with this course's joint convention, camera mapping or reset distribution. We
have not downloaded, fine-tuned or evaluated either model, and their published
results are not evidence for this project. An eventual comparison must measure
local memory/latency, use the same real episode split and include actual robot
rollouts; the small CNN is a reproducible baseline rather than a claim of VLA
equivalence.

## Implemented custom question and comparisons

The question is deliberately specific: does estimating obstacle clearance from
RGB improve ordered dual-arm sorting under varying barrier heights? Two 14 cm
wide physical barriers have seeded heights 7-13 cm. Given known width and
calibration, the measured pixel extent estimates height by
`h_barrier = h_camera - width_world * focal_pixels / extent_pixels`. A fixed
4.5 cm margin defines the transport height. The policy receives no true obstacle
height or object poses. This is an engineering application of known projective
geometry, not a claim of a new monocular depth algorithm.

The paired fixed-height baseline and RGB-size method use identical color
localization, IK, prompt parsing, dynamics, reset distributions and seeds. Only
clearance selection differs. Report success, instruction-order compliance,
episode length, paired discordant outcomes, and Wilson intervals. Analyze
barrier-height estimation error against withheld simulator labels after rollout.
Limitations include known width, fixed camera, uniform color, geometric prior,
open-loop execution and absence of physical transfer. These experiments support
a bounded method comparison, not broad VLA or language-understanding claims.

## References

1. F. Chaumette and S. Hutchinson. **Visual Servo Control, Part I: Basic
   Approaches.** IEEE Robotics & Automation Magazine 13(4):82-90, 2006.
   [Paper PDF](https://web.mit.edu/amcp/OldFiles/drg/Chaumette_Part_I.pdf).
2. A. Zeng et al. **Transporter Networks: Rearranging the Visual World for Robotic
   Manipulation.** CoRL 2020, PMLR 155:726-747, 2021.
   [Proceedings](https://proceedings.mlr.press/v155/zeng21a.html).
3. B. D. Argall, S. Chernova, M. Veloso, B. Browning. **A Survey of Robot Learning
   from Demonstration.** Robotics and Autonomous Systems 57:469-483, 2009.
   [Author PDF](https://www.eecs.northwestern.edu/~argall/docs/09ras_argall.pdf).
4. S. Ross, G. Gordon, D. Bagnell. **A Reduction of Imitation Learning and Structured
   Prediction to No-Regret Online Learning.** AISTATS, PMLR 15:627-635, 2011.
   [Proceedings](https://proceedings.mlr.press/v15/ross11a.html).
5. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. **Learning Fine-Grained Bimanual
   Manipulation with Low-Cost Hardware.** 2023.
   [Paper and methods](https://arxiv.org/html/2304.13705v1).
6. C. Chi et al. **Diffusion Policy: Visuomotor Policy Learning via Action
   Diffusion.** RSS 2023.
   [Primary project](https://diffusion-policy.cs.columbia.edu/),
   [Paper](https://arxiv.org/abs/2303.04137).
7. J. Tobin et al. **Domain Randomization for Transferring Deep Neural Networks
   from Simulation to the Real World.** IROS 2017.
   [Paper](https://arxiv.org/abs/1703.06907).
8. M. Ahn et al. **Do As I Can, Not As I Say: Grounding Language in Robotic
   Affordances.** 2022.
   [Paper](https://arxiv.org/abs/2204.01691).
9. K. Black et al. **Pi0: A Vision-Language-Action Flow Model for General Robot
   Control.** 2024.
   [Paper](https://arxiv.org/abs/2410.24164).
10. M. Shukor et al. **SmolVLA: A Vision-Language-Action Model for Affordable and
    Efficient Robotics.** 2025.
    [Paper](https://arxiv.org/abs/2506.01844).
