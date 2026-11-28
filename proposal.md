# Hackathon: Insulate the Wall
## Technical proposal and implementation handoff

### 1. Challenge overview

**Partner:** OIKOS (Bien-Zenker, Hanse Haus)  
**Robot:** Unitree G1 EDU  
**Duration:** 48 hours  
**Team size:** Up to five people

The objective is to teach a humanoid robot to perform one or more steps of insulating a timber-frame wall with flexible insulation material, such as mineral wool or wood fibre.

The wall mock-up is positioned horizontally on an assembly table, rather than vertically.

**Required deliverables:**
- At least one insulation step performed on physical hardware.
- Repeatable execution over several trials.
- Quantitative measurement of insulation fill quality.

**Constraints:**
- One physical G1 shared between three teams.
- Teleoperation availability is uncertain.
- No existing task-specific demonstration dataset.
- Provided simulation environments do not contain the wall or insulation.
- The provided Isaac Sim environment uses grippers rather than the physical robot's hands.
- Limited development and hardware testing time.

The exact hand model, robot DoF configuration, available sensors and permitted control interfaces must be confirmed on site.

---

## 2. Proposed task

Rather than attempting the entire insulation process, we propose focusing on **autonomous insulation placement, adjustment and quality correction**.

An initial piece of insulation is placed loosely or partially inside the timber cavity. The robot then:

1. Observes the cavity and insulation.
2. Detects gaps, protrusions and incorrectly fitted regions.
3. Selects an appropriate manipulation action.
4. Executes the action using one or both hands.
5. Reassesses fill quality.
6. Repeats until the desired quality is reached.

Possible manipulation primitives include:

- Downward pressing.
- Lateral spreading.
- Edge tucking.
- Bimanual compression and insertion.
- Local repositioning.

This avoids requiring complex grasping, locomotion or individual finger control during the initial implementation. If time permits, the system can be extended to picking up and inserting pre-cut insulation.

The proposed task directly addresses the jury's criteria for deformable material handling, repeatability, fill quality and industrial applicability.

---

## 3. Proposed system architecture

```text
             RGB-D camera
                   |
                   v
          Geometry extraction
       - Wall coordinate frame
       - Insulation occupancy
       - Surface height map
                   |
                   v
         Manipulation policy
       - Heuristic baseline
       - RL policy (PPO / SAC)
                   |
                   v
      Parameterized motion primitives
         Press / Spread / Tuck
                   |
                   v
      Cartesian inverse kinematics
                   |
                   v
       Safety and joint controller
                   |
                   v
              Unitree G1
                   |
                   v
         Fill quality assessment
                   |
                   +---- Feedback to policy
```

The architecture separates material manipulation decisions from robot-specific control.

This allows us to train and evaluate policies independently of the humanoid, while maintaining a common interface between simulation and physical hardware.

---

## 4. Implementation strategies

### Strategy A: Classical robotics baseline

Implement a functional baseline before attempting learning-based methods.

The baseline uses geometric observations to identify poorly fitted regions and selects predefined manipulation primitives.

Example:

1. Detect the largest uncovered region.
2. Locate an adjacent reachable insulation surface.
3. Approach the surface with an open palm.
4. Perform a bounded pressing or spreading motion.
5. Withdraw the hand.
6. Measure improvement.

This provides:
- A fallback solution for the physical demonstration.
- A baseline against which learned policies can be compared.
- A method for generating synthetic demonstrations.
- Reusable control infrastructure.

### Strategy B: Simulation-trained reinforcement learning

Train an RL policy to select and parameterize manipulation primitives.

Rather than learning full-body joint control, the policy learns where and how to manipulate the insulation.

Candidate algorithms:
- PPO for parallel simulation training.
- SAC for continuous, off-policy learning.
- Residual RL to improve an existing heuristic controller.

The action space should initially remain small.

Example action:

```python
action = {
    "hand": ...,
    "primitive": ...,
    "target_position": ...,
    "sweep_direction": ...,
    "sweep_distance": ...,
    "press_depth": ...,
}
```

A low-level controller converts these actions into Cartesian trajectories and subsequently joint targets.

Actions must be constrained to the robot's reachable workspace and safe contact limits.

### Strategy C: Embodiment-independent RL

To reduce simulation complexity, train the manipulation policy in an abstract environment containing only:

- A timber cavity.
- Deformable insulation.
- One or two simplified robotic palms.

The full humanoid does not need to be simulated during policy training.

The policy operates in the coordinate frame of the wall. Its actions are then executed by the G1 using inverse kinematics.

Advantages:
- Reduced computational complexity.
- Faster experimentation.
- No need to learn humanoid balance.
- Reduced dependency on the exact hand model.
- Potential transfer to other robot embodiments.

The main limitation is the need to accurately constrain palm movements and contacts to those achievable by the physical robot.

This is the preferred RL experiment if full humanoid simulation becomes a bottleneck.

### Strategy D: Imitation learning or VLA (optional)

A scripted controller or trained RL policy can automatically generate successful trajectories in simulation.

These trajectories could be used to train:
- ACT (Action Chunking Transformer).
- Diffusion Policy.
- NVIDIA GR00T.
- SmolVLA.

This avoids requiring human teleoperation.

However, VLA fine-tuning is considered a stretch goal rather than the primary approach because of:
- Limited development time.
- Lack of real demonstrations.
- Visual and physical sim-to-real gaps.
- Additional computational and integration requirements.
- Limited need for language understanding in a narrowly defined task.

---

## 5. Simulation

### Candidate environments

| Simulator | Advantages | Limitations |
|---|---|---|
| MuJoCo | Lightweight, rapid prototyping, deformable flex meshes | Less convenient for massively parallel deformable RL |
| Isaac Lab | Parallel RL infrastructure, GPU acceleration, deformable bodies | More complex setup and integration |
| Abstract material simulator | Minimal robot complexity, fast iteration | Potentially larger material dynamics gap |

### Material representations

Three levels of complexity should be considered:

1. **Rigid cuboid:** useful for testing trajectories, workspace and basic insertion.
2. **Spring-connected rigid segments:** approximate compression and bending.
3. **Volumetric deformable mesh:** more realistic contact and deformation behaviour.

Mineral wool is a porous, fibrous material. Standard elastic soft-body simulation is only an approximation of its physical behaviour.

Domain randomization should include:
- Material stiffness.
- Friction.
- Damping.
- Compressibility.
- Insulation dimensions.
- Initial placement and deformation.
- Cavity dimensions.
- Sensor noise and control latency.

If possible, obtain a physical insulation sample early and perform simple manual compression, friction and deformation tests to inform the simulation parameters.

**Decision rule:** If deformable simulation is not functional within approximately six hours, simplify the model or prioritize the classical baseline and motion primitive optimization.

---

## 6. Perception

An external overhead RGB-D camera would be ideal, subject to availability and competition rules. The onboard G1 camera is an alternative if its field of view and depth access are sufficient.

All geometric observations should be expressed in the wall coordinate frame.

The perception pipeline should produce:

- Cavity dimensions and boundaries.
- Wall surface plane.
- Binary insulation occupancy map.
- Surface height map.
- Uncovered regions.
- Protruding or recessed regions.
- Reachability mask.

Possible implementation:

1. Acquire RGB-D measurements.
2. Detect the timber frame or use known cavity geometry.
3. Backproject depth into 3D.
4. Transform points into the wall coordinate frame.
5. Project onto a regular 2D grid.
6. Compute occupancy and surface height per grid cell.

A 4 × 8 or 8 × 16 grid should be sufficient for initial experimentation.

The same representation can be generated directly from simulator geometry, avoiding the need for photorealistic rendering during RL training.

Example observation interface:

```python
observation = {
    "coverage_map": ...,       # H x W
    "height_map": ...,         # H x W
    "reachability_map": ...,   # H x W
    "cavity_dimensions": ...,
    "left_hand_pose": ...,
    "right_hand_pose": ...,
}
```

---

## 7. RL problem formulation

### Observation space

- Insulation occupancy map.
- Surface height map.
- Cavity geometry.
- Hand poses.
- Previous manipulation action.
- Optional contact force estimates.
- Optional observation history.

Start with a compact geometric representation and a small MLP rather than raw RGB images.

### Action space

A policy selects a manipulation primitive and its parameters:

- Contact position.
- Hand selection.
- Pressing depth.
- Sweep direction.
- Sweep distance.
- Optional hand orientation.

For the initial implementation, a continuous action space controlling a single type of primitive may be easier to train than a hybrid discrete-continuous action space.

### Reward function

Use the improvement in insulation fill quality between successive manipulation actions.

```text
reward =
    + w1 * improvement_in_coverage
    + w2 * reduction_in_height_error
    + w3 * reduction_in_edge_gaps
    - w4 * excessive_contact_penalty
    - w5 * collision_penalty
    - w6 * action_cost
```

Evaluate the reward after the robot withdraws its hands to prevent occlusion from artificially improving the coverage score.

### Initial PPO configuration

| Parameter | Starting value |
|---|---|
| Actor / critic | MLP [256, 256, 128] |
| Learning rate | 3e-4 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| PPO clipping | 0.2 |
| Episode length | 5–20 manipulation primitives |
| Parallel environments | As many as simulation performance permits |

These are initial experimental settings, not optimized hyperparameters.

### Curriculum

1. Correct a single predefined gap.
2. Randomize the gap location.
3. Introduce multiple gaps.
4. Randomize material stiffness and friction.
5. Randomize initial insulation placement.
6. Introduce bimanual manipulation.
7. Attempt partial or full insertion.

---

## 8. Unitree G1 control

Use existing Unitree control infrastructure wherever possible.

Relevant repositories:

**Unitree SDK2**
https://github.com/unitreerobotics/unitree_sdk2

**Unitree SDK2 Python**
https://github.com/unitreerobotics/unitree_sdk2_python

**Unitree ROS2**
https://github.com/unitreerobotics/unitree_ros2

**Unitree XR Teleoperation**
https://github.com/unitreerobotics/xr_teleoperate

The XR teleoperation repository is useful even without teleoperation hardware. It contains reusable inverse kinematics and arm controller implementations.

**Inverse kinematics:**
https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm_ik.py

The implementation uses Pinocchio and CasADi and supports 23-DoF and 29-DoF G1 configurations.

**Arm controller:**
https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm.py

**Official seven-DoF arm SDK example:**
https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/high_level/g1_arm7_sdk_dds_example.py

The official example uses `rt/arm_sdk` for upper-body commands and `rt/lowstate` for joint feedback.

Investigate whether this interface can be used alongside the manufacturer's standing controller, avoiding the need to implement full-body balance control.

The desired control pipeline is:

```text
Policy action
    -> Cartesian trajectory
    -> Inverse kinematics
    -> Joint targets
    -> Unitree arm controller
```

### Safety requirements

- Confirm the supported SDK and control mode with the hardware supervisor.
- Use the provided safety harness or gantry.
- Validate motions in simulation before hardware execution.
- Establish joint, workspace, velocity and contact limits.
- Include collision avoidance and watchdog functionality.
- Test free-space trajectories before contact manipulation.
- Provide controlled stopping and release of arm control.
- Isolate simulation DDS communication from the physical robot.
- Keep fingers in a verified safe configuration for palm-based manipulation.

Do not assume the provided gripper simulation accurately represents the five-finger hands.

---

## 9. Evaluation

Quantitative evaluation should be integrated into the system from the beginning.

### Coverage

The fraction of the target cavity area occupied by insulation:

```text
coverage = occupied_cavity_area / total_cavity_area
```

### Surface height error

Mean absolute deviation of the insulation surface from its desired height.

### Edge gap measurement

Measure uncovered regions adjacent to the timber frame.

Possible metrics:
- Total uncovered area.
- Maximum gap width.
- Largest connected uncovered region.
- Percentage of the cavity perimeter correctly filled.

### Additional metrics

- Task success rate.
- Number of required correction actions.
- Execution time.
- Improvement in coverage.
- Robot interventions or safety stops.

### Experimental comparison

Evaluate both the classical baseline and learned policy using comparable initial conditions.

| Trial | Method | Initial coverage | Final coverage | Height error | Duration | Success |
|---|---|---|---|---|---|---|
| 1 | Classical | | | | | |
| 2 | Classical | | | | | |
| 3 | RL | | | | | |
| 4 | RL | | | | | |

Present before-and-after images, coverage masks and height maps alongside the numerical results.

Note that surface measurements cannot guarantee the absence of hidden internal voids or excessive compression throughout the insulation.

---

## 10. Team organization

Assuming a five-person team:

| Member | Responsibility |
|---|---|
| 1 | G1 SDK, inverse kinematics, hardware control and safety |
| 2 | Simulation, cavity geometry and deformable material |
| 3 | RL environment, training and policy evaluation |
| 4 | RGB-D perception and fill-quality measurement |
| 5 | Motion primitives, system integration and experimental evaluation |

Establish the observation and action interfaces immediately so development can proceed independently.

The simulation, heuristic controller and learned policy should all use the same interface.

---

## 11. Proposed development timeline

### Hours 0–4: Feasibility
- Confirm hardware specifications and robot access schedule.
- Inspect the wall dimensions and insulation material.
- Establish shared interfaces.
- Verify inverse kinematics and robot communication.
- Test deformable simulation.
- Confirm camera availability.

### Hours 4–10: Minimum viable system
- Implement the wall mock-up in simulation.
- Implement the first pressing or tucking primitive.
- Build perception and evaluation pipelines.
- Establish the classical baseline.
- Validate robot reachability.

### Hours 10–20: Learning
- Implement and train the RL policy.
- Introduce material randomization.
- Evaluate against the heuristic baseline.
- Test varied initial insulation configurations.

### Hours 20–30: Hardware integration
- Validate coordinate transformations.
- Execute safe free-space movements.
- Test contact manipulation under supervision.
- Adjust material and controller parameters.

### Hours 30–40: Robustness
- Improve failure recovery.
- Test repeated trials.
- Compare classical and learned approaches.
- Extend the manipulation task if feasible.

### Hours 40–48: Final demonstration
- Freeze the working implementation.
- Record repeated physical trials.
- Collect quantitative results.
- Prepare the presentation and industrial transfer discussion.

Hardware validation should occur earlier whenever access permits. The timeline must accommodate the shared robot schedule.

---

## 12. Immediate questions for the organizers

- Is the G1 a 23-DoF or 29-DoF variant?
- What exact five-finger hands are installed?
- Can the manufacturer's standing controller remain active during custom arm control?
- Are wrist force measurements, tactile measurements or motor torque estimates available?
- Can external cameras be installed?
- Is teleoperation hardware available?
- What are the cavity and assembly table dimensions?
- Is the insulation supplied pre-cut or in rolls?
- Can additional insulation samples be used for physical characterization?
- Can the robot be repositioned between trials?
- Are external GPU resources permitted?
- What is the hardware access schedule?
- How will the jury measure fill quality?

---

## 13. Useful resources

**Official challenge documentation**
https://huggingface.co/datasets/ctrl-rwth/hackathon-2026/blob/main/challenges/insulate-the-wall/README.md

**Hackathon simulation documentation**
https://huggingface.co/datasets/ctrl-rwth/hackathon-2026/blob/main/simulation.md

**Unitree Isaac Lab simulation**
https://github.com/unitreerobotics/unitree_sim_isaaclab

**Unitree MuJoCo simulation**
https://github.com/unitreerobotics/unitree_mujoco

**Unitree RL Lab**
https://github.com/unitreerobotics/unitree_rl_lab

**MuJoCo deformable simulation documentation**
https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-flexcomp

**Isaac Lab**
https://github.com/isaac-sim/IsaacLab

**LeRobot**
https://github.com/huggingface/lerobot

**NVIDIA Isaac GR00T**
https://github.com/NVIDIA/Isaac-GR00T

---

## 14. Priorities and success criteria

**Minimum viable demonstration**
- G1 performs a repeatable pressing or tucking operation.
- Quantitative before-and-after fill quality measurements.

**Primary objective**
- Closed-loop autonomous detection and correction of incorrectly fitted insulation.

**Learning objective**
- Simulation-trained RL policy selecting and parameterizing manipulation primitives.
- Comparison against a classical heuristic baseline.

**Stretch objectives**
- Bimanual insertion.
- Recovery from unfamiliar initial configurations.
- Full cavity insulation.
- Synthetic demonstration generation and imitation learning.
- VLA fine-tuning.

The central proposal is to concentrate learning on deformable material manipulation rather than relearning humanoid locomotion, balance and low-level control.

This provides a modular, measurable and potentially embodiment-independent solution that can be extended beyond the hackathon.
