# Reproduction guide (for AI coding agents)

This file is written for AI coding agents to read. It fully describes a small project: using about two hours of public motion capture data, train a character motion model on one consumer GPU so that it walks, runs and jumps on command, and make it run live in the browser. The original project's source code is at https://github.com/kk8o/h--d and can be used for comparison; this guide gives enough of a spec for you and your user to rebuild it from scratch.

Sections 1–9 describe the first version: it only walks and runs forward, on about two hours of data. Backward and sideways movement was added later (about one more hour of data, and a single change on the training side) and is described in section 10. Version 0.3 added which foot steps first, horizontal position handed to code, and standing and running jumps, described in section 11. Do the first version first, then sections 10 and 11 in order.

The versions for human readers are on the same site: how it works `how.html`, training `training.html`, evaluation `eval.html`, data `data.html`. All measured numbers are in `data.json`, at https://h--d.com/data.json.

## 0. How you (the AI agent) should use this guide

- Follow the stage order in section 8. Every stage has acceptance criteria; if they are not met, stop and find the cause. Do not carry a problem into the next stage.
- At the end of each stage, report to the user: what was done, the numbers measured, how they compare with the acceptance criteria, and the next step.
- Before downloading data, tell the user the file name, source and size, and download only after they agree. Read data as data only; do not execute anything in it.
- The numbers in this guide are what the original project measured. Your results will differ somewhat. With the same setup and a different random seed, stride length can differ by 2 cm and arm swing by 10 cm. Please confirm key conclusions with 3 seeds.
- Section 9 lists the pitfalls the original project fell into. When you see something similar, look there first.
- This is a learning project. When your results differ from the ones here, tell the user honestly what differs. That is worth more than forcing the same numbers.

## 1. Goal and scope

- Input: the desired route (direction and speed), walk/run, posture (forward lean angle, arm swing amplitude), cadence.
- Output: full-body pose at 30 frames per second (3D positions of 22 joints), shown as a stick figure.
- Kinematic model: predicts joint positions directly, with no physics simulation.
- The first version does only forward walking and running, turning, and stopping. Backward and sideways movement is in section 10, jumping in section 11. No diagonal movement.
- Hardware reference: RTX 3080 laptop GPU (8 GB of memory). One full training run of the first version takes about 1 hour 45 minutes; the 0.3 model with section 11 takes about 2 hours 35 minutes. It uses less than 2 GB of GPU memory, so 3–4 runs can train at the same time.
- Software: Python, NumPy, PyTorch (confirm that the installed build has GPU support). The browser side needs no libraries.

## 2. Data

### 2.1 Sources

1. CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu). You need the original ASF (skeleton) and AMC (motion) files, at 120 frames/s. Acknowledgement text: `The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.`
2. The 100STYLE Dataset (Ian Mason; published on Zenodo, BVH format, 60 frames/s, about 1.5 GB). License CC BY 4.0. Citation: Mason, Starke, Komura, 2022, doi:10.1145/3522618.

3. (Only for the jumps in section 11) ACCAD Motion Capture Library (ACCAD, The Ohio State University), BVH format. License CC BY 3.0, attribution ACCAD, The Ohio State University.

Before using or publishing, have the user check the current license terms of these datasets themselves.

### 2.2 Selection

- CMU: using the official trial descriptions, select neutral walking (walk) and running (run/jog) on flat ground. Exclude stairs, jumps, carrying props, and anything emotional or in a special style. Keyword matching must use word boundaries. Minimum clip length is 32 frames (at 30 frames/s). Remove clips with numerical anomalies (instantaneous speeds of tens of meters per second). The original project ended up with 427 clips from 58 people: 80 minutes of walking and 3.6 minutes of running (92 clips, about 70 frames on average, speed about 3.6 m/s).
- 100STYLE: use only the "forward walk" (FW) and "forward run" (FR) files of 13 styles: Neutral, Rushed, Elated, Proud, Strutting, Depressed, BigSteps, Angry, WildArms, ArmsBySide, Stiff, BentForward, LeanBack. Trim the start and end using the Frame_Cuts.csv that ships with the dataset. This gives 22.9 minutes of walking and 13.5 minutes of running (it is jogging, 1.3–2.6 m/s).

### 2.3 Unified skeleton (22 joints, positions only)

Joint order and parents:

```
 0 pelvis(-1)   1 l_hip(0)   2 l_knee(1)   3 l_ankle(2)   4 l_toe(3)
 5 r_hip(0)     6 r_knee(5)  7 r_ankle(6)  8 r_toe(7)
 9 spine1(0)   10 spine2(9) 11 chest(10)  12 neck(11)    13 head(12)
14 l_shoulder(11) 15 l_elbow(14) 16 l_wrist(15) 17 l_hand(16)
18 r_shoulder(11) 19 r_elbow(18) 20 r_wrist(19) 21 r_hand(20)
```

Processing steps:

1. Run forward kinematics on the original files to get the world coordinates of every joint on every frame. Rotations are not used after this.
2. Units are meters, Y axis up. Scale each subject so that "thigh length + shin length = 0.86 m".
3. Downsample to 30 frames/s (take 1 of every 4 frames for CMU, 1 of every 2 for 100STYLE).
4. The 100STYLE root is on the line between the two hips; the CMU pelvis is above it. Convert 100STYLE to the CMU convention: pelvis = midpoint of the two hips moved up 10.5 cm along the torso direction; translate each leg as a whole so that the hip half-width is 7.6 cm and the hips are moved forward 3.5 cm. Check: the mean forward lean of Neutral walking should be about 4 degrees.
5. Standard bone length = the mean length of each bone over all the data, then averaged between left and right. Stretch every bone of every clip to the standard length along its original direction (outwards from the pelvis, level by level), then realign the ground to the 2nd percentile of toe height.
6. Data augmentation: left–right mirroring (swap left and right joints and negate x).
7. Validation set: a random 6% of the clips (split by clip, not by frame).

Checks: walking about 1.2–1.3 m/s, running about 3.6 m/s, pelvis height about 1 m.

## 3. Features (per frame)

Coordinate frame: the origin is the projection of the pelvis onto the ground, and the body's facing direction is local +z.

- Facing: the sum of the left–right hip line and the left–right shoulder line, take the horizontal perpendicular direction, Gaussian smoothing (σ = 4 frames).
- Root trajectory: the horizontal position of the pelvis, Gaussian smoothing (σ = 6 frames). At both ends of a clip, first extrapolate linearly using the end velocity and then smooth, otherwise the start and end will lag.
- Phase: s is the difference between the two ankles' positions along the local front–back direction. When s crosses ±5 cm (with hysteresis) and its sign has flipped, record one event, traced back to the moment of the actual zero crossing. Each event is a phase advance of π, with linear interpolation between events and extrapolation at both ends using the neighbouring slope. Clips with fewer than 2 events are discarded.
- Cadence: the per-frame phase advance × 30 / π, averaged over a window of about 1 second (30 frames), in steps/s.
- Contact (4 values: left ankle, left toe, right ankle, right toe): height below [0.13, 0.08, 0.13, 0.08] m and speed below 0.45 m/s.
- Posture (one pair of numbers per clip): forward lean angle = the mean of the arctangent (in degrees) of the ratio between the neck's front–back offset relative to the pelvis and its height; arm swing = the mean of the 5–95 percentile range of each wrist's front–back position relative to its own shoulder (cm). Standardize using the mean and standard deviation over "all clips of the same gait (walk or run)".

Input x (174 dims), in order:

| Part | Dims | Contents |
|---|---|---|
| Trajectory | 36 | 9 time points (−15, −10, −5, +5, +10, +15, +20, +25, +30 frames relative to the current frame), 4 numbers per time point: the root's local position (x, z), and (sin, cos) of the relative facing |
| Pose | 132 | Local positions of the 22 joints (66) + local velocities (66, m/s) |
| Walk/run | 1 | 0 or 1 |
| Posture | 2 | Standardized forward lean and arm swing |
| Cadence | 1 | steps/s |
| Phase | 2 | sin φ, cos φ |

Output y (164 dims), in order:

| Part | Dims | Contents |
|---|---|---|
| Next-frame pose | 132 | Same format as the input pose |
| Root displacement | 3 | From the current frame to the next, (dx, dz) in the current frame's local frame and the facing change dyaw |
| Contact | 4 | Contact labels for the next frame (the network outputs logits) |
| Future trajectory | 24 | The next frame's 6 future time points × 4 |
| Phase advance | 1 | How many radians the phase moved forward on this frame |

Both input and output are normalized by the training set's mean and standard deviation (standard deviation floor 0.02); the 4 contact dims are not normalized.

## 4. Model

```
x(174) → Linear(174, H) → ELU
       → GRU(H, H, 2 layers)
       → concatenate the last 2 dims of x (phase) → Linear(H+2, H) → ELU → Linear(H, 164)
```

H = 512, about 3.59 million parameters.

## 5. Training

- Batches: three lengths in rotation. 30 frames × 256 sequences, 48 frames × 192 sequences, 90 frames × 128 sequences. Sample by clip weight: CMU running 8, 100STYLE running 2, walking 1.
- Feeding on its own output (scheduled sampling): each sequence is unrolled frame by frame. On each frame, with probability p use the pose the model output on the previous step as this step's pose input, otherwise use the true pose. p is 0 before 10% of training progress, rises linearly to 1 from 10% to 60%, and is 1 after that. Trajectory, switch, posture, cadence and phase always use the true values.
- Before feeding its own pose back in, first project the bone lengths back to the standard lengths (a differentiable version: parent-to-child unit direction vector × standard length, accumulated along the skeleton).
- Add Gaussian noise to the input, standard deviation 0.03 (in normalized space).
- Loss = weighted mean squared error (pose ×1, root displacement ×3, future trajectory ×0.5, phase advance ×3) + 0.2 × binary cross-entropy on contact.
- Optimizer: AdamW, maximum learning rate 1e-3, OneCycle (5% warm-up), weight decay 1e-4, gradient clipping 1.0, 12000 steps.
- Every 1000 steps, measure two numbers on the validation set: the error when given the true pose throughout, and the error when feeding on its own output for 90 frames throughout. The latter should fall from about 1.3 to about 0.28.
- After training, compute the "default cadence curves" from the training data: one for walking and one for running, binned by speed (walking 0.3–2.0 m/s in bins of 0.2, running 1.2–4.6 in bins of 0.4), using only frames of straight travel at steady speed (facing change rate averaged over 15 frames first and then its absolute value taken, less than 0.2 rad/s), at least 200 frames per bin, take the median cadence, and make sure it is monotonically non-decreasing with speed. Add the point (0, 0) to the walking curve.

### Standing fine-tune (second stage)

Continue training the model above for 2500 steps: p = 1 throughout, learning rate 2e-4, with two additions:

- A relative root displacement loss, weight 4: `(predicted root velocity − true root velocity)² / (magnitude of true root velocity + 0.15)²`, velocities in m/s, using (dx, dz) only.
- Training windows with a mean speed below 0.15 m/s get sampling weight ×8.

## 6. Generation (each frame at runtime)

1. Command: target speed and target facing. Whenever the target changes, a plan is made: the speed goes linearly from its current value to the target. Speeding up takes max(1.1 s, change ÷ 1.5 m/s²); slowing down takes min(change ÷ 0.85 m/s², 1.5 s). A target change under 0.05 m/s does not make a new plan. (The rule before 2026-12-11: the commanded speed could increase by at most 1.5/30 and decrease by at most 4.0/30 m/s per frame; add `?plan=0` to the playground address to switch back.)
2. Trajectory input: the 3 past points come from the history actually travelled; the 6 future points come from the plan: join the planned velocities already issued over the past 45 frames with those the plan holds for the next 75 frames into one path, apply the same Gaussian smoothing as in training (σ = 15 frames, radius 45 frames), and take the displacement from now to frames 5…30; at constant speed this equals speed × time. (The earlier rule extrapolated along the target facing at the current commanded speed.) They are then blended with the future trajectory the model output on the previous step. The blend weight varies with distance: position `((k+1)/6)^0.8`, facing `((k+1)/6)^0.5`, k = 0…5; the further away, the more it follows the command.
3. Walk/run: a commanded speed above 2.2 m/s is running.
4. Cadence: if not specified, look it up on the default cadence curve; when running, multiply by 0.9 as well.
5. One forward step. The pose output goes through bone-length projection first, then becomes the pose input for the next step.
6. phase += clip(phase advance, 0, 0.6). It only moves forward, never back.
7. Stand lock: when the commanded speed is 0 and all 4 contact probabilities are above 0.5, set the root displacement to zero.
8. root position += root displacement rotated into the world frame; facing += dyaw.
9. Starting state: take the pose and phase of one frame of a real walking clip, and the root trajectory of the 16 frames before it.

### Foot locking (post-processing; changes the display only, not fed back)

For each leg (hip, knee, ankle, toe):

- Contact decision: the toe and the ankle each use their own contact probability, with an entry threshold of 0.5 and a lower threshold for leaving (the original project uses a release factor of 0.75 for a smooth transition), and it must last at least 2 frames to count.
- When contact begins, record the world position of the toe (and the ankle) as the target; the target does not move during contact; after lift-off, release the correction smoothly over a few frames.
- Lower bound on target height: ankle 6.1 cm, toe 1.75 cm.
- Two-bone inverse kinematics: given the hip position, the target ankle position, and the thigh and shin lengths, solve for the knee position. The knee's bend direction is the direction of the original pose's knee offset from the hip–ankle line, and it rotates together with the hip–ankle line.
- Soft limit as the leg approaches full extension: when the target distance exceeds 95% of the leg length, compress it back with tanh (original project parameters 0.95 / 0.048), to stop the knee locking suddenly.
- If the foot cannot reach the target, move the whole body down, by at most 3 cm; the amount of lowering is smoothed over time.
- The offline version can smooth using frames before and after; the live version can only use past information.

## 7. Evaluation

Every model runs the same set of 40-second scenarios, all feeding on its own output:

| Scenario | Metrics |
|---|---|
| Straight walk at 1.3 m/s | Forward lean angle, arm swing, stride length, forward lean over the last 10 seconds |
| Slow walk at 0.6 m/s | Stride length, cadence, arm–leg coordination |
| Turn left 90 degrees at second 5, turn back at second 11 | Forward lean after the turn, final deviation from the commanded route |
| Lean back 4 degrees / forward lean 8 degrees / arm swing 12 / arm swing 45 | The values actually measured |
| Slow walk, cadence 0.9 / 1.6 | Stride length |
| Run at 3.0 / 3.5 / 4.0 m/s | Ankle lift range over the last 5 seconds, actual speed |
| Walking, running | Foot speed during contact: before foot locking, after foot locking |
| Walk for a while then stop ×10 | After it has been stopped for 3 seconds, measure the pelvis translation speed over 15 seconds, median and maximum. Stand lock off |

Metric definitions:

- Stride length = the distance the body moves forward between two consecutive footfalls (cm).
- Ankle lift range = the difference between the 95th and 5th percentiles of ankle height. For running, about 40 cm or more is really running; 20-odd cm is shuffling (tiny quick steps).
- Foot sliding = on frames the model judges to be in contact, the mean horizontal speed of the toe and ankle in the world (m/s). As a reference, measure the same number on real data using the real contact labels: walking 0.08, running 0.13.
- Arm–leg coordination = how strongly the front–back swing of an arm correlates with the front–back swing of the opposite leg (−1 to 1, 1 meaning fully in sync). Real straight walking at normal speed is 0.96; real slow walking has a median of 0.64 and is widely scattered.

The numbers for the original project's first live model (H = 512, two-stage training, 8-bit quantization) are in `eval.cur_q8` in `data.json` (the model now live is the one from section 10, in `eval.live_q8`). The main ones: slow-walk stride length 56.5 cm, cadence 1.25; walking foot sliding after foot locking 0.07; running foot sliding after foot locking 0.28; ankle lift range when running at 3.5 m/s 40.8 cm; standing drift median 0.9, maximum 2.8 cm/s.

## 8. Staged plan and acceptance criteria

| Stage | What to do | Acceptance criteria |
|---|---|---|
| 1 | Data pipeline + a stick figure viewer page that can play clips | Speed, pelvis height and bone-length variation match the check values in 2.3; by eye the clips are normal walking and running |
| 2 | Simplest model: the input is only trajectory and pose (no phase, switch, posture or cadence); train it and write a generation script | After 20 seconds of straight walking, turning, and walk–stop–walk, deviation from the route is less than 0.5 m. Expected flaws: arm swing and slow-walk stride length will gradually decay |
| 3 | Add the phase input and the phase advance output; add 90-frame long sequences to training | Arm–leg coordination above 0.9 for straight walking at normal speed |
| 4 | Bone-length projection (at generation time, in the training data, and in the self-feeding during training) | Over 40 seconds of straight walking, arm swing and forward lean do not drift over time |
| 5 | Walk/run switch + acceleration limit on the generation side + 48-frame sequences | At a command of 3.5 m/s, ankle lift range above 40 cm, stride length about 80 cm |
| 6 | Evaluation script + 3 seeds | You know the range of variation of each metric under the same setup |
| 7 | Posture input | Straight-walk forward lean differs by less than 0.5 degrees across 3 seeds; the knobs respond |
| 8 | Merge in 100STYLE | All 3 seeds can run |
| 9 | Cadence input + default cadence curves + running cadence ×0.9 | Slow-walk cadence 1.2–1.3, stride length above 50 cm; it can run at all of 3.0–4.0 m/s |
| 10 | Foot locking | Walking foot sliding after foot locking within 0.1 m/s; other metrics unchanged |
| 11 | Standing fine-tune | Standing drift median about 1 cm/s; other metrics essentially unchanged |
| 12 | Browser runtime + live control page + 8-bit quantization | With the same input, joint positions differ from Python at the millimeter level; each step takes less than 10 ms |

You can start directly from the full spec without going one version at a time. But going one version at a time lets you see with your own eyes what problem each input solves, and that is the main value of this project as learning material.

### Browser runtime and quantization

- The forward pass needs only matrix-times-vector, ELU, sigmoid and tanh. Implement a single GRU step in PyTorch's gate order (r, z, n): `r = σ(Wi_r x + bi_r + Wh_r h + bh_r)`, `z` likewise, `n = tanh(Wi_n x + bi_n + r ⊙ (Wh_n h + bh_n))`, `h' = (1 − z) ⊙ n + z ⊙ h`.
- 8-bit quantization: for each weight matrix take the maximum absolute value m of each row, store `q = round(w / (m/127))` as int8, and also store each row's scale m/127 (float32); biases stay float32. On load, restore to float32 and then compute. The original project went from 14.4 MB → 3.6 MB with no measurable change in the metrics.

## 9. Known pitfalls

- A model trained only on "given the true previous frame" has a very low single-step error, but falls apart within a few seconds when feeding on its own output. Scheduled sampling is a must.
- Without bone-length projection the skeleton slowly deforms, which shows up as arm swing getting larger and larger and the body tilting more and more.
- If the root trajectory is not smoothed, the model reads the step rhythm out of the jitter in the trajectory, and then fails at runtime (where the commanded trajectory is smooth).
- Letting running "reach speed instantly" drops it into shuffling. The acceleration limit is needed.
- A cadence input for running that is on the high side (about 3.3 steps/s and above) drops it into shuffling.
- When the same setup gives different results, first check whether the data contains "several ways of moving for the same input", before suspecting unstable training.
- Adding a "feet should not move during contact" loss to training does not help: what the model learns is to move less, so stride length shrinks and it cannot keep up with the command.
- Standing drift: the pose input includes velocities, so "translating at constant speed" is a self-consistent state; ordinary mean squared error barely penalizes it.
- An evaluation that only stops for 4 seconds will not reveal standing drift.
- When deciding whether it is turning, smooth the facing change rate first and then take the absolute value, otherwise the side-to-side twisting of the torso during running will be taken for turning.
- Making the model narrower (H = 256): everything else is fine, but slow-walk stride length consistently drops to 48–50 cm. Distillation can recover it, but standing gets worse.
- When drawing the 3D stick figure, check the sign of the pitch. When the original project went live, the picture was an upside-down mirror image.

## 10. Added later: backward and sideways movement

The original project did this step as two pre-registered experiments (write down and commit the hypotheses, metrics and pass lines first, then train; 3 seeds per group, with a control group). The registration documents and results are in the source under `motion/experiments/` (in Chinese). Doing it the same way is recommended.

### Data

- Besides forward walk (FW) and forward run (FR), every 100STYLE style has backward walk (BW), backward run (BR), sidestep walk (SW), sideways run (SR) and in place (ID). Take these five kinds for the 13 styles of section 2: 65 clips, about 66 minutes: backward walk 23.5, backward run 14.0, sidestep 18.2, sideways run 7.9, in place 2.7. In total 3.1 hours and 518 clips.
- The transition clips (TR) were not taken.
- Give every clip a direction class: 0 forward, 1 backward, 2 sideways, 3 in place.
- Sampling weights for the new clips: in place 4, run 2, walk 1.
- Keep the validation split unchanged for the original clips, so that validation error can be compared directly between old and new models.

### Three changes to the features

- **Phase for sideways clips.** Neither ankle is "in front". Use the left–right distance between the two ankles instead: subtract its sliding median over 1 second before and after, and count every zero crossing as half a step. Do this only for sideways clips; other clips are unchanged. Afterwards check that the step count matches the number of ankle contacts.
- **In-place clips.** When there are fewer than two step events and the movement speed is below 0.15 m/s, set the phase to 0 instead of dropping the clip.
- **Smooth the future route points.** In section 3 the 6 future points come from the route of the body center. Change this: take them from that route after Gaussian smoothing over 15 frames (0.5 s), expressed as "displacement from now". The past points, the root displacement and the pose stay as they are.

The third change is the key one. A real sidestep is step out, then feet together, and body speed varies by 26% within one step (forward walking 7%). Without smoothing, the future route in training carries this rhythm while the route given at run time is a constant-speed straight line, and the model does not recognise it. In the original project, without smoothing, sidestep foot sliding was 0.30–0.40 m/s and the feet did not move apart; with smoothing it was 0.14–0.17 and the feet opened to 0.49–0.71 m (real data 0.65).

Also: standardize posture (forward lean, arm swing) with statistics from forward clips only; store one default cadence curve per "gait × direction (forward, backward, sideways)", and fall back to the forward curve when a direction has too little data.

### Training

Exactly as in section 5 (12000 steps, then the standing fine-tune). The network is unchanged.

### Runtime

- Separate "movement direction" from "body facing" in the command: draw the future position points along the movement direction, and keep the facing points on the body facing.
- Plan the velocity as a vector (same rule as section 6 item 1, with the change measured as the length of the vector difference), so a change of direction slows down first and then speeds up. When moving along the facing direction, only the speed is planned and the direction follows the command at once.
- Walk/run is stated in the command rather than guessed from a speed threshold: a backward run is only about 0.9 m/s.
- Pick the cadence curve from the angle between movement direction and facing: within 45 degrees is forward, beyond 135 degrees is backward, the rest is sideways. The "running cadence reduced by 10%" rule applies to forward running only.
- One direction at a time. There is no data for diagonal movement.

### Evaluation and acceptance

Four scenarios of 20 seconds each (stand for 1 second first), with the commanded facing unchanged, measured on the second half: backward walk 0.6, backward run 0.9, sidestep to the left 0.4, sideways run to the left 1.0 m/s.

| Metric | Pass line |
|---|---|
| Actual speed ÷ command | 0.8–1.2 |
| Largest facing deviation | under 20 degrees |
| Foot sliding (before foot locking) | no more than 1.25 times the same model's forward foot sliding before foot locking, same gait |
| Mean pelvis height | 0.93–1.03 m |

Rerun the whole evaluation of section 7 as well, to confirm that nothing it could already do got worse. In the original project 2 of 3 seeds pass all four scenarios (the third had the pelvis 8 mm too high in backward walking); the numbers are in `data.json` under `eval.live_moves`, `eval.moves_new` (range over 3 seeds) and `eval.moves_ctl` (the control group without smoothing).

Met but not solved in the original project: sideways-run foot sliding improved only slightly (0.22–0.24, real data 0.14); after the new data was added, slow-walk arm–leg coordination turned negative in 4 of 6 seeds; one seed follows the route worse.

## 11. Added in 0.3: which foot steps first, position handed to code, jumping

The live model is now experiment 029, seed 1. Compared with the section 10 model it adds three things: which foot steps first when starting off, horizontal position set by code, and jumping (a standing jump, and a one-foot takeoff while running). Each was a pre-registered experiment; the registration documents and results are in `motion/experiments/` in the source code (the numbers are in each subsection heading). **Not every experiment passed its registered criteria**; the end of each subsection says so plainly.

Work through 11.1 → 11.4 in order, and rerun all earlier evaluations after each step. The network structure, the number of training steps, and the two training stages are unchanged (section 5). The input grows from 174 to 179 dimensions (+1 for the first foot, +4 for jumping); the output is unchanged.

### 11.1 Which foot steps first (experiments 015–019)

- Symptom: going from standing to walking, a real person's pelvis shifts 2–5 cm toward the support foot before the first foot lifts; the model did zero to 40% of that. Cause: while standing, no input tells it which foot will step first, and the left/right mirroring in training averages the two sides to zero. Checks showed the model actually read the direction of the shift from the future route during training (the smoothed real route carries the shift), and the straight route given at runtime does not have it.
- One more input column: +1 left foot, −1 right foot, 0 when not starting off. Label the start segments in the data: from the first settled frame before starting off until speed reaches 70% of cruising speed. Negate it on mirrored clips.
- At the same time, in the start segment keep only the displacement along the direction of travel in the future route (direction of travel = the pelvis displacement over the 1.5 s after the foot lifts), then restore it linearly over 15 frames after the segment. If you only add the input and leave the sideways shift in the route, the model keeps reading it from the route.
- Two runtime rules:
  - While standing and waiting for a command, set the foot each frame from the step cycle: right foot when the cycle is between 130 and 280 degrees, left foot otherwise. Stop changing it once a command arrives, and reset it to zero when the planned speed reaches 70% of the target. This makes the foot match the pose the model stopped in (experiment 017).
  - When a run command arrives while standing, treat it first as a 1.3 m/s walk, and switch back to the run when the planned speed reaches 0.91 m/s (experiment 018). Only then does a running start get the shift.
- Original project: with the rules, the start-off shift was 3.6–5.1 cm across three seeds (0–2 cm before). Cost: running-related foot sliding got worse on two seeds.

### 11.2 Horizontal position handed to code (experiments 022, 023)

- Before, the character's position was the model's per-frame root displacement added up. It drifted, and took a while to follow a changed command. The change: code decides where the character is, and the model outputs only the pose relative to that position.
- Training: the "program position" = the real pelvis trajectory after a 15-frame (0.5 s) Gaussian smoothing, which is the same line the section 10 future route uses. The pose and the 3 past points are expressed relative to it. When the model feeds on its own output during training, position always comes from the program position in the data; only heading still comes from the model. The root displacement in the output is still learned (how far the program position moves this frame), but it is not used at runtime.
- Runtime: join the per-frame displacements already commanded, this frame's, and those still to come in the plan into one path, apply the same smoothing, and take the point for "now". At constant speed this is just speed × time.
- When the plan changes, the smoothed "now" jumps (about 7.6 cm from standing to a 1.3 m/s walk). The fix: keep the body still in the world, and absorb that jump over 5 frames into the pose's offset from the program position (experiment 023). Absorbing it all at once (experiment 022) pushed foot sliding and the acceleration peak past the line when starting off and changing direction.
- Note: the normalization scale for horizontal joint positions gets larger (up to about 4× for the pelvis), because the pelvis now has a real offset from the program position (median 6 cm). This comes with the approach; it is not a bug.
- Original project: experiment 022 (all at once) failed its registered criteria; experiment 023 (over 5 frames, no retraining) passed all three, but with very little margin on running foot sliding.

### 11.3 Standing jump (experiments 020, 024)

- Data: jumps from CMU (the ACCAD ones are only used for the running jump in 11.4) with both feet off the ground for 0.17–0.8 s, standing before the jump, standing still after landing, no other jump just before or after, no turn of more than 45 degrees, and landing at the takeoff height. Only ordinary jumps; no jumps inside special moves such as dances. The original project looked at each one in a local preview; the selection list is `motion/data/jump_selection.json` in the source code. The live model's data has 42 standing jumps from it (40 for training, 2 held out with the validation set).
- Cut a window around each jump: at least 1.2 s before takeoff and at least 0.8 s after landing. Mark three moments: prep start (the pelvis starts to sink, no earlier than 1 s before takeoff), takeoff, and landing. Watch the frame rate: some CMU subjects are at 60 fps. You can check it by confirming the pelvis falls at about gravity while in the air.
- Four more input columns: prep progress (prep start to takeoff, 0–1), flight progress (takeoff to landing, 0–1), landing recovery progress (a fixed 15 frames after landing, 0–1), and flight duration (seconds). All zero when not jumping.
- In jump clips, use a program position that the runtime can actually produce: still before the key press; after it, draw a path that is "still until takeoff, covers the total displacement at constant speed in the air, still after landing", apply the same smoothing, then rescale it from the key press on so that it ends exactly at the total displacement. Training and runtime use the same function. Otherwise the smoothed real trajectory starts showing the forward move about 1 s before prep starts, which the runtime cannot know before the key is pressed.
- In jump clips, hold the step cycle fixed until landing, make one copy for each of 3 random values, then add mirroring: 6 copies per jump. Posture takes its average value and the first-foot input is 0. Sampling weight 2.0.
- Runtime: after the key press, 0.8 s of prep and 0.4 s in the air (the medians of the 40 training jumps are 0.85 s and 0.40 s; the play page uses 0.8); the total displacement comes from the command (0 in place, about 1 m forward). How high it goes in the air is left to the model ("model does it all"). About 2 s after landing, join the walk/run plan onto the landing point.
- Two other approaches were compared: playing back a real jump (only the few jumps in the data, with no continuous control of duration or distance), and forcing the pelvis along a parabola in the air (the model did not tuck its feet to match, so flight was too short and the acceleration peak went past the line). Neither was better enough than "model does it all" to switch.
- Evaluation (`eval020`, `eval024`): whether it jumps at all, prep sink, flight duration and pelvis rise, downward acceleration in the air, foot sliding after landing, lowest foot height, change in pelvis height once settled, and the peak joint acceleration. The lines are the 10th–90th percentiles of this set of real jumps. Real medians: prep 0.80 s, sink 0.15 m, flight 0.40 s, pelvis rise 0.26 m, downward acceleration 9.98 m/s².
- Original project: forward jumps failed in experiment 024, and passed on 2 of 3 seeds in experiment 029 after switching to the selection list. Jumping in place (very few examples in the data) never passed, mainly because prep sink was too small, flight too long, and downward acceleration too low. With "model does it all", flight is not guaranteed to obey gravity.

### 11.4 One-foot takeoff while running (experiment 029)

- A jump is for clearing an obstacle. The target: run at about 3–4 m/s, push off one foot, tuck the legs over, land on both feet and keep running.
- There are only 10 examples ("clearing an obstacle" in the selection list: 7 from CMU, 6 of them from the same person, subject 127; 3 from ACCAD). Speed before takeoff 2.7–4.3 m/s, flight 0.37–0.63 s, feet clear 0.23–0.91 m.
- Use each clip whole and treat it as running (gait 1): program position, step cycle and future route are computed from the real motion exactly as for walk/run clips; only the four jump columns are added. Prep start is fixed at 12 frames (0.4 s) before takeoff. Sampling weight 24, so they make up about 3.4% of 30-frame training windows. All 10 go into training; none into validation.
- Code decides when to take off. In the 10 real examples the step cycle at the takeoff frame is tightly grouped (17–42 degrees after taking it modulo 180, median about 29). On a key press, find the earliest frame at which the step cycle reaches that value and which is at least 12 frames away; after that, adjust the cadence each frame by "remaining phase ÷ remaining frames" (limited each frame to 0.8–1.25× the current cadence; when picking the takeoff frame, only overall cadence changes within 0.85–1.2× are considered). The earlier approach did not adjust cadence and just waited for the right step; the Python evaluation uses that one.
- How high: with takeoff and landing at the same height, raising the centre of mass by h metres takes √(8h/g) seconds in the air; feed that in as the flight duration. The data covers about 0.40–0.63 s (h about 0.2–0.5 m); anything beyond is outside the data. Horizontal position still comes from the walk/run plan, so horizontal speed in the air is the commanded speed.
- Evaluation (`eval029`): run at 3.0 m/s and press the key 10 times. Measure: success (both feet off the ground for at least 8 frames within 1.5 s of the press), extra jumps, one-foot takeoff, how many frames late takeoff is versus the schedule, flight time, foot clearance (the highest point of the lower foot in the air minus the lowest foot height in the 1 s before takeoff), foot sliding, acceleration peak, pelvis height and speed after landing, and whether long flights happen without a key press. Space the presses more than one step apart: in the original project the 10 presses were only 0.05 s apart, several were scheduled onto the same step, and only 4–6 distinct jumps actually happened.
- Original project: the running jump passed on all 3 seeds (10/10 successes, all one-foot takeoffs, median takeoff timing error 0 frames, feet clear 0.46–0.61 m against 0.59 for the real ones; median landing acceleration peak 52–56, harder than the real 35). **But "walking and running not made worse" failed**: foot sliding and the acceleration peak each exceeded the walk/run-only models on 4 items, in running starts and walk/run switches. By its registration this counts as not achieved; the live site still uses it (seed 1), and that cost is stated on the site's experiments page.

### 11.5 Other runtime additions (not learned by the model)

- **The fast-running hole**: the live model barely leaves the ground at 2.6–2.9 m/s (both feet off in 3–15% of frames, about 39% for real runners). Experiment 030 weighted fast-running windows ×12 and did not fix it; the data has only about 54 s at 2.5–3.1 m/s. At runtime, a steady target speed between 2.55 and 2.95 m/s is moved to the nearer end.
- **Standing handed to code**: 15 frames after settling, the pose fed back to the model is pulled a little toward a standard standing pose each frame (up to 8%, ramped in over 45 frames), and slight breathing and weight shifts are added to the display only (not fed back). It stops as soon as there is a command or a jump.
- **Soft takeoff and landing**: for a few frames around a jump, low-pass the positions above the spine relative to the pelvis, on the display only, to spread out the impact; legs and feet are untouched.
- **Jumping while walking**: the play page allows a running-style takeoff from 1.0 m/s by default. This is experimental; the training data has no takeoffs from a walk.

These change only the display or the commands. When evaluating, report "the model itself" and "with these added" separately.

## 12. Unsolved problems (you are welcome to try)

- Foot sliding in forward running varies between 0.14 and 0.28 across seeds, and the reason is unclear. A clue: the stage of running where the ankle rolls over the toe is judged as contact by the model.
- Foot sliding in sideways running; at very slow walking speeds the arms barely swing and are out of step with the legs (see section 10).
- Diagonal movement, and transitions between directions.
- The reaction to being pushed.
- The accuracy of the posture knobs changes with the seed (asking for 8 degrees of forward lean gives 5.7–7.5).
- Standing drift has not reached zero.
- Give no phase input and let the model learn the rhythm by itself.
- A model under 1 MB: add the standing constraint already during distillation.
- Use the remaining styles of 100STYLE.
- Jumping up onto something higher: the data has no jump that lands higher than it took off.
- Flight when running fast at 2.6–2.9 m/s (see 11.5): this needs more fast-running motion capture under a permissive licence.
- Walking and running got worse once jump data was added: it is not yet clear whether the jump data crowded out walk/run, or fast running was never well constrained by the data in the first place (clues at the end of experiment 029).
- Jumping in place; pelvis height in the air set by code (experiment 025); code giving key poses for the model to fill in between (experiment 026). Both were registered but not finished.
- The running jump lands harder than real people (acceleration peak 52–56 against 35).
- Visualizing the network's internal state: what the step cycle looks like in the hidden state.
