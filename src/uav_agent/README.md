# Agent harness

For Unitree Go2, see the [ground profile and validation guide](../../robot/deploy/go2/README.md).
Use `python -m uav_agent simulate --robot go2 --instruction 'goto(2,0),photo'` with
`PYTHONPATH` set to include both `src` and `robot`. The Go2 runner reuses the room, map skills,
task history and SDK client. It accepts explicit local instructions without a cloud model.
The default simulator and live OWL profiles retain their flight behavior.

System 1 interprets an `instruction` into robot skills such as exploring, inspecting, moving, turning, checking status, returning and landing. Autonomous exploration generates candidate views using the current pose, local occupancy and observed coverage. System 0 exposes the existing robot SDK contract. An OWL must expose the EGO Planner backend for the stock live profile. Ground robots can use the same waypoint, status, camera and map interfaces with a profile that omits `flight`.

System 2 continues to coordinate the legacy multi-robot search mode, which uses named search areas and revisioned assignments. Each natural-language instruction runs on one local System 1 agent. The console can run several devices concurrently. The new cooperative harness assigns registered, separated regions to these existing agents; see [multi-robot architecture and validation](../../docs/MULTI_ROBOT.md).

See [mission.py](mission.py) for the coordinate and revision contract, [robot.py](robot.py) for the skill catalog, [edge.py](edge.py) for execution, [cloud.py](cloud.py) for reassignment and [memory.py](memory.py) for events and evidence. SDK agents use cloud Qwen3.8-27B for language, viewpoint selection and visual review. They share local OWLv2 weights on the same GPU and keep queries, image caches and mission state separate.

## Simulation

For the WRP indoor suite, run `python -m uav_agent.airsim_run mission --backend local --output outputs/search`. This uses a synthetic room with CPU vision and requires no external benchmark. See the [indoor guide](../../docs/WRP_INDOOR.md) for direct AirSim, original WRP scoring and the shared CLI and Web `cloud_vision` profile.

From the repository root on Windows, use the existing `uav_agent` conda environment for the model. PyTorch with CUDA, torchvision, Transformers 4.57 and Pillow are available there. The fixture run only requires Pillow.

```powershell
$env:PYTHONPATH = 'src;robot'
python -m uav_agent simulate
conda activate uav_agent
python -m uav_agent simulate --edge-model D:\models\InternVL3_5-1B-HF --scene dense --max-actions 36 --instruction 'Find a blue water bottle, then return to the starting point and land.'
python -m uav_agent simulate --edge-model D:\models\InternVL3_5-1B-HF --instruction 'Survey three viewpoints and describe the room, then return home and land.'
```

The deterministic room fixture verifies coverage, cancellation and evidence collection. The instruction commands exercise the actual 1B model on the simulated camera images. `dense` has six obstacles, limited map range, line-of-sight occlusion and a bottle about 5.5 meters away. Use `dense-empty` as a negative control. `--max-actions` sets the combined movement and observation budget. The result includes the path distance, detours, clearance violations, repeated view and translation counts, and visibility from the synthetic camera. The room uses its own grid planner. SDK and PX4 behaviour can be tested separately with `robot_sdk.sim.run_sim`.

Pass `--exploration-strategy frontier` to test frontier filtering with the same simulated scene and edge model. `model_viewpoint_choices` counts selection requests to the model. `frontier_viewpoints` counts selected viewpoints that can observe an occupancy frontier.

To watch a run in the browser, start the loopback viewer and open [the simulation page](http://127.0.0.1:8784/). The start button runs the same instruction harness and keeps the finished path on screen. The viewer camera refreshes independently of the model's saved observations.

The candidate-generation view shows the local occupancy slice, the grid filters, the scored shortlist and the actual selected waypoint. Switch between decisions with the previous and next buttons or follow the current decision live. The instrumented run saves its decision snapshots in `waypoint_traces.json` without changing the model's context.

Add `--scene doorway --map-limited` to the simulation or viewer command to test exploration through a doorway with `bounds` omitted.

```powershell
python -m uav_agent.simulation_viewer --edge-model D:\models\InternVL3_5-1B-HF
```

Both entry points can run `map_area` with the deterministic LiDAR fixture. Read the saved `.uavmap` under `maps/` in the reported run directory. An incomplete survey can still save a readable partial map.

```powershell
python -m uav_agent simulate --instruction '全局建图，保存为 corridor'
python -m uav_agent.simulation_viewer --scene room --instruction '全局建图，保存为 corridor'
```

For the optional WRP coordinator, keep this SSH tunnel open in another shell.

```powershell
ssh -N -o ExitOnForwardFailure=yes -p 5110 -L 127.0.0.1:18180:127.0.0.1:18000 wrp@10.212.253.23
```

```powershell
python -m uav_agent simulate --cloud-url http://127.0.0.1:18180/v1 --edge-model D:\models\InternVL3_5-1B-HF
```

The cloud simulation uses two independent simulated robots and a shared list of candidate areas. It exercises plan dispatch, partial progress, reallocation and stopping peers after a positive result. Each robot's events and images are recorded under `outputs/harness/`. Only compact text and structured reports are passed to the cloud.

## Single robot instruction

Saved maps can be used by the single-robot instruction agent. See
[the saved-map profile](../../examples/harness_saved_map_search.json). Set `saved_maps.directory`
relative to the mission JSON file. `saved_maps.initial` optionally loads a map before the instruction;
otherwise request `load map <name>` / `加载地图 <名称>` as a step. Names refer to `.uavmap` files in that
directory, including maps produced by the fleet console. File paths are configured by the operator;
the model supplies a map name rather than a generated path.

The instruction compiler exposes three map skills: `load_map`, `start_mapping`, and `save_map`.
For example, `开始建图，然后巡检三个视点，然后保存地图为 corridor，最后返回起点并降落`
captures registered scans during ordinary mission steps. `save map corridor` / `保存地图为 corridor`
finishes that capture; when a map is already loaded it exports another copy. Existing files are retained.
With no `--execute`, the harness validates map names and instructions without executing these steps.
An explicit `saved_maps.initial` performs read-only localization during preflight.

After loading, independent current scans must confirm registration. When the initial camera scan
leaves the target unresolved, the agent selects a viewpoint on the registered, connected free-space
map using estimated new camera coverage and route length. It checks the first short leg against the
live map and replans at each stop. Session changes, invalid alignment or expired verification block
map-guided motion. The saved file contains geometry and carries no prior object labels.

Without a loaded map the agent explores using the live map. OWL profiles also collect registered
scans in the background. When enough data is available after confirmed landing, the agent saves a
partial `search-YYYYMMDD-HHMMSS.uavmap` in the configured directory. Explicit capture and save
steps retain control of their own files. See [cloud search examples](../../docs/WRP_INDOOR.md#环视后如何搜索).
This integration supports one instruction agent. Independent multi-device relocalization has synthetic
tests; simultaneous real multi-aircraft search and inter-aircraft avoidance require separate validation.

Read-only localization validation does not load the language model or send motion commands:

```powershell
$env:PYTHONPATH = 'src;robot'
python -m uav_agent.map_check --device OWL-01 --directory maps/survey --map 20261208-113248 --samples 3 --output outputs/map_validation/owl01-ground.json
python -m uav_agent run --config examples/harness_saved_map_search.json
```

The map check reports scan-to-map fitness, residual RMSE and registration repeatability. These are
consistency measurements. Use `--reference-position X Y Z` with an independently measured position
in the saved map to report a reference position error. The search profile's map name, target and bounds
must match the actual environment before execution.

Python in `src/`, `robot/robot_sdk/` and their tests follows the root Ruff configuration: Python 3.10,
110 columns, single quotes, sorted imports, four-space indentation and LF endings. Legacy AirSim
experiments in `agent/` and `analysis/` remain a separate execution environment.

```powershell
python -m pip install ".[survey,dev]"
python -m ruff check src robot/robot_sdk tests robot/tests
python -m ruff format --check src robot/robot_sdk tests robot/tests
```

Connect the target OWL and start its deployed SDK using the fleet CLI or the [fleet console](http://127.0.0.1:8770/multi.html). The example profiles require `backend: ego_planner`. Check EGO control ownership as described in [the robot SDK documentation](../../robot/README.md). Copy [the example](../../examples/harness_search.json), set `robots[].id` to the target in [fleet.json](../../robot/fleet.json), fill in the instruction and check the allowed flight volume before executing. Search and survey generate viewpoints during the mission.

For robots without `host` in the mission file, the harness uses the same inventory as the console. On Windows, connect to the OWL's hotspot first. The default inventory selects the adapter currently connected to that SSID, and the harness opens its SSH tunnel through that adapter to read the robot's SDK credentials. Use `--fleet-config <path>` if the console was started with a custom inventory. Direct SDK profiles can still supply `host`, optional `port` and `token_env`.

```powershell
conda activate uav_agent
$env:PYTHONPATH = 'src;robot'
python -m robot_sdk.fleet --start-sdk OWL-02 --require-backend ego_planner
python -m uav_agent run --config examples/harness_search.json
python -m uav_agent run --config examples/harness_search.json --instruction 'Find a water bottle, then return home and land.' --execute
```

After landing and disarming, run `python -m robot_sdk.fleet --stop-sdk OWL-02` from the same computer.

Reuse the same JSON for follow-up missions and pass `--instruction` to replace the instruction text. The launch command retains the configured timeout, exploration budget, clearance, and model settings.

The preflight command reads SDK state and camera and prints the interpreted steps. `--execute` enables the selected skills. Use explicit relative distances and angles for instructions such as “move forward 0.25 meters, turn left 30 degrees, describe the view and return home.” Ground robots omit flight capability. The bounds and landing areas must fit the cleared space. EGO independently plans the intervening path, so the entire flight volume needs room for avoidance.

An instruction can specify its takeoff height and hold time. For example, “take off to the height of 0.95 metre, then keep it for 3 seconds, finally land” requests a 0.95 m takeoff and a three-second hold. An explicit height overrides `mission.takeoff_height_m` and must fit the configured bounds if present.

Set `mission.takeoff_clearance_m` to check horizontal clearance around the vertical climb against the current occupancy map. Omit it to use the robot's usual takeoff checks. This setting applies only to takeoff. `exploration.clearance_m` and the SDK trajectory safeguards apply during navigation.

`mission.bounds` is optional for `instruction` missions. If supplied, it limits waypoint locations relative to the start. To explore without a preset box, remove `bounds`. The harness extends the search at the current hover height through connected corridors where a recent scan provides free-space evidence. Walls block straight candidates and a visible opening can unlock new ones. Timeout, action budget and maximum leg length still apply during exploration.

For bounded EGO missions requiring observed free space, return-home sends a direct goal only when the full corridor is verified. If blocked or only partly visible, the agent selects one segment at a time using the outbound trail and observed free space. Each segment must fit `max_leg_m` from the measured departure and pass fresh LiDAR, battery, flight authority and mission bounds checks. The SDK still checks the complete planned trajectory. An explicit `mission_bounds_plan_rejected` before execution permits one retry after a settled hold with sufficient reserve. Short legs split at the midpoint and longer returns use the segmented planner. The event includes `rejected_bounds` when available. Control violations and unclassified errors never authorize a retry.

Other EGO returns can send the mission origin directly after verifying the destination against a fresh local map. The remaining mission time and the SDK goal deadline bound the return. Other backends can follow previously visited waypoints with fresh corridor checks and local recovery.

Set `mission.exploration.max_leg_m` to the maximum distance of an exploration leg, from `spacing_m` up to `3.0` meters. The map and viewpoint ranking determine the actual distance. Set `mission.exploration.max_actions` to an integer from `1` to `1000`. The action budget is shared by all exploration steps in the instruction. At the start of each step, the harness initially divides the remaining budget among the remaining exploration steps.

`mission.timeout_s` sets the total mission time in seconds. Set `mission.return_time_reserve_s` to a positive number below that timeout to stop exploration and start a later `return_home` step when that many seconds remain. The default is `0`, which disables early return based on remaining time. The mission deadline and battery thresholds still apply.

Missions without bounds require the updated SDK endpoint `GET /map3d?free=1`. OWL derives free voxels from the registered per-scan LiDAR cloud and timestamped odometry. The `mapping.free_cloud_topic` and `mapping.lidar_offset_m` options select the registered scan and its sensor origin relative to odometry. Missing or stale data blocks map-based movement. Thin or poorly sensed objects still depend on the coverage of the live sensors and planner.

During exploration, the harness remembers visited cells, observed headings and a rough estimate of which nearby cells were visible. It ranks new views by expected coverage and spatial separation, then lets Qwen choose from the shortlist. It can transit through visited cells to reach another branch. Reaching the action budget records an incomplete search and runs the remaining requested steps. Searches require a current local occupancy map and two distinct frames to confirm a target.

For live control, pass `--assignments <path>` and replace that JSON file atomically with a higher source revision. Instruction missions accept `hold`, `execute` and `cancel`. `hold` waits for another assignment, subject to the mission deadline. `cancel` ends the mission and invokes recovery or landing when flight is owned. Legacy configurations with `target` and `waypoints` accept `--coordinated` and `search` assignments with configured area IDs.

```json
{"revision":2,"assignments":{"OWL-02":{"mode":"hold"}}}
```

Each run prints the directory that holds `events.sqlite3` and, when captured, `observations/`. The events record which plan revision selected a skill, whether the robot arrived, and the images that supported a finding. When a local map is available, the read-only waypoint preview records the nearest occupied voxel along the direct segment. A blocked segment can still be navigable when EGO finds a detour. Reported coordinates locate the observing robot. Computing the target's position would require a calibrated depth or multi-view projection.

The [photo mission example](../../examples/harness_photo_mission.json) searches for three named subjects in order and returns to the start. Each required photo must pass before the next task step executes. A failed prerequisite skips later task steps and still allows return-home and landing. The model verifies that the target is recognizable and checks its full outline when the instruction requests the whole subject. A visual target can include an optional text requirement. Saved photos are the original camera JPEGs in the run's `photos/` directory, with the observation pose and frame recorded in SQLite.

Near a viewpoint, the harness can capture and analyze a frame while the current waypoint is finishing. It reuses the result only when the measured position and heading at arrival still match. A photography waypoint can hold at a stable measured pose near the requested point and record `view_pose_ready`. General EGO waypoint arrival still uses the SDK's arrival criteria. At a previously photographed viewpoint it can check a nearby, recent frame for the next subject before rotating. Final photos come from a current observation. A profile with `gimbal` can adjust pitch when the framing box touches the top or bottom of the image.

In `robots[]`, `min_battery` defaults to 20%. `return_battery_threshold` defaults to 10 percentage points above `min_battery`, capped at 100%, and must exceed it. The existing `return_battery_reserve` setting supplies the offset when the absolute threshold is omitted. The aircraft SDK also enforces its configured `min_takeoff_battery` and `min_flight_battery`. Set the return threshold above the SDK flight minimum if that minimum is customized. If charge drops below the movement minimum before returning, the task records that failure and proceeds to landing.

CLI flight runs acquire exclusive SDK control, as do Web runs. Cleanup releases ownership after the SDK confirms landing and disarm. If a disconnected CLI run leaves ownership unverified, its events include a run ID. After reconnecting, run `python -m uav_agent run --config <single-device-profile> --recover-ownership <run-id>` to finish recovery under that ID.

An instruction such as “Find a red tree, then fly close to it, then hover for 3 seconds and land” binds the approach to the red tree and only proceeds to hover after the range check passes. The same range check applies to approach photos. `mission.photo_max_distance_m` defaults to `3.0`, and the estimated upper distance must be within that cap. Use `mission.photo_distance_m` to require a specific interval. The `visual_estimate` source combines measured movement toward the subject with the change in its apparent size. The result records the estimate and its interval. `robots[].camera_horizontal_fov_deg` defaults to `72` and can be set to the camera's calibrated field of view. The `aligned_depth` source uses timestamp-matched depth from the robot and continues to be selected by configurations that specify `mission.photo_distance_m` alone. On OWL, set `aligned_range: true` with `camera: gimbal` in the SDK for that mode. `exploration.clearance_m` controls clearance when checking straight waypoint segments. EGO plans the flown trajectory with its own obstacle settings.

The first visual search in a flight starts with an in-place scan of up to 360 degrees before translation. The default 72-degree camera field of view uses eight 45-degree turns, with target detection at each overlapping view, ending at the original heading for a full sweep. For a target with a requested inscription, the scan can end early once the complete text and object attributes match. Sightings are retained and rechecked after the scan before approach or photography. Existing turn, localization, battery and time checks still apply. A failed turn aborts the mission instead of falling back to translation. The default 16 scan actions are reported separately in `initial_scan_actions`. They count against the overall mission time, leaving `mission.exploration.max_actions` available for subsequent exploration. `mission.exploration.initial_search_scan` defaults to `true`. Explicit `false` retains the older search behavior. Mapping and atomic motion tasks do not perform this scan.

Once an approach target is confirmed, that step retains it instead of falling back to unrelated frontier exploration. An unavailable approach is checked again against fresh observations and maps, up to three consecutive failures. A lost target gets at most two in-place bearing rechecks. If those checks fail, the step reports an inconclusive result and the instruction's return/landing steps still run. No clearance thresholds are reduced by this recovery. `approach_target_locked`, `approach_path_recheck`, `approach_target_reacquire`, and `approach_target_unavailable` expose these transitions. `photo_approach_candidate.checks` records each candidate's rejection reason and configured clearance.

The run database stores semantic sightings keyed by robot, odometry epoch and target. It preserves unverified clues when a candidate needs another view, including when it touches the image edge. The harness can index an upcoming target while the robot is moving. When that step becomes active, it can revisit the recorded viewpoint and turn the body to center the target. A finding requires two current frames. Photography requires a current frame that passes the requested criteria. Events `initial_search_scan_started`, `initial_search_scan_view` and `initial_search_scan_completed` identify the scan; `visual_detector_selected` and `open_detection_result` distinguish model-only checks from OWLv2 candidate detection, including zero-candidate results.

SDK missions require both `open_vocabulary` and `cloud_vision`. Set `open_vocabulary.model_path` to a local OWLv2 checkpoint directory. The default device is `cuda:0` and the default threshold is `0.18`. The agent expands Qwen's English category and attributes into appearance, occlusion and edge prompts. Per-subject `queries` override the templates. The run records the prompts in `mission_started.visual_queries`. Subjects share one detector pass per unique frame while cached.

During search legs, OWLv2 samples fresh frames locally and reports candidate boxes in `in_flight_candidates`. Use `in_flight_vision_summary.rejection_reasons` to diagnose missing pose data. Two consistent side detections on distinct frames can request an in-place turn after arrival. A clipped stationary view can also request this check. The turn uses the standard clearance and return checks. Only fresh images after the turn can confirm the target. At viewpoints Qwen reviews crops for category, attributes, framing and requested text. An empty detection sends no image for review. Scene descriptions send the camera view. The console manages the SSH tunnel for the supplied profiles. For standalone CLI use, provide a reachable endpoint before running a mission.

With `exploration.occlusion_aware` enabled, live frontier searches share unresolved sightings between the survey and the target check. Two distinct views with compatible sight lines can prioritize a lateral viewpoint from the neighbours already checked against the live flight corridor. Depth or triangulation helps aim the camera. If both are missing, the camera coverage range is used only for aiming. A hypothesis never authorizes an approach, completes a photo, or combines partial inscriptions. The search allows up to three attempts per repeated hint and six per target description. Look for `occlusion_hint_repeated` and `side_review_requested` in the run log.

Moving edge hints must be fresh within 2.5 seconds of arrival. The agent can retain one during stationary crop review for up to 20 seconds from capture while checking position, epoch and plan revision. An explicit turn clearance denial suppresses other search turns in that cell for 30 seconds. A blocked edge review can request one alternate viewpoint under the same search budget. The log records `turn_position_blocked` and `edge_recheck_deferred`. Qwen reviews a single enclosing OWLv2 proposal for near-duplicate fragments of comparable confidence.

Set `mission.exploration.strategy` to `frontier` to filter general search viewpoints by the boundary between recorded free cells and unknown cells. The harness accumulates the flight-height slice within the current odometry epoch. After checking the local 3D corridor, it prefers viewpoints that can see more unknown cells from nearby and removes similar viewpoints. Qwen chooses when multiple options survive. A single option can execute directly. When a nearby frontier is out of view, the harness can approach it through known corridors. The strategy requires observed free space. The configuration default is `heuristic`.

```json
{"cloud_vision": {"base_url": "http://127.0.0.1:18180/v1", "model": "qwen3.8-27b"}, "open_vocabulary": {"model_path": "D:/models/owlv2-base-patch16-ensemble", "device": "cuda:0", "queries": {"一颗绿色的树": ["a green conical tree", "an artificial green tree"], "a sign": ["a blue sign with white lettering"]}}}
```

When fresh free-space sampling cannot verify a reverse leg, the harness can reuse a recorded corridor only if it previously verified and flew that leg, the obstacle planner and current map are still healthy, and current occupancy leaves the requested clearance. This keeps a known return leg available through brief sampling gaps while still rejecting a newly observed obstruction.
