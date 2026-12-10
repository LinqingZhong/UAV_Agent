#!/usr/bin/env bash
# Build a private FAR overlay. Never edit the vendor workspace or its robot dimensions.
set -eo pipefail
src=$1
ws=$2
test -f "$src/src/graph_planner.cpp" || { echo "Set GO2_FAR_SOURCE to the far_planner source package" >&2; exit 1; }
mkdir -p "$ws"
cd "$ws"
mkdir -p src/far_planner
cp -aL "$src/." src/far_planner/
python3 - <<'PY'
from pathlib import Path
p = Path("src/far_planner/src/graph_planner.cpp")
s = p.read_text()
start = s.index("void GraphPlanner::UpdateGoal(")
end = s.index("void GraphPlanner::ReEvaluateGoalPosition(", start)
body = s[start:end]
old = "float min_dist = FARUtil::kNearDist;"
if body.count(old) != 1 or "if (cur_dist < min_dist)" not in body:
    raise SystemExit("Unexpected FAR goal matching implementation")
# Always create a distinct goal. Leave free-space reprojection, obstacle
# validation, connectivity and all intermediate navigation nodes intact.
p.write_text(s[:start] + body.replace(old, "float min_dist = 0.0f;  // Go2: no goal snapping") + s[end:])
s = p.read_text()
anchor = "    if (is_origin_free) {"
if s.count(anchor) != 1 or "const Eigen::Vector3i ori_sub" not in s:
    raise SystemExit("Unexpected FAR terrain implementation")
# Occlusion of a route is not occupancy of the destination. Never infer
# traversability from missing terrain. Leave graph edges and local checks intact.
s = s.replace(anchor, """    Point3D probe = ori_pos_height;
    const bool measured_free = free_terrain_grid_->InRange(ori_sub) &&
        free_terrain_grid_->GetCell(free_terrain_grid_->Sub2Ind(ori_sub)) == FREE_BIT;
    const bool keep_for_detour = !is_origin_free && measured_free &&
        !ContourGraph::ReprojectPointOutsidePolygons(probe, FARUtil::kNearDist);
    if (is_origin_free || keep_for_detour) {""")
anchor = "                goal_ptr->position = new_p;"
if s.count(anchor) != 1:
    raise SystemExit("Unexpected FAR terrain projection")
s = s.replace(anchor, '''                RCLCPP_WARN(nh_->get_logger(), "Go2 terrain projection %.3f m", curd);
''' + anchor)
anchor = "                goal_ptr->position = current_goal_pos;"
if s.count(anchor) != 1:
    raise SystemExit("Unexpected FAR polygon projection")
s = s.replace(anchor, '''                RCLCPP_WARN(nh_->get_logger(), "Go2 polygon projection %.3f m", (current_goal_pos - origin_goal_pos_).norm_flat());
''' + anchor)
p.write_text(s)
PY
CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2 colcon build --base-paths src/far_planner --packages-select far_planner --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
