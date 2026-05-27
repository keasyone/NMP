import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.common import bit_proportional_edit

HAND_TRAJECTORY_LIFT = 0.2
HAND_TRAJECTORY_MAX_STEP = 4
HAND_TRAJECTORY_LIFT_START = 40
HAND_TRAJECTORY_LIFT_END = 100
HAND_TRAJECTORY_BLEND_FRAMES = 15
HAND_JOINT_NAMES = ("LeftHand", "RightHand")
FOOT_NAME_PARTS = ("foot", "toe")
BODY_COMPRESSION_FACTOR = 0.8
BODY_COMPRESSION_MAX_STEP = 4
BODY_COMPRESSION_START = 40
BODY_COMPRESSION_END = 100
BODY_COMPRESSION_BLEND_FRAMES = 15
TRAJECTORY_COMPRESSION_FACTOR = 0.8
TRAJECTORY_COMPRESSION_MAX_STEP = 4
TRAJECTORY_COMPRESSION_START = 40
TRAJECTORY_COMPRESSION_END = 100
TRAJECTORY_COMPRESSION_BLEND_FRAMES = 15
TRAJECTORY_CONST_SPEED_THRESHOLD = 0.4
LATERAL_EXPANSION_FACTOR = 1.4
LATERAL_EXPANSION_MAX_STEP = 4
LATERAL_EXPANSION_START = 40
LATERAL_EXPANSION_END = 100
LATERAL_EXPANSION_BLEND_FRAMES = 15


def require_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit(
            "Open3D is not installed in this environment. "
            "Install it in conda env nmp, e.g. `conda run -n nmp pip install open3d`."
        ) from exc
    return o3d


def load_nmp_module(pretrained_dir):
    from settings.setting import Configuration, Flag
    from demo.model.nmpmodule import NMPModule

    pretrained_dir = Path(pretrained_dir)
    config = Configuration(str(pretrained_dir / "setting_config.yaml"))
    flag = Flag(str(pretrained_dir / "setting_flag.yaml"))
    config.set_variables(flag)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wb_path = str(pretrained_dir).replace("\\", "/").rstrip("/") + "/"
    return NMPModule(config, flag, wb_path, device)


def make_line_set(o3d, points, bones, color):
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(np.asarray(bones, dtype=np.int32))
    line_set.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, dtype=np.float64), (len(bones), 1)))
    return line_set


def make_root_marker(o3d, radius=0.035):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    mesh.paint_uniform_color([0.95, 0.2, 0.16])
    return mesh


def character_root_position(demo):
    return demo.character_coord[:3, 3]


def visible_joint_indices(joint_count, finger_indices):
    return [idx for idx in range(joint_count) if idx not in finger_indices]


def visible_bone_links(bone_links, finger_indices):
    return [pair for pair in bone_links if pair[0] not in finger_indices and pair[1] not in finger_indices]


def make_joint_markers(o3d, points, joint_indices, radius=0.035):
    markers = []
    for idx in joint_indices:
        point = points[idx]
        marker = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        if idx == 0:
            marker.paint_uniform_color([0.95, 0.2, 0.16])
        elif idx in (45, 46, 49, 50):
            marker.paint_uniform_color([0.1, 0.65, 0.95])
        else:
            marker.paint_uniform_color([0.05, 0.65, 0.18])
        marker.translate(point)
        markers.append(marker)
    return markers


def update_joint_markers(markers, points, joint_indices):
    for marker, idx in zip(markers, joint_indices):
        marker.translate(points[idx] - np.asarray(marker.get_center()), relative=True)


def keyjoint_positions_from_paths(keyjoint_path):
    if not keyjoint_path:
        return None
    return np.stack([path.position for path in keyjoint_path.values()], axis=1)


def make_keyjoint_paths(o3d, keyjoint_positions):
    if keyjoint_positions is None:
        return []
    frame_count, keyjoint_count, _ = keyjoint_positions.shape
    tubes = []
    for key_idx in range(keyjoint_count):
        tubes.extend(make_path_tubes(o3d, keyjoint_positions[:, key_idx, :], 0, frame_count - 1, [0.65, 0.65, 0.65], radius=0.004))
    return tubes


def make_path_segment(o3d, points, start_frame, end_frame, color):
    start_frame = max(0, start_frame)
    end_frame = min(len(points) - 1, end_frame)
    if end_frame <= start_frame:
        return None
    segment_points = points[start_frame:end_frame + 1]
    lines = [[idx, idx + 1] for idx in range(len(segment_points) - 1)]
    return make_line_set(o3d, segment_points, lines, color)


def make_cylinder_between(o3d, start, end, radius, color):
    direction = end - start
    length = np.linalg.norm(direction)
    if length <= 1.0e-8:
        return None

    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=float(length), resolution=12)
    mesh.paint_uniform_color(color)

    direction = direction / length
    z_axis = np.asarray([0.0, 0.0, 1.0])
    axis = np.cross(z_axis, direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1.0e-8:
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        mesh.rotate(rotation, center=(0.0, 0.0, 0.0))
    elif np.dot(z_axis, direction) < 0.0:
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(np.asarray([np.pi, 0.0, 0.0]))
        mesh.rotate(rotation, center=(0.0, 0.0, 0.0))

    mesh.translate((start + end) * 0.5)
    return mesh


def make_path_tubes(o3d, points, start_frame, end_frame, color, radius=0.018):
    start_frame = max(0, start_frame)
    end_frame = min(len(points) - 1, end_frame)
    tubes = []
    for frame_idx in range(start_frame, end_frame):
        tube = make_cylinder_between(o3d, points[frame_idx], points[frame_idx + 1], radius, color)
        if tube is not None:
            tubes.append(tube)
    return tubes


def active_frame_ranges(values):
    ranges = []
    start = None
    for idx, value in enumerate(values):
        if value > 0.5 and start is None:
            start = idx
        elif value <= 0.5 and start is not None:
            ranges.append((start, idx - 1))
            start = None
    if start is not None:
        ranges.append((start, len(values) - 1))
    return ranges


def make_const_info_segments(o3d, demo, config):
    segments = []
    for const_idx, source_idx in enumerate(config.dataset.const_target_f):
        path = demo.keyjoint_path.get(source_idx)
        if path is None:
            continue
        for start_frame, end_frame in active_frame_ranges(demo.const_info[const_idx]):
            segments.extend(make_path_tubes(o3d, path.position, start_frame, end_frame, [0.95, 0.02, 0.02], radius=0.005))
    return segments


def hand_keyjoint_indices(config):
    return [
        config.dataset.joint_list.index(name)
        for name in HAND_JOINT_NAMES
        if name in config.dataset.joint_list
    ]


def foot_keyjoint_indices(config):
    return [
        idx
        for idx, name in enumerate(config.dataset.joint_list)
        if any(part in name.lower() for part in FOOT_NAME_PARTS)
    ]


def smoothstep(values):
    return values * values * (3.0 - 2.0 * values)


def lift_profile(frame_count, amount, start_frame, end_frame, blend_frames):
    profile = np.zeros(frame_count, dtype=np.float64)
    start = max(0, start_frame)
    end = min(frame_count - 1, end_frame)
    if start > end:
        return profile

    profile[start:end + 1] = amount

    ramp_start = max(0, start - blend_frames)
    if ramp_start < start:
        t = np.linspace(0.0, 1.0, start - ramp_start + 1, dtype=np.float64)[:-1]
        profile[ramp_start:start] = amount * smoothstep(t)

    ramp_end = min(frame_count - 1, end + blend_frames)
    if end < ramp_end:
        t = np.linspace(1.0, 0.0, ramp_end - end + 1, dtype=np.float64)[1:]
        profile[end + 1:ramp_end + 1] = amount * smoothstep(t)

    return profile


def compression_anchor_y(root_positions, keyjoint_positions, start_frame, end_frame):
    start = max(0, start_frame)
    end = min(len(root_positions) - 1, end_frame)
    if start > end:
        return 0.0

    samples = [root_positions[start:end + 1, 1]]
    for positions in keyjoint_positions.values():
        samples.append(positions[start:end + 1, 1])
    return float(np.min(np.concatenate(samples)))


def restore_motion_paths(demo, original_root_positions, original_keyjoint_positions):
    demo.movement_path.position[:] = original_root_positions
    demo.movement_path.velocity = demo._path_velocity_from_positions(demo.movement_path.position)

    for joint_idx, original in original_keyjoint_positions.items():
        path = demo.keyjoint_path.get(joint_idx)
        if path is not None:
            path.position[:] = original
            path.velocity = demo._path_velocity_from_positions(path.position)


def compression_axis_xz(root_positions, start_frame, end_frame):
    start = max(0, start_frame)
    end = min(len(root_positions) - 1, end_frame)
    if start > end:
        return np.asarray([1.0, 0.0, 0.0])

    axis = root_positions[end] - root_positions[start]
    axis[1] = 0.0
    axis_norm = np.linalg.norm(axis)
    if axis_norm <= 1.0e-8:
        return np.asarray([1.0, 0.0, 0.0])
    return axis / axis_norm


def lateral_axis_xz(root_positions, start_frame, end_frame):
    forward = compression_axis_xz(root_positions, start_frame, end_frame)
    return np.asarray([-forward[2], 0.0, forward[0]])


def compress_positions_along_axis(positions, center, axis, scale):
    offset = positions - center
    projected = offset @ axis
    positions[:] = positions + ((scale - 1.0) * projected)[:, None] * axis


def apply_trajectory_compression(demo, factor, start_frame, end_frame, blend_frames):
    profile = lift_profile(demo.frame_count, 1.0, start_frame, end_frame, blend_frames)
    scale = 1.0 + (factor - 1.0) * profile
    root_positions = demo.movement_path.position
    start = max(0, start_frame)
    end = min(demo.frame_count - 1, end_frame)
    if start > end:
        return

    center = (root_positions[start] + root_positions[end]) * 0.5
    center[1] = 0.0
    axis = compression_axis_xz(root_positions, start_frame, end_frame)

    compress_positions_along_axis(root_positions, center, axis, scale)
    demo.movement_path.velocity = demo._path_velocity_from_positions(root_positions)

    for path in demo.keyjoint_path.values():
        compress_positions_along_axis(path.position, center, axis, scale)
        path.velocity = demo._path_velocity_from_positions(path.position)


def apply_lateral_expansion(demo, factor, start_frame, end_frame, blend_frames):
    profile = lift_profile(demo.frame_count, 1.0, start_frame, end_frame, blend_frames)
    scale = 1.0 + (factor - 1.0) * profile
    root_positions = demo.movement_path.position
    start = max(0, start_frame)
    end = min(demo.frame_count - 1, end_frame)
    if start > end:
        return

    center = (root_positions[start] + root_positions[end]) * 0.5
    center[1] = 0.0
    axis = lateral_axis_xz(root_positions, start_frame, end_frame)

    compress_positions_along_axis(root_positions, center, axis, scale)
    demo.movement_path.velocity = demo._path_velocity_from_positions(root_positions)

    for path in demo.keyjoint_path.values():
        compress_positions_along_axis(path.position, center, axis, scale)
        path.velocity = demo._path_velocity_from_positions(path.position)


def apply_body_compression(demo, factor, start_frame, end_frame, blend_frames):
    profile = lift_profile(demo.frame_count, 1.0, start_frame, end_frame, blend_frames)
    scale = 1.0 + (factor - 1.0) * profile
    keyjoint_positions = {
        joint_idx: path.position
        for joint_idx, path in demo.keyjoint_path.items()
    }
    root_positions = demo.movement_path.position
    anchor_y = compression_anchor_y(root_positions, keyjoint_positions, start_frame, end_frame)

    demo.movement_path.position[:, 1] = anchor_y + (root_positions[:, 1] - anchor_y) * scale
    demo.movement_path.velocity = demo._path_velocity_from_positions(demo.movement_path.position)

    for path in demo.keyjoint_path.values():
        path.position[:, 1] = anchor_y + (path.position[:, 1] - anchor_y) * scale
        path.velocity = demo._path_velocity_from_positions(path.position)


def apply_hand_trajectory_lift(demo, config, amount, start_frame, end_frame, blend_frames):
    profile = lift_profile(demo.frame_count, amount, start_frame, end_frame, blend_frames)
    for joint_idx in hand_keyjoint_indices(config):
        path = demo.keyjoint_path.get(joint_idx)
        if path is not None:
            path.position[:, 1] = path.position[:, 1] + profile
            path.velocity = demo._path_velocity_from_positions(path.position)


def restore_const_info(demo, original_const_info, original_smth_const_info):
    demo.const_info[:] = original_const_info
    demo.smth_const_info[:] = original_smth_const_info


def recompute_smth_const_info(demo):
    for const_idx in range(len(demo.const_info)):
        demo.smth_const_info[const_idx] = bit_proportional_edit(demo.const_info[const_idx])


def const_speed_threshold(config):
    threshold = getattr(config.dataset, "speed_threshold", None)
    if threshold is None:
        return TRAJECTORY_CONST_SPEED_THRESHOLD
    return float(threshold)


def position_velocity_mask(positions, frame_time, threshold):
    if len(positions) <= 1:
        return np.zeros(len(positions), dtype=bool)

    velocity = np.zeros_like(positions)
    velocity[1:] = (positions[1:] - positions[:-1]) / frame_time
    velocity[0] = velocity[1]
    return np.linalg.norm(velocity, axis=1) >= threshold


def apply_fast_foot_const_info_mask(demo, config, threshold):
    foot_indices = set(foot_keyjoint_indices(config))
    for const_idx, source_idx in enumerate(config.dataset.const_target_f):
        if source_idx not in foot_indices:
            continue

        path = demo.keyjoint_path.get(source_idx)
        if path is None:
            continue

        fast_frames = position_velocity_mask(path.position, demo.frame_time, threshold)
        demo.const_info[const_idx, fast_frames] = 0.0


def set_hand_const_info(demo, config, active, start_frame, end_frame):
    if not active:
        return

    start = max(0, start_frame + 5)
    end = min(demo.frame_count - 1, end_frame - 5)
    if start > end:
        return

    hand_indices = set(hand_keyjoint_indices(config))
    for const_idx, source_idx in enumerate(config.dataset.const_target_f):
        if source_idx in hand_indices:
            demo.const_info[const_idx, start:end + 1] = 1.0


def update_line_set(o3d, line_set, points):
    line_set.points = o3d.utility.Vector3dVector(points)


def configure_camera(vis, demo):
    keyjoint_positions = keyjoint_positions_from_paths(demo.keyjoint_path)
    points = [demo.movement_path.position, demo.initial_pose[:, :3, 3]]
    if keyjoint_positions is not None:
        points.append(keyjoint_positions.reshape(-1, 3))
    all_points = np.concatenate(points, axis=0)
    lookat = all_points.mean(axis=0)

    view = vis.get_view_control()
    view.set_lookat(lookat)
    view.set_up([0.0, 1.0, 0.0])
    view.set_front([0.35, 0.38, -0.52])
    view.set_zoom(0.72)


def lock_camera_up(vis):
    vis.get_view_control().set_up([0.0, 1.0, 0.0])


def make_dummy_pose(demo, frame_idx):
    pose = demo.initial_pose.copy()
    root_target = demo.movement_path.position[frame_idx]
    pose[0, 0, 3] = root_target[0]
    pose[0, 2, 3] = root_target[2]
    return pose


def run_viewer(demo, nmp):
    o3d = require_open3d()

    frame_count = demo.frame_count
    frame_interval = demo.frame_time
    local_pose = make_dummy_pose(demo, 0)
    demo.set_pose(local_pose)
    joint_points = demo.get_joint_positions()
    finger_indices = set(nmp.config.dataset.finger_index)
    marker_joint_indices = visible_joint_indices(len(joint_points), finger_indices)
    skeleton_links = visible_bone_links(demo.bone_links, finger_indices)

    skeleton = make_line_set(o3d, joint_points, skeleton_links, [0.1, 0.35, 0.9])
    trajectory_lines = [[i, i + 1] for i in range(frame_count - 1)]
    root_path = make_line_set(o3d, demo.movement_path.position, trajectory_lines, [0.25, 0.25, 0.25])
    root_marker = make_root_marker(o3d)
    root_marker.translate(character_root_position(demo))
    joint_markers = make_joint_markers(o3d, joint_points, marker_joint_indices)
    keyjoint_paths = make_keyjoint_paths(o3d, keyjoint_positions_from_paths(demo.keyjoint_path))
    const_info_segments = make_const_info_segments(o3d, demo, nmp.config)
    original_root_positions = demo.movement_path.position.copy()
    original_keyjoint_positions = {
        joint_idx: path.position.copy()
        for joint_idx, path in demo.keyjoint_path.items()
    }
    original_const_info = demo.const_info.copy()
    original_smth_const_info = demo.smth_const_info.copy()

    playback = {
        "paused": False,
        "hand_lift_step": 0,
        "body_compression_step": 0,
        "trajectory_compression_step": 0,
        "lateral_expansion_step": 0,
    }

    def toggle_playback(_vis):
        playback["paused"] = not playback["paused"]
        return False

    def rebuild_edited_paths():
        restore_motion_paths(demo, original_root_positions, original_keyjoint_positions)
        restore_const_info(demo, original_const_info, original_smth_const_info)

        trajectory_compression_factor = TRAJECTORY_COMPRESSION_FACTOR ** playback["trajectory_compression_step"]
        apply_trajectory_compression(
            demo,
            trajectory_compression_factor,
            TRAJECTORY_COMPRESSION_START,
            TRAJECTORY_COMPRESSION_END,
            TRAJECTORY_COMPRESSION_BLEND_FRAMES,
        )

        lateral_expansion_factor = LATERAL_EXPANSION_FACTOR ** playback["lateral_expansion_step"]
        apply_lateral_expansion(
            demo,
            lateral_expansion_factor,
            LATERAL_EXPANSION_START,
            LATERAL_EXPANSION_END,
            LATERAL_EXPANSION_BLEND_FRAMES,
        )

        compression_factor = BODY_COMPRESSION_FACTOR ** playback["body_compression_step"]
        apply_body_compression(
            demo,
            compression_factor,
            BODY_COMPRESSION_START,
            BODY_COMPRESSION_END,
            BODY_COMPRESSION_BLEND_FRAMES,
        )

        hand_lift_amount = HAND_TRAJECTORY_LIFT * playback["hand_lift_step"]
        apply_hand_trajectory_lift(
            demo,
            nmp.config,
            hand_lift_amount,
            HAND_TRAJECTORY_LIFT_START,
            HAND_TRAJECTORY_LIFT_END,
            HAND_TRAJECTORY_BLEND_FRAMES,
        )
        set_hand_const_info(
            demo,
            nmp.config,
            playback["hand_lift_step"] > 0,
            HAND_TRAJECTORY_LIFT_START,
            HAND_TRAJECTORY_LIFT_END,
        )

        if playback["trajectory_compression_step"] > 0:
            apply_fast_foot_const_info_mask(demo, nmp.config, const_speed_threshold(nmp.config))
        recompute_smth_const_info(demo)

    def refresh_after_path_edit(_vis):
        nonlocal current, joint_points, keyjoint_paths, const_info_segments, last_tick
        rebuild_edited_paths()
        demo.initiate()
        current = 0
        joint_points = demo.get_joint_positions()

        for path_tube in keyjoint_paths:
            _vis.remove_geometry(path_tube, reset_bounding_box=False)
        for segment in const_info_segments:
            _vis.remove_geometry(segment, reset_bounding_box=False)

        keyjoint_paths = make_keyjoint_paths(o3d, keyjoint_positions_from_paths(demo.keyjoint_path))
        const_info_segments = make_const_info_segments(o3d, demo, nmp.config)
        for path_tube in keyjoint_paths:
            _vis.add_geometry(path_tube, reset_bounding_box=False)
        for segment in const_info_segments:
            _vis.add_geometry(segment, reset_bounding_box=False)

        update_line_set(o3d, root_path, demo.movement_path.position)
        update_line_set(o3d, skeleton, joint_points)
        update_joint_markers(joint_markers, joint_points, marker_joint_indices)
        root_marker.translate(character_root_position(demo) - np.asarray(root_marker.get_center()), relative=True)
        _vis.update_geometry(root_path)
        _vis.update_geometry(skeleton)
        for marker in joint_markers:
            _vis.update_geometry(marker)
        _vis.update_geometry(root_marker)
        last_tick = time.perf_counter()
        return False

    def lift_hands(_vis):
        playback["hand_lift_step"] = (playback["hand_lift_step"] + 1) % (HAND_TRAJECTORY_MAX_STEP + 1)
        return refresh_after_path_edit(_vis)

    def compress_body(_vis):
        playback["body_compression_step"] = (playback["body_compression_step"] + 1) % (BODY_COMPRESSION_MAX_STEP + 1)
        return refresh_after_path_edit(_vis)

    def compress_trajectory(_vis):
        playback["trajectory_compression_step"] = (
            playback["trajectory_compression_step"] + 1
        ) % (TRAJECTORY_COMPRESSION_MAX_STEP + 1)
        return refresh_after_path_edit(_vis)

    def expand_laterally(_vis):
        playback["lateral_expansion_step"] = (
            playback["lateral_expansion_step"] + 1
        ) % (LATERAL_EXPANSION_MAX_STEP + 1)
        return refresh_after_path_edit(_vis)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("Neural Motion Path Open3D Demo", width=1280, height=800)
    vis.register_key_callback(32, toggle_playback)
    vis.register_key_callback(ord("Q"), lift_hands)
    vis.register_key_callback(ord("W"), compress_body)
    vis.register_key_callback(ord("E"), compress_trajectory)
    vis.register_key_callback(ord("R"), expand_laterally)
    vis.add_geometry(root_path)
    vis.add_geometry(skeleton)
    vis.add_geometry(root_marker)
    for marker in joint_markers:
        vis.add_geometry(marker)
    for path_tube in keyjoint_paths:
        vis.add_geometry(path_tube)
    for segment in const_info_segments:
        vis.add_geometry(segment)

    render = vis.get_render_option()
    render.background_color = np.asarray([1.0, 1.0, 1.0])
    render.line_width = 4.0
    render.point_size = 5.0
    configure_camera(vis, demo)

    current = 0
    last_tick = time.perf_counter()
    running = True

    while running:
        now = time.perf_counter()
        if not playback["paused"] and now - last_tick >= frame_interval:
            current = (current + 1) % frame_count
            if current == 0:
                demo.initiate()
            
            joint_points = nmp.predict(demo, current)

            update_line_set(o3d, skeleton, joint_points)
            update_joint_markers(joint_markers, joint_points, marker_joint_indices)
            root_marker.translate(character_root_position(demo) - np.asarray(root_marker.get_center()), relative=True)

            vis.update_geometry(skeleton)
            for marker in joint_markers:
                vis.update_geometry(marker)
            vis.update_geometry(root_marker)
            last_tick = now

        running = vis.poll_events()
        lock_camera_up(vis)
        vis.update_renderer()

    vis.destroy_window()


def main():
    parser = argparse.ArgumentParser(description="Open3D realtime demo for Neural Motion Path JSON input.")
    parser.add_argument("input", type=Path, nargs="?", default=Path("demo/input_from_bvh.json"))
    parser.add_argument("--pretrained-dir", type=Path, default=Path("demo/data/pretrained"))
    args = parser.parse_args()

    nmp = load_nmp_module(args.pretrained_dir)
    from demo.core.character import Character
    demo = Character(args.input, nmp)
    print(f"Loaded NMPModule on {nmp.device}")
    run_viewer(demo, nmp)


if __name__ == "__main__":
    main()
