import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_loaders.Bvh import Bvh
from data_loaders.Motion import Motion


DEFAULT_LAFAN1_KEYJOINT_INDICES = [0, 3, 5, 45, 46, 49, 50, 8, 9, 27, 28]
DEFAULT_LAFAN1_END_EFFECTOR_INDICES = [47, 51]
DEFAULT_LAFAN1_CONST_TARGET_INDICES = [5, 9, 13, 16, 20]
DEFAULT_LAFAN1_CONST_TARGET_SOURCE_INDICES = [5, 9, 28, 46, 50]
DEFAULT_LAFAN1_FOOT_CONTACT_SOURCES = {
    46: 47,
    50: 51,
}
DEFAULT_LAFAN1_FINGER_INDICES = {
    10, 11, 12, 13, 14,
    15, 16, 17, 18, 19,
    20, 21, 22, 23, 24,
    29, 30, 31, 32, 33,
    34, 35, 36, 37, 38,
    39, 40, 41, 42, 43,
}


def _demo_config(keyjoint_indices):
    return SimpleNamespace(
        dataset=SimpleNamespace(
            unit_scale=0.01,
            keyjoint_index=keyjoint_indices,
            end_effector_index=DEFAULT_LAFAN1_END_EFFECTOR_INDICES,
            const_target=DEFAULT_LAFAN1_CONST_TARGET_INDICES,
            const_target_f=DEFAULT_LAFAN1_CONST_TARGET_SOURCE_INDICES,
            speed_threshold=0.4,
            height_threshold=0.1,
        )
    )


def _demo_flag():
    return SimpleNamespace(model=SimpleNamespace(dataset="LaFAN1"))


def _frame_slice(frame_count, max_frames, stride):
    stop = frame_count if max_frames is None else min(frame_count, max_frames * stride)
    return slice(0, stop, stride)


def _display_indices(nodes, include_fingers):
    if include_fingers:
        return list(range(len(nodes)))
    return [idx for idx in range(len(nodes)) if idx not in DEFAULT_LAFAN1_FINGER_INDICES]


def _joint_frames(nodes, frame_slice, indices):
    return np.stack([nodes[idx].global_transforms[frame_slice, :3, 3] for idx in indices], axis=1)


def _bones(nodes, indices):
    index_map = {source_idx: display_idx for display_idx, source_idx in enumerate(indices)}
    pairs = []
    for source_idx in indices:
        node = nodes[source_idx]
        if node.parent is not None and node.parent.index in index_map:
            pairs.append([index_map[node.parent.index], index_map[source_idx]])
    return pairs


def _parents(nodes, indices):
    index_map = {source_idx: display_idx for display_idx, source_idx in enumerate(indices)}
    parents = []
    for source_idx in indices:
        node = nodes[source_idx]
        if node.parent is not None and node.parent.index in index_map:
            parents.append(index_map[node.parent.index])
        else:
            parents.append(-1)
    return parents


def _bone_offsets(nodes, indices):
    return np.stack([nodes[idx].rest_head_local for idx in indices], axis=0)


def _initial_pose_matrices(nodes, indices):
    matrices = []
    index_set = set(indices)
    for source_idx in indices:
        node = nodes[source_idx]
        if node.parent is None or node.parent.index not in index_set:
            matrices.append(node.global_transforms[0])
        else:
            matrices.append(node.local_transforms[0])
    return np.stack(matrices, axis=0)


def _keyjoint_indices(config, joint_count):
    return [idx for idx in config.dataset.keyjoint_index if idx < joint_count]


def _const_info(config, motion, frame_slice):
    frame_indices = range(*frame_slice.indices(motion.frame_count))
    const_info = np.zeros((len(config.dataset.const_target), len(list(frame_indices))), dtype=np.float64)
    frame_indices = range(*frame_slice.indices(motion.frame_count))
    for const_idx, source_idx in enumerate(config.dataset.const_target_f):
        contact_source = DEFAULT_LAFAN1_FOOT_CONTACT_SOURCES.get(source_idx)
        if contact_source is None:
            continue
        const_info[const_idx] = [
            1.0 if motion.contact[contact_source][frame_idx] else 0.0
            for frame_idx in frame_indices
        ]
    return const_info


def export_bvh_json(bvh_path, out_path, max_frames=None, stride=1, keyjoint_indices=None, include_fingers=True):
    keyjoint_indices = keyjoint_indices or DEFAULT_LAFAN1_KEYJOINT_INDICES
    config = _demo_config(keyjoint_indices)
    flag = _demo_flag()

    bvh = Bvh(str(bvh_path), config.dataset.unit_scale)
    motion = Motion(config, flag, bvh)
    frame_slice = _frame_slice(motion.frame_count, max_frames, stride)

    nodes = motion.joints
    display_indices = _display_indices(nodes, include_fingers)
    root_positions = motion.movement_path.trs[frame_slice, :3, 3]
    root_forward = motion.movement_path.trs[frame_slice, :3, 2]
    root_velocity = motion.movement_path.velocity[frame_slice]
    initial_pose = _initial_pose_matrices(nodes, display_indices)

    keyjoint_indices = _keyjoint_indices(config, len(nodes))
    keyjoint_positions = np.stack([
        motion.keyjoint_path[idx].trs[frame_slice, :3, 3] for idx in keyjoint_indices
    ], axis=1)
    const_info = _const_info(config, motion, frame_slice)

    data = {
        "fps": round(1.0 / motion.frame_time),
        "source": str(bvh_path),
        "coordinate_system": "XYZ source coordinates, Y-up. Viewer displays as X/Z/Y so Y is vertical.",
        "joint_names": [nodes[idx].name for idx in display_indices],
        "joint_source_indices": display_indices,
        "bones": _bones(nodes, display_indices),
        "parents": _parents(nodes, display_indices),
        "bone_offsets": _bone_offsets(nodes, display_indices).tolist(),
        "initial_pose": initial_pose.tolist(),
        "root_trajectory": {
            "positions": root_positions.tolist(),
            "forward": root_forward.tolist(),
            "velocity": root_velocity.tolist(),
        },
        "keyjoints": {
            "indices": keyjoint_indices,
            "names": [nodes[idx].name for idx in keyjoint_indices],
            "positions": keyjoint_positions.tolist(),
        },
        "const_info": {
            "target_indices": config.dataset.const_target,
            "source_indices": config.dataset.const_target_f,
            "shape": list(const_info.shape),
            "values": const_info.tolist(),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return len(root_positions), len(display_indices), len(keyjoint_indices)


def main():
    parser = argparse.ArgumentParser(description="Export demo BVH motion to the Plotly viewer JSON format.")
    parser.add_argument("bvh", type=Path, nargs="?", default=Path("demo/data/130_walk3_subject4.bvh"))
    parser.add_argument("--out", type=Path, default=Path("demo/input_from_bvh.json"))
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--exclude-fingers", dest="include_fingers", action="store_false", help="Remove finger joints from the exported skeleton.")
    parser.set_defaults(include_fingers=True)
    parser.add_argument(
        "--keyjoint-indices",
        type=int,
        nargs="+",
        default=None,
        help="BVH joint indices to export as keyjoints. Defaults to the LaFAN1 keyjoint set.",
    )
    args = parser.parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be at least 1")

    frame_count, joint_count, keyjoint_count = export_bvh_json(
        args.bvh,
        args.out,
        max_frames=args.max_frames,
        stride=args.stride,
        keyjoint_indices=args.keyjoint_indices,
        include_fingers=args.include_fingers,
    )
    print(
        f"Wrote {args.out} "
        f"({frame_count} frames, {joint_count} joints, {keyjoint_count} keyjoints)"
    )


if __name__ == "__main__":
    main()
