import argparse
import os
import sys

import cv2
import numpy as np
import torch
import trimesh
import yaml
import nvdiffrast.torch as dr

from PIL import Image
from pytorch_lightning import seed_everything

from estimater import Any6D
from foundationpose.Utils import (
    align_mesh_to_coordinate,
    calculate_chamfer_distance_gt_mesh,
    get_bounding_box,
)
from sam2_instantmesh import *


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VGGT_CHECKPOINT = os.path.abspath(
    os.path.join(BASE_DIR, "../vggt-omega/checkpoints/vggt_omega_1b_512.pt")
)

glctx = dr.RasterizeCudaContext()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Any6D demo with optional VGGT-Omega depth prior.")
    parser.add_argument(
        "--ycb_model_path",
        type=str,
        default=os.path.join(BASE_DIR, "data"),
        help="Path to the YCB Video Models.",
    )
    parser.add_argument("--img_to_3d", action="store_true", help="Run InstantMesh + SAM2 mesh generation.")
    parser.add_argument(
        "--depth-source",
        type=str,
        choices=["sensor", "fused", "vggt"],
        default="sensor",
        help="Depth input for Any6D: raw sensor depth, VGGT-guided fusion, or VGGT RGB-only depth.",
    )
    parser.add_argument(
        "--vggt-checkpoint",
        type=str,
        default=DEFAULT_VGGT_CHECKPOINT,
        help="Path to the VGGT-Omega checkpoint.",
    )
    parser.add_argument(
        "--vggt-device",
        type=str,
        default="cuda:0",
        help="Device used for VGGT inference.",
    )
    parser.add_argument(
        "--vggt-conf-threshold",
        type=float,
        default=0.3,
        help="Minimum normalized VGGT confidence used for depth fusion.",
    )
    parser.add_argument(
        "--vggt-fusion-alpha",
        type=float,
        default=0.7,
        help="Blend ratio for confident VGGT depth when sensor depth is also valid.",
    )
    parser.add_argument(
        "--vggt-fusion-mode",
        type=str,
        choices=["fill_holes", "blend"],
        default="fill_holes",
        help="How to use VGGT depth with sensor depth. 'fill_holes' is safer; 'blend' is more aggressive.",
    )
    return parser.parse_args()


def build_vggt_depth_fusion(args: argparse.Namespace):
    if args.depth_source == "sensor":
        return None

    vggt_repo = os.path.abspath(os.path.join(BASE_DIR, "../vggt-omega"))
    if vggt_repo not in sys.path:
        sys.path.insert(0, vggt_repo)

    if not os.path.isfile(args.vggt_checkpoint):
        raise FileNotFoundError(f"VGGT checkpoint not found: {args.vggt_checkpoint}")

    from vggt_omega.models import VGGTOmega
    from vggt_depth_fusion import VGGTDepthFusion

    print(f"Loading VGGT-Omega checkpoint from {args.vggt_checkpoint}")
    model = VGGTOmega().to(args.vggt_device).eval()
    state_dict = torch.load(args.vggt_checkpoint, map_location="cpu")
    model.load_state_dict(state_dict)

    rgb_only = args.depth_source == "vggt"
    print(
        f"Using depth source '{args.depth_source}' "
        f"(rgb_only={rgb_only}, conf_threshold={args.vggt_conf_threshold}, "
        f"fusion_alpha={args.vggt_fusion_alpha}, fusion_mode={args.vggt_fusion_mode})"
    )
    return VGGTDepthFusion(
        vggt_model=model,
        rgb_only=rgb_only,
        conf_threshold=args.vggt_conf_threshold,
        fusion_alpha=args.vggt_fusion_alpha,
        fusion_mode=args.vggt_fusion_mode,
        device=args.vggt_device,
    )


def write_depth_artifacts(save_path: str, sensor_depth: np.ndarray, depth_fusion) -> None:
    if depth_fusion is None or depth_fusion.last_depth_output is None:
        return

    np.save(os.path.join(save_path, "sensor_depth.npy"), sensor_depth)
    np.save(os.path.join(save_path, "vggt_depth.npy"), depth_fusion.last_depth_vggt)
    np.save(os.path.join(save_path, "vggt_depth_conf.npy"), depth_fusion.last_depth_conf)
    np.save(os.path.join(save_path, "depth_used_by_any6d.npy"), depth_fusion.last_depth_output)


def main() -> None:
    seed_everything(0)
    args = parse_args()

    results = []
    demo_path = os.path.join(BASE_DIR, "demo_data")
    mesh_path = os.path.join(demo_path, "mustard.obj")

    obj = "demo_mustard" if args.depth_source == "sensor" else f"demo_mustard_{args.depth_source}"
    save_path = os.path.join(BASE_DIR, "results", obj)
    os.makedirs(save_path, exist_ok=True)

    depth_scale = 1000.0
    color = cv2.cvtColor(cv2.imread(os.path.join(demo_path, "color.png")), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(os.path.join(demo_path, "depth.png"), cv2.IMREAD_ANYDEPTH).astype(np.float32) / depth_scale
    Image.fromarray(color).save(os.path.join(save_path, "color.png"))

    label = np.load(os.path.join(demo_path, "labels.npz"))
    obj_num = 5
    mask = np.where(label["seg"] == obj_num, 255, 0).astype(np.bool_)

    if args.img_to_3d:
        cmin, rmin, cmax, rmax = get_bounding_box(mask).astype(np.int32)
        input_box = np.array([cmin, rmin, cmax, rmax])[None, :]
        mask_refine = running_sam_box(color, input_box)

        input_image = preprocess_image(color, mask_refine, save_path, obj)
        images = diffusion_image_generation(save_path, save_path, obj, input_image=input_image)
        instant_mesh_process(images, save_path, obj)

        mesh = trimesh.load(os.path.join(save_path, f"mesh_{obj}.obj"))
        mesh = align_mesh_to_coordinate(mesh)
        mesh.export(os.path.join(save_path, f"center_mesh_{obj}.obj"))
        mesh = trimesh.load(os.path.join(save_path, f"center_mesh_{obj}.obj"))
    else:
        mesh = trimesh.load(mesh_path)

    vggt_depth_fusion = build_vggt_depth_fusion(args)
    est = Any6D(
        symmetry_tfs=None,
        mesh=mesh,
        debug_dir=save_path,
        debug=2,
        vggt_depth_fusion=vggt_depth_fusion,
    )

    intrinsic_path = os.path.join(demo_path, "836212060125_640x480.yml")
    with open(intrinsic_path, "r") as file:
        data = yaml.load(file, Loader=yaml.FullLoader)

    intrinsic = np.array(
        [
            [data["depth"]["fx"], 0.0, data["depth"]["ppx"]],
            [0.0, data["depth"]["fy"], data["depth"]["ppy"]],
            [0.0, 0.0, 1.0],
        ]
    )
    np.savetxt(os.path.join(save_path, "K.txt"), intrinsic)

    pred_pose = est.register_any6d(
        K=intrinsic,
        rgb=color,
        depth=depth,
        ob_mask=mask,
        iteration=5,
        name="demo",
    )
    write_depth_artifacts(save_path, depth, vggt_depth_fusion)

    pose_list = label["pose_y"]
    index_list = np.unique(label["seg"])
    index = (np.where(index_list == obj_num)[0] - 1).tolist()[0]
    tmp = pose_list[index]
    gt_pose = np.eye(4)
    gt_pose[:3, :] = tmp

    gt_mesh = trimesh.load(
        os.path.join(args.ycb_model_path, "models/006_mustard_bottle/textured_simple.obj")
    )

    chamfer_dis = calculate_chamfer_distance_gt_mesh(gt_pose, gt_mesh, pred_pose, est.mesh)
    print(f"Chamfer distance ({args.depth_source} depth): {chamfer_dis}")

    np.savetxt(os.path.join(save_path, f"{obj}_initial_pose.txt"), pred_pose)
    np.savetxt(os.path.join(save_path, f"{obj}_gt_pose.txt"), gt_pose)
    est.mesh.export(os.path.join(save_path, f"final_mesh_{obj}.obj"))
    np.savetxt(os.path.join(save_path, f"{obj}_cd.txt"), [chamfer_dis])

    results.append(
        {
            "Object": obj,
            "Object_Number": obj_num,
            "Depth_Source": args.depth_source,
            "Chamfer_Distance": float(chamfer_dis),
        }
    )
    print(results[-1])


if __name__ == "__main__":
    main()
