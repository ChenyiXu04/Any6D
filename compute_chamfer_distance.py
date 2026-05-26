"""
计算 Chamfer Distance 的独立脚本

用法:
    python compute_chamfer_distance.py \\
        --pred_pose results/demo_mustard/demo_mustard_initial_pose.txt \\
        --gt_pose   results/demo_mustard/demo_mustard_gt_pose.txt \\
        --pred_mesh results/demo_mustard/final_mesh_demo_mustard.obj \\
        --gt_mesh   data/models/006_mustard_bottle/textured_simple.obj \\
        [--thres 0.02]

输出: 打印 Chamfer Distance (单位: cm), 数值越小表示预测越准
"""

import argparse
import numpy as np
import trimesh
import open3d as o3d
from scipy.spatial import cKDTree


def to_homo(pts):
    """将 (N,3) 点云转为齐次坐标 (N,4)"""
    return np.concatenate((pts, np.ones((pts.shape[0], 1))), axis=-1)


def transform_pts(pts, tf):
    """用 4×4 变换矩阵 tf 变换点云 pts (N,3)"""
    return (tf[:3, :3] @ pts.T + tf[:3, 3:4]).T


def chamfer_distance_between_clouds_mutual(pts1, pts2):
    """
    双向 Chamfer Distance
    CD = 0.5 * (mean_{x∈pts1} min_y||x-y|| + mean_{y∈pts2} min_x||x-y||)
    """
    kdtree1 = cKDTree(pts1)
    dists1, _ = kdtree1.query(pts2)  # pts2 → pts1 最近邻距离

    kdtree2 = cKDTree(pts2)
    dists2, _ = kdtree2.query(pts1)  # pts1 → pts2 最近邻距离

    return 0.5 * (dists1.mean() + dists2.mean())


def load_pose(txt_path):
    """从 .txt 加载 4×4 齐次变换矩阵"""
    pose = np.loadtxt(txt_path)
    assert pose.shape == (4, 4), f"位姿文件 {txt_path} 需要是 4×4 矩阵, 实际 shape={pose.shape}"
    return pose


def compute_chamfer_distance(pred_pose, gt_pose, pred_mesh, gt_mesh, thres=0.02,
                             n_samples=99999, voxel_size=0.005, verbose=True):
    """
    完整复现 Any6D 的 calculate_chamfer_distance_gt_mesh 逻辑

    Args:
        pred_pose: 预测位姿 (4,4)
        gt_pose:   GT 位姿 (4,4)
        pred_mesh: 预测网格 (trimesh.Trimesh)
        gt_mesh:   GT 网格 (trimesh.Trimesh)
        thres:     ICP 匹配阈值 (米), 默认 0.02
        n_samples: 采样点数, 默认 99999
        voxel_size:体素降采样大小 (米), 默认 0.005
        verbose:   是否打印中间过程

    Returns:
        chamfer_dis: Chamfer Distance (单位: cm)
    """

    # Step 1: 从网格表面采样点
    gt_pts, _ = trimesh.sample.sample_surface(gt_mesh, n_samples)
    pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, n_samples)
    if verbose:
        print(f"  采样点: GT={len(gt_pts)}, Pred={len(pred_pts)}")

    # Step 2: 变换预测点到 GT 坐标系
    #   先应用 pred_pose, 再应用 inv(gt_pose) 转到 GT 坐标系
    transformed_pred_pts = transform_pts(pred_pts, pred_pose)
    transformed_pred_pts = transform_pts(transformed_pred_pts, np.linalg.inv(gt_pose))

    # Step 3: 体素降采样 (去除冗余点, 加速 ICP)
    pcd_pred = o3d.geometry.PointCloud()
    pcd_pred.points = o3d.utility.Vector3dVector(transformed_pred_pts)
    pcd_pred = pcd_pred.voxel_down_sample(voxel_size)

    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(gt_pts)

    if verbose:
        print(f"  降采样后: GT={len(pcd_gt.points)}, Pred={len(pcd_pred.points)}")

    # Step 4: 点对点 ICP 精配准
    reg_p2p = o3d.pipelines.registration.registration_icp(
        pcd_pred, pcd_gt, thres, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    if verbose:
        print(f"  ICP 收敛: fitness={reg_p2p.fitness:.4f}, inlier_rmse={reg_p2p.inlier_rmse:.6f}")

    # 应用 ICP 变换
    pred_pts_icp = (reg_p2p.transformation @ to_homo(transformed_pred_pts).T).T[:, :3]

    # Step 5: 计算双向 Chamfer Distance
    chamfer_dists = chamfer_distance_between_clouds_mutual(pred_pts_icp, gt_pts)
    chamfer_dis = float(chamfer_dists * 100)  # 米 → 厘米

    if verbose:
        print(f"  Chamfer Distance = {chamfer_dis:.4f} cm")

    return chamfer_dis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算预测位姿与 GT 位姿的 Chamfer Distance")
    parser.add_argument("--pred_pose", type=str, required=True,
                        help="预测位姿文件路径 (.txt, 4×4 矩阵)")
    parser.add_argument("--gt_pose", type=str, required=True,
                        help="GT 位姿文件路径 (.txt, 4×4 矩阵)")
    parser.add_argument("--pred_mesh", type=str, required=True,
                        help="预测网格文件路径 (.obj)")
    parser.add_argument("--gt_mesh", type=str, required=True,
                        help="GT 网格文件路径 (.obj)")
    parser.add_argument("--thres", type=float, default=0.02,
                        help="ICP 匹配阈值 (米), 默认 0.02")
    parser.add_argument("--n_samples", type=int, default=99999,
                        help="采样点数, 默认 99999")
    parser.add_argument("--voxel_size", type=float, default=0.005,
                        help="体素降采样大小 (米), 默认 0.005")
    parser.add_argument("--quiet", action="store_true",
                        help="不打印中间过程")

    args = parser.parse_args()

    print("=" * 60)
    print("Chamfer Distance 计算")
    print("=" * 60)

    # 加载位姿
    pred_pose = load_pose(args.pred_pose)
    gt_pose = load_pose(args.gt_pose)
    print(f"  预测位姿: {args.pred_pose}")
    print(f"  GT 位姿:   {args.gt_pose}")

    # 加载网格
    print(f"  预测网格: {args.pred_mesh}")
    pred_mesh = trimesh.load(args.pred_mesh)

    print(f"  GT 网格:   {args.gt_mesh}")
    gt_mesh = trimesh.load(args.gt_mesh)

    print("-" * 60)

    # 计算 Chamfer Distance
    cd = compute_chamfer_distance(
        pred_pose, gt_pose, pred_mesh, gt_mesh,
        thres=args.thres,
        n_samples=args.n_samples,
        voxel_size=args.voxel_size,
        verbose=not args.quiet
    )

    print("=" * 60)
    print(f"  结果: Chamfer Distance = {cd:.4f} cm")
    print("=" * 60)
