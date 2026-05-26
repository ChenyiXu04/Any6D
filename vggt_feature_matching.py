"""
VGGT-Ω 跨帧特征增强匹配模块 (Contribution 2)
=================================================
利用 VGGT-Ω 中间层 Transformer 特征增强 Any6D 的 nn_correspondences 匹配。

VGGT-Ω 的 Aggregator 在层 4, 11, 17, 23 缓存了中间特征 (B, S, T, 2*D)：
  - 前 D=1024 维：帧内自注意力特征（空间结构）
  - 后 D=1024 维：帧间交叉注意力特征（时序一致性）
  - T = 1 (camera) + 16 (register) + num_patches (spatial tokens)

本模块提取 patch tokens 并重排为空间特征图 (B, S, 2*D, H', W')，
支持多层特征融合，并桥接到 Any6D 的 nn_correspondences 函数。
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil
import gc
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ── 确保 vggt-omega 可导入 ──
_vggt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../vggt-omega"))
if _vggt_path not in sys.path:
    sys.path.insert(0, _vggt_path)


# Cached layer indices in VGGT-Ω aggregator (0-indexed)
VGGT_CACHED_LAYERS = [4, 11, 17, 23]


class VGGTFeatureMatcher:
    """
    VGGT-Ω cross-frame feature-enhanced matching module.

    Extracts multi-scale spatial features from VGGT-Ω's intermediate
    Transformer layers and uses them for correspondence matching.

    Parameters
    ----------
    vggt_model : torch.nn.Module
        A loaded VGGT-Omega model instance.
    device : str, default='cuda:0'
        Device to run inference on.
    feature_layers : list[int], optional
        Which cached layers to extract features from.
        Default: [4, 11, 17, 23] (all available).
    fusion_mode : str, default='concat'
        How to fuse multi-layer features:
        - 'concat': concatenate all layers (high-dim but most expressive)
        - 'avg': average across layers
    """

    def __init__(
        self,
        vggt_model: torch.nn.Module,
        device: str = 'cuda:0',
        feature_layers: Optional[List[int]] = None,
        fusion_mode: str = 'concat',
    ) -> None:
        self.model = vggt_model
        self.device = device
        self.feature_layers = feature_layers or VGGT_CACHED_LAYERS
        self.fusion_mode = fusion_mode

        self.model.eval()
        self.model.to(self.device)

    def set_device(self, device: str) -> None:
        """Move the VGGT-Ω model to a different device (e.g. for multi-GPU)."""
        if self.device != device:
            print(f"  [VGGTFeatureMatcher] Moving model from {self.device} to {device}")
            self.device = device
            self.model.to(device)
            torch.cuda.empty_cache()

    def _free_gpu_memory(self) -> None:
        """释放当前设备上的 GPU 缓存。"""
        if torch.cuda.is_available():
            device_id = 0 if self.device == 'cuda' else int(self.device.split(':')[-1])
            torch.cuda.synchronize(device_id)
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    @torch.no_grad()
    def extract_frame_features(
        self, rgb: np.ndarray
    ) -> Dict[str, torch.Tensor]:
        """
        Run VGGT-Ω and extract multi-scale spatial features for a single frame.

        Parameters
        ----------
        rgb : np.ndarray, shape (H, W, 3)
            RGB image in uint8.

        Returns
        -------
        dict with keys:
            - 'features': list of torch.Tensor, each (1, C_i, H', W') spatial feature maps
              for each requested layer
            - 'feature_fused': torch.Tensor, (1, C_total, H', W') fused feature map
            - 'depth': np.ndarray, (H, W) VGGT depth
            - 'depth_conf': np.ndarray, (H, W) confidence
        """
        H_orig, W_orig = rgb.shape[:2]

        # Prepare input via VGGT loading pipeline
        pil_img = Image.fromarray(rgb) if rgb.dtype == np.uint8 \
            else Image.fromarray((rgb * 255).astype(np.uint8))

        tmp_dir = tempfile.mkdtemp()
        try:
            tmp_path = os.path.join(tmp_dir, 'input.png')
            pil_img.save(tmp_path)

            from vggt_omega.utils.load_fn import load_and_preprocess_images
            images = load_and_preprocess_images(
                [tmp_path], mode="balanced", image_resolution=512, patch_size=16
            )
            images = images.to(self.device)

            with torch.inference_mode():
                predictions = self.model(images)

            intermediate = predictions["intermediate_features"]  # list of 24
            patch_token_start = predictions["patch_token_start"]  # int (typically 17)

            feature_maps = []
            for layer_idx in self.feature_layers:
                feat = self._layer_to_spatial_map(
                    intermediate[layer_idx],
                    patch_token_start,
                    images.shape[-2],
                    images.shape[-1],
                )
                feature_maps.append(feat)

            fused = self._fuse_features(feature_maps)

            depth = predictions.get("depth")
            depth_conf = predictions.get("depth_conf")

            result = {
                "features": feature_maps,
                "feature_fused": fused,
            }
            if depth is not None:
                depth_4d = self._prediction_to_bchw(depth, key="depth")
                depth_resized = F.interpolate(
                    depth_4d, size=(H_orig, W_orig), mode='bilinear', align_corners=False
                )
                result["depth"] = depth_resized[0, 0].detach().cpu().numpy()
            if depth_conf is not None:
                conf_4d = self._prediction_to_bchw(depth_conf, key="depth_conf")
                conf_resized = F.interpolate(
                    conf_4d, size=(H_orig, W_orig), mode='bilinear', align_corners=False
                )
                result["depth_conf"] = conf_resized[0, 0].detach().cpu().numpy()

            return result
        finally:
            if 'predictions' in locals():
                del predictions
            if 'intermediate' in locals():
                del intermediate
            if 'images' in locals():
                del images
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._free_gpu_memory()

    @torch.no_grad()
    def compute_correspondences(
        self,
        rgb_ref: np.ndarray,
        rgb_query: np.ndarray,
        mask_ref: np.ndarray,
        mask_query: np.ndarray,
        threshold: float = 0.9,
        max_corrs: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute correspondences between reference and query frames
        using VGGT-Ω enhanced features, then call Any6D's nn_correspondences.

        Parameters
        ----------
        rgb_ref : np.ndarray, (H, W, 3)
            Reference RGB image.
        rgb_query : np.ndarray, (H, W, 3)
            Query RGB image.
        mask_ref : np.ndarray, (H, W)
            Reference object mask (bool).
        mask_query : np.ndarray, (H, W)
            Query object mask (bool).
        threshold : float
            Matching threshold for nn_correspondences.
        max_corrs : int
            Maximum number of correspondences.

        Returns
        -------
        matches_ref : np.ndarray, (M, 2)
            (x, y) coordinates in reference image.
        matches_query : np.ndarray, (M, 2)
            (x, y) coordinates in query image.
        scores : np.ndarray, (M,)
            Matching scores.
        """
        # Extract features for reference frame
        ref_out = self.extract_frame_features(rgb_ref)
        feat_ref = ref_out["feature_fused"]    # (1, C, H', W')

        # 释放 ref 的其他数据（depth, conf 等不需要了）
        ref_out.clear()
        self._free_gpu_memory()

        # Extract features for query frame
        query_out = self.extract_frame_features(rgb_query)
        feat_query = query_out["feature_fused"]  # (1, C, H', W')
        query_out.clear()

        # Resize feature maps to original image resolution for pixel-level matching
        H_orig, W_orig = rgb_ref.shape[:2]
        feat_ref_resized = F.interpolate(
            feat_ref, size=(H_orig, W_orig), mode='bilinear', align_corners=False
        )
        feat_query_resized = F.interpolate(
            feat_query, size=(H_orig, W_orig), mode='bilinear', align_corners=False
        )

        mask_ref_t = torch.from_numpy(mask_ref.astype(np.float32)).to(self.device)
        mask_query_t = torch.from_numpy(mask_query.astype(np.float32)).to(self.device)

        from   metrics import nn_correspondences

        corrs = nn_correspondences(
            feat_ref_resized[0],
            feat_query_resized[0],
            mask_ref_t,
            mask_query_t,
            threshold=threshold,
            max_corrs=max_corrs,
        )

        if corrs is None:
            empty = np.zeros((0, 2), dtype=np.float32)
            return empty, empty.copy(), np.zeros((0,), dtype=np.float32)

        corrs_np = corrs.detach().cpu().numpy()
        matches_ref = np.stack([corrs_np[:, 1], corrs_np[:, 0]], axis=1).astype(np.float32)
        matches_query = np.stack([corrs_np[:, 3], corrs_np[:, 2]], axis=1).astype(np.float32)
        scores = np.ones((len(corrs_np),), dtype=np.float32)
        return matches_ref, matches_query, scores

    def _layer_to_spatial_map(
        self,
        layer_tensor: Optional[torch.Tensor],
        patch_token_start: int,
        H_feat: int,
        W_feat: int,
    ) -> Optional[torch.Tensor]:
        """
        Convert a cached layer tensor to a spatial feature map.

        Parameters
        ----------
        layer_tensor : torch.Tensor or None
            Shape (B, S, T, 2*D) if cached, else None.
        patch_token_start : int
            Index where patch tokens begin (typically 17).
        H_feat, W_feat : int
            Spatial dimensions of the patch grid after preprocessing.

        Returns
        -------
        spatial_feat : torch.Tensor or None
            Shape (B, 2*D, H', W') if layer is cached, else None.
            H' = H // patch_size, W' = W // patch_size
        """
        if layer_tensor is None:
            return None

        # layer_tensor: (B, S, T, 2*D) where T = 1 + 16 + num_patches
        # Extract patch tokens: skip camera(1) and register(16) tokens
        patch_tokens = layer_tensor[:, :, patch_token_start:, :]  # (B, S, P, 2*D)

        # Average across frames (S) and transpose: (B, 2*D, P)
        patch_tokens = patch_tokens.mean(dim=1)  # (B, P, 2*D)
        patch_tokens = patch_tokens.permute(0, 2, 1)  # (B, 2*D, P)

        # Reshape to spatial map
        B, C, P = patch_tokens.shape
        H_patches = H_feat // 16  # patch_size = 16
        W_patches = W_feat // 16
        if H_patches * W_patches != P:
            # Sometimes VGGT pads the image, adjust
            # Try to find the correct spatial arrangement
            possible_H = [h for h in range(1, P + 1) if P % h == 0]
            if possible_H:
                H_patches = min(possible_H, key=lambda h: abs(h - H_patches))
                W_patches = P // H_patches
            else:
                H_patches = int(round(np.sqrt(P)))
                W_patches = P // H_patches

        spatial_feat = patch_tokens.view(B, C, H_patches, W_patches)
        return spatial_feat

    def _fuse_features(
        self, feature_maps: List[Optional[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Fuse multi-scale feature maps from different layers.

        Only considers non-None feature maps. All feature maps must
        share the same spatial resolution (we upsample to the largest).
        """
        valid_maps = [f for f in feature_maps if f is not None]
        if not valid_maps:
            raise RuntimeError("No valid feature maps to fuse.")

        if len(valid_maps) == 1:
            return valid_maps[0]

        if self.fusion_mode == 'avg':
            # Average features across layers
            size = valid_maps[0].shape[-2:]
            resized = []
            for fm in valid_maps:
                if fm.shape[-2:] != size:
                    fm = F.interpolate(fm, size=size, mode='bilinear', align_corners=False)
                resized.append(fm)
            return torch.stack(resized).mean(dim=0)

        elif self.fusion_mode == 'concat':
            # Find largest spatial size
            max_h = max(f.shape[-2] for f in valid_maps)
            max_w = max(f.shape[-1] for f in valid_maps)

            resized = []
            for fm in valid_maps:
                if fm.shape[-2] != max_h or fm.shape[-1] != max_w:
                    fm = F.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
                resized.append(fm)

            return torch.cat(resized, dim=1)  # (B, sum(C_i), H', W')

        else:
            raise ValueError(f"Unknown fusion_mode: {self.fusion_mode}")

    @staticmethod
    def _prediction_to_bchw(tensor: torch.Tensor, key: str) -> torch.Tensor:
        if tensor.dim() == 5:
            if tensor.shape[-1] == 1:
                tensor = tensor[..., 0]
            elif tensor.shape[2] == 1:
                tensor = tensor[:, :, 0]
            else:
                raise ValueError(f"Unsupported {key} shape: {tuple(tensor.shape)}")
        elif tensor.dim() == 4:
            pass
        else:
            raise ValueError(f"Unsupported {key} rank: {tensor.dim()} for shape {tuple(tensor.shape)}")

        return tensor[:, :1].contiguous()
