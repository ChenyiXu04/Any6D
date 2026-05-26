"""
VGGT-Ω 置信度引导深度融合模块 (Contribution 1)
=================================================
将 VGGT-Ω 预测的深度图与传感器深度融合，或在无传感器深度时提供 VGGT-Ω 深度。

两种运行模式:
  - rgb_only=True:  完全依赖 VGGT-Ω 预测深度，无需传感器深度 (RGB-Only 模式)
  - rgb_only=False: 将 VGGT-Ω 深度与传感器深度通过置信度加权融合，提升深度质量

关键设计:
  1. VGGT-Ω 输出的 depth = exp(logits)，尺度是相对的而非 metric
  2. 在融合模式下，用传感器深度的中位数校准 VGGT 深度尺度
  3. 在 RGB-Only 模式下，用物体网格的先验尺度校准 VGGT 深度
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil
import gc
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple

from PIL import Image

# ── 确保 vggt-omega 可导入 ──
_vggt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../vggt-omega"))
if _vggt_path not in sys.path:
    sys.path.insert(0, _vggt_path)


class VGGTDepthFusion:
    """
    VGGT-Ω confidence-guided depth fusion module.

    Parameters
    ----------
    vggt_model : torch.nn.Module
        A loaded VGGT-Omega model instance.
    rgb_only : bool, default=False
        If True, only use VGGT-Ω predicted depth (no sensor depth needed).
    conf_threshold : float, default=0.3
        Minimum confidence to consider VGGT depth as valid.
    fusion_alpha : float, default=0.7
        Weight for VGGT depth when fusing with sensor depth.
        final_depth = alpha * depth_vggt_scaled + (1 - alpha) * depth_sensor
    device : str, default='cuda:0'
        Device to run inference on.
    """

    def __init__(
        self,
        vggt_model: torch.nn.Module,
        rgb_only: bool = False,
        conf_threshold: float = 0.3,
        fusion_alpha: float = 0.7,
        fusion_mode: str = "fill_holes",
        device: str = 'cuda:0',
    ) -> None:
        self.model = vggt_model
        self.rgb_only = rgb_only
        self.conf_threshold = conf_threshold
        self.fusion_alpha = fusion_alpha
        self.fusion_mode = fusion_mode
        self.device = device

        self.model.eval()
        self.model.to(self.device)
        self.last_depth_vggt: Optional[np.ndarray] = None
        self.last_depth_conf: Optional[np.ndarray] = None
        self.last_depth_output: Optional[np.ndarray] = None

    @torch.no_grad()
    def predict_depth(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run VGGT-Ω inference on a single RGB image to obtain depth and confidence.

        Parameters
        ----------
        rgb : np.ndarray, shape (H, W, 3)
            RGB image in uint8 [0, 255] or float [0, 1].

        Returns
        -------
        depth : np.ndarray, shape (H, W)
            VGGT-Ω predicted depth (relative scale).
        depth_conf : np.ndarray, shape (H, W)
            VGGT-Ω depth confidence map (higher = more reliable).
        """
        H_orig, W_orig = rgb.shape[:2]
        pil_img = self._rgb_to_pil(rgb)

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

            depth_vggt_4d = self._prediction_to_bchw(predictions["depth"], key="depth")
            depth_conf_4d = self._prediction_to_bchw(predictions["depth_conf"], key="depth_conf")

            depth_vggt_resized = F.interpolate(
                depth_vggt_4d, size=(H_orig, W_orig), mode='bilinear', align_corners=False
            )
            depth_conf_resized = F.interpolate(
                depth_conf_4d, size=(H_orig, W_orig), mode='bilinear', align_corners=False
            )

            depth_out = depth_vggt_resized[0, 0].detach().cpu().numpy()
            conf_out = depth_conf_resized[0, 0].detach().cpu().numpy()
        finally:
            if 'predictions' in locals():
                del predictions
            if 'images' in locals():
                del images
            if torch.cuda.is_available() and str(self.device).startswith('cuda'):
                device_id = 0 if self.device == 'cuda' else int(str(self.device).split(':')[-1])
                torch.cuda.synchronize(device_id)
                torch.cuda.empty_cache()
            gc.collect()
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return depth_out, conf_out

    def get_fused_depth(
        self,
        rgb: np.ndarray,
        sensor_depth: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get depth for Any6D pipeline. Handles both RGB-only and fusion modes.

        Parameters
        ----------
        rgb : np.ndarray, shape (H, W, 3)
            RGB image.
        sensor_depth : np.ndarray, shape (H, W), optional
            Sensor depth map (e.g., from RGB-D camera). Required if not rgb_only.
        mask : np.ndarray, shape (H, W), optional
            Object mask (bool). Used for scale calibration if provided.

        Returns
        -------
        fused_depth : np.ndarray, shape (H, W)
            The final depth map ready for  
        depth_conf : np.ndarray, shape (H, W)
            Confidence map from VGGT-Ω.
        """
        depth_vggt, depth_conf = self.predict_depth(rgb)

        if self.rgb_only:
            # RGB-Only mode: calibrate VGGT depth scale
            # VGGT depth is relative (exp(logits)), need to rescale
            depth_out = self._calibrate_vggt_depth(depth_vggt, mask=mask)
        else:
            # Fusion mode: calibrate scale using sensor depth, then fuse
            if sensor_depth is None:
                raise ValueError(
                    "sensor_depth must be provided when rgb_only=False"
                )
            depth_vggt_scaled = self._scale_to_sensor(depth_vggt, sensor_depth, mask)
            depth_out = self._fuse_depths(
                depth_vggt_scaled, sensor_depth, depth_conf, mask
            )

        self.last_depth_vggt = depth_vggt
        self.last_depth_conf = depth_conf
        self.last_depth_output = depth_out
        return depth_out, depth_conf

    def _calibrate_vggt_depth(
        self,
        depth_vggt: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_median: float = 0.5,
    ) -> np.ndarray:
        """
        Calibrate VGGT relative depth to a reasonable metric scale
        for RGB-Only operation.

        Uses median scaling: assumes object is roughly at a typical distance.
        For best results, the scaling factor can be refined from the object mesh.
        """
        if mask is not None and mask.any():
            valid_depth = depth_vggt[mask]
        else:
            valid_depth = depth_vggt[depth_vggt > 0]

        if len(valid_depth) == 0:
            return depth_vggt

        current_median = np.median(valid_depth)
        if current_median < 1e-6:
            return depth_vggt

        scale = target_median / current_median
        return depth_vggt * scale

    def _scale_to_sensor(
        self,
        depth_vggt: np.ndarray,
        sensor_depth: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Align VGGT depth scale to sensor depth using median ratio.
        """
        if mask is not None and mask.any():
            valid = mask & (sensor_depth >= 0.001) & (depth_vggt > 0)
        else:
            valid = (sensor_depth >= 0.001) & (depth_vggt > 0)

        if not valid.any():
            return depth_vggt

        sensor_median = np.median(sensor_depth[valid])
        vggt_median = np.median(depth_vggt[valid])

        if vggt_median < 1e-6:
            return depth_vggt

        scale = sensor_median / vggt_median
        return depth_vggt * scale

    def _fuse_depths(
        self,
        depth_vggt: np.ndarray,
        sensor_depth: np.ndarray,
        depth_conf: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Fuse VGGT and sensor depth using confidence weighting.
        """
        if self.fusion_mode not in {"fill_holes", "blend"}:
            raise ValueError(f"Unsupported fusion_mode: {self.fusion_mode}")

        conf_weight = np.clip(depth_conf / (depth_conf.max() + 1e-8), 0, 1)
        fused = sensor_depth.copy()

        valid_sensor = sensor_depth >= 0.001
        valid_vggt = depth_vggt > 0
        confident_vggt = valid_vggt & (conf_weight > self.conf_threshold)

        if self.fusion_mode == "blend":
            both_valid = confident_vggt & valid_sensor
            fused[both_valid] = (
                self.fusion_alpha * depth_vggt[both_valid]
                + (1 - self.fusion_alpha) * sensor_depth[both_valid]
            )

        sensor_holes = confident_vggt & (~valid_sensor)
        fused[sensor_holes] = depth_vggt[sensor_holes]

        if mask is not None and mask.any():
            fused[~mask] = 0.0

        return fused

    @staticmethod
    def _prediction_to_bchw(tensor: torch.Tensor, key: str) -> torch.Tensor:
        """
        Convert released VGGT-Omega prediction layouts to (B, 1, H, W).

        The upstream model currently returns:
          - depth:      (B, S, H, W, 1)
          - depth_conf: (B, S, H, W)
        but some older forks may use channel-first variants.
        """
        if tensor.dim() == 5:
            if tensor.shape[-1] == 1:
                tensor = tensor[..., 0]       # (B, S, H, W)
            elif tensor.shape[2] == 1:
                tensor = tensor[:, :, 0]      # (B, S, H, W)
            else:
                raise ValueError(f"Unsupported {key} shape: {tuple(tensor.shape)}")
        elif tensor.dim() == 4:
            pass
        else:
            raise ValueError(f"Unsupported {key} rank: {tensor.dim()} for shape {tuple(tensor.shape)}")

        if tensor.dim() != 4:
            raise ValueError(f"Failed to normalize {key} to (B, S, H, W), got {tuple(tensor.shape)}")

        return tensor[:, :1].contiguous()

    @staticmethod
    def _rgb_to_pil(rgb: np.ndarray) -> Image.Image:
        """Convert RGB numpy array to PIL Image."""
        if rgb.dtype == np.uint8:
            return Image.fromarray(rgb)
        elif rgb.max() <= 1.0:
            return Image.fromarray((rgb * 255).astype(np.uint8))
        else:
            return Image.fromarray(rgb.astype(np.uint8))
