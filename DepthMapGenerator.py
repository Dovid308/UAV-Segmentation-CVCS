import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from typing import Tuple, Dict
from calibration_results import get_calibration_matrices

class DepthMapGenerator:
       
    #The range is hardcoded for global normalization
    
    GLOBAL_DEPTH_MIN = 6
    GLOBAL_DEPTH_MAX = 180 
    
    def __init__(self, dataset_root: str, visual: bool = False):
        """
        Args:
            dataset_root: Root dataset path 
            visual: If True, shows step-by-step logs and visualizations
        """
        self.dataset_root = Path(dataset_root)
        self.cam_lidar_root = self.dataset_root / "interval5_CAM_LIDAR"
        self.visual = visual
        
        if self.visual:
        
            print(f"DepthMapGenerator initialized")
            print(f"Dataset root: {self.dataset_root}")
            print(f"GLobal Range: [{self.GLOBAL_DEPTH_MIN}, {self.GLOBAL_DEPTH_MAX}] ")
            print(f"Visual Modality")
            
        else:
            print(f"DepthMapGenerator  initialized - Global Range: [{self.GLOBAL_DEPTH_MIN}, {self.GLOBAL_DEPTH_MAX}]")
    
    def generate_depth(self,
                       relative_path: str,
                       save: bool = True) -> Dict[str, np.ndarray]:
        """
            
        Returns:
            Dict:
                - depth_sparse: (raw values)
                - depth_dense: (raw values)
                - binary_mask: (0/1)
                - rgb_image: (visual=True)
        """
        
        # Pipeline step counter
        step = 1
        total_steps = 10 if self.visual else 8
        
        # 1. Data loading e calibration
        scene_key, timestamp, rgb_path, lidar_path, w, h, rgb_img = self._load_data(
            relative_path, step, total_steps
        )
        step += 1
        
        K, dist_coeffs, R, t = self._load_calibration(scene_key, step, total_steps)
        step += 1
        
        # 2. Load LiDAR points
        points = self._load_lidar_points(lidar_path, step, total_steps)
        step += 1
        
        # 3. Pipeline LiDAR → Camera → 2D
        points_cam = self._transform_to_camera(points, R, t, step, total_steps)
        step += 1
        
        u, v, depths = self._project_with_distortion(points_cam, K, dist_coeffs, step, total_steps)
        step += 1
        
        u, v, depths = self._filter_in_frame(u, v, depths, w, h, step, total_steps)
        step += 1
        
        # 4. Create sparse depth map (raw values) and binary mask
        sparse_depth, binary_mask = self._create_sparse_depth_map(u, v, depths, h, w, step, total_steps)
        step += 1
        
        # 5. Densification e smoothing
        depth_dense = self._densify_depth(sparse_depth, binary_mask, rgb_img, step, total_steps)
        step += 1
        
        # 6. saving 
        if save: 
            base_path = rgb_path.parent / timestamp
            self._save_outputs(sparse_depth, depth_dense, binary_mask, base_path, step, total_steps)
            step += 1
        
        
        output_data = {
            'depth_sparse': sparse_depth,
            'depth_dense': depth_dense,
            'binary_mask': binary_mask
        }
        
        # 7. Visualizzation 
        if self.visual:

            output_data['rgb_image'] = rgb_img
            #this was originally for debug purposes so it can be removed if not needed anymore      
            base_path = rgb_path.parent / timestamp
            self._generate_visualizations(sparse_depth, depth_dense, binary_mask, rgb_img, 
                                         base_path, step, total_steps)
            
            print(f"\n{'='*70}")
            print(f"Pipeline Completed")
            print(f"{'='*70}\n")
        
        return output_data
    
    
    
    def _load_data(self, relative_path: str, step: int, total: int) -> Tuple:
        """Estrae informazioni da path e carica RGB"""
        path_obj = Path(relative_path)
        image_name = path_obj.name
        sequence_name = path_obj.parents[1].name
        scene_key = sequence_name.replace('interval5_', '')
        timestamp = image_name.replace('.jpg', '').replace('.jpeg', '')
        
        seq_path = self.cam_lidar_root / sequence_name
        rgb_path = seq_path / "interval5_CAM" / image_name
        lidar_folder = seq_path / "interval5_LIDAR"
        
        # Find lidar file
        lidar_files = list(lidar_folder.glob(f"image{timestamp}_lidar*.txt"))
        if not lidar_files:
            raise FileNotFoundError(f" Lidar file not found: {timestamp}")
        
        # Load RGB image
        with Image.open(rgb_path) as img:
            w, h = img.size
            rgb_img = np.array(img)
        
        if self.visual:
            print(f"\n{'='*70}")
            print(f"[{step}/{total}] Loading Data")
            print(f"Sequence: {sequence_name}")
            print(f"Image: {image_name}")
            print(f"Resolution: {w}x{h}")
        
        return scene_key, timestamp, rgb_path, lidar_files[0], w, h, rgb_img
    
    def _load_calibration(self, scene_key: str, step: int, total: int) -> Tuple:
        """Load calibration matrices from calibration_results.py"""
        try:
            K, R, t, dist_coeffs = get_calibration_matrices(scene_key)
        except ValueError as e:
            raise ValueError(f" Error: {e}")
        
        if self.visual:
            print(f"\n[{step}/{total}] Loading Calibration")
            print(f"Scene: {scene_key}")
            print(f"Focal length: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}")
            print(f"Principal point: cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")
            print(f"Distortion: k1={dist_coeffs[0]:.4f}, k2={dist_coeffs[1]:.4f}, "
                  f"p1={dist_coeffs[2]:.4f}, p2={dist_coeffs[3]:.4f}, k3={dist_coeffs[4]:.4f}")
        
        return K, dist_coeffs, R, t
    
    def _load_lidar_points(self, lidar_path: Path, step: int, total: int) -> np.ndarray:
        
        points = np.loadtxt(lidar_path, dtype=np.float32)
        
        if points.shape[1] > 3:
            points = points[:, :3]
            
        if self.visual:
            print(f"\n[{step}/{total}] Loading LiDAR Points")
            print(f"Number of points: {len(points):,}")
            print(f"Depth range (raw): [{points[:, 0].min():.3f}, {points[:, 0].max():.3f}]")
        
        return points
    
    # ========== Transformation ==========
    
    def _transform_to_camera(self, points: np.ndarray, R: np.ndarray, t: np.ndarray, 
                            step: int, total: int) -> np.ndarray:
        """Transform points from LiDAR coordinates to camera coordinates"""
        points_cam = (R @ points.T + t).T
        
        # Keep only points in front of the camera
        mask_front = points_cam[:, 2] > 0
        points_cam = points_cam[mask_front]
        
        if self.visual:
            print(f"\n[{step}/{total}] LiDAR → Camera")
            print(f"Valid Points (in front the camera): {len(points_cam):,}")
        
        return points_cam
    
    def _project_with_distortion(self, points_cam: np.ndarray, 
                                 K: np.ndarray, 
                                 dist_coeffs: np.ndarray,
                                 step: int, total: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Pinhole projection and correction with radial and tangential distortion.
        
        
        With k1 < 0 (barrel distortion), peripheral points are compressed toward the
        center, while straight lines appear curved outward: this is the physically
        correct behavior of wide-angle lenses. The dataset images exhibit this type
        of distortion and do not appear to be rectified. Moreover, rectification is
        never mentioned in any dataset.

        """
        x_norm = points_cam[:, 0] / points_cam[:, 2]
        y_norm = points_cam[:, 1] / points_cam[:, 2]
        
        r2 = x_norm**2 + y_norm**2
        k1, k2, p1, p2, k3 = dist_coeffs
        
        radial_distortion = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        x_tangential = 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm**2)
        y_tangential = p1 * (r2 + 2 * y_norm**2) + 2 * p2 * x_norm * y_norm
        
        x_distorted = x_norm * radial_distortion + x_tangential
        y_distorted = y_norm * radial_distortion + y_tangential
        
        u = K[0, 0] * x_distorted + K[0, 2]
        v = K[1, 1] * y_distorted + K[1, 2]
        depths = points_cam[:, 2]
        
        if self.visual:
            print(f"\n[{step}/{total}]Projection 3D → 2D with distortion")
            print(f"Projected points: {len(u):,}")
        
        return u, v, depths
    
    def _filter_in_frame(self, u: np.ndarray, v: np.ndarray, depths: np.ndarray,
                         w: int, h: int, step: int, total: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Remove points outside image frame, take in input resolution"""
        u_int, v_int = u.astype(int), v.astype(int)
        mask_in_frame = (u_int >= 0) & (u_int < w) & (v_int >= 0) & (v_int < h)
        
        u_filtered = u_int[mask_in_frame]
        v_filtered = v_int[mask_in_frame]
        depths_filtered = depths[mask_in_frame]
        
        if self.visual:
            print(f"\n[{step}/{total}] Filtered Frames")
            print(f"Points inside frame: {mask_in_frame.sum():,}")
        
        return u_filtered, v_filtered, depths_filtered
    
    # ========== CREAZIONE DEPTH MAP ==========
    
    def _create_sparse_depth_map(self, u: np.ndarray, v: np.ndarray, 
                                 depths: np.ndarray, h: int, w: int,
                                 step: int, total: int) -> Tuple[np.ndarray, np.ndarray]:
        
        sparse_depth = np.zeros((h, w), dtype=np.float32)
        binary_mask = np.zeros((h, w), dtype=np.uint8)
        
        sort_idx = np.argsort(-depths) #this is to keep the closest point in case of duplicates, point that is with smaller depth value
        
        for idx in sort_idx:
            u_px, v_px = u[idx], v[idx]
            sparse_depth[v_px, u_px] = depths[idx]
            binary_mask[v_px, u_px] = 1
        
        if self.visual:
            density = (binary_mask.sum() / binary_mask.size) * 100
            valid_depths = sparse_depth[binary_mask > 0]
            print(f"\n[{step}/{total}] Creation Depth Map Sparse and binary mask")
            print(f"Pixel populated: {binary_mask.sum():,} ({density:.2f}%)")
            print(f"Depth range (raw): [{valid_depths.min():.3f}, {valid_depths.max():.3f}]")

        return sparse_depth, binary_mask

    def _densify_depth(self, 
                       depth_sparse: np.ndarray,
                       mask: np.ndarray,
                       rgb: np.ndarray,
                       step: int, total: int,
                       radius: int = 12,
                       eps: float = 1e-4) -> np.ndarray:
        """
        Densification of sparse depth map using NN and Guided Filter.
        Finally it restores original LiDAR points.
        """
        mask_bool = mask.astype(bool)

        if np.count_nonzero(mask_bool) == 0:
            if self.visual:
                print(f"\n[{step}/{total}] Densification Depth Map")
                print(f"     No valid points found in sparse depth map. Returning zeros.")
            return np.zeros_like(depth_sparse, dtype=np.float32)

        # STEP 1: Save original LiDAR points
        original_lidar_depths = depth_sparse[mask_bool].copy()
        original_lidar_coords = np.column_stack(np.where(mask_bool))
        
        # STEP 2: Nearest Neighbor fill
        invalid = (~mask_bool).astype(np.uint8) * 255
        _, labels = cv2.distanceTransformWithLabels(
            invalid,
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_PIXEL
        )

        valid_coords = np.column_stack(np.where(mask_bool))
        labels_flat = labels.flatten() - 1
        labels_flat = np.clip(labels_flat, 0, valid_coords.shape[0]-1)
        nearest_coords = valid_coords[labels_flat].reshape(depth_sparse.shape[0], depth_sparse.shape[1], 2)

        depth_filled = depth_sparse.copy()
        depth_filled[~mask_bool] = depth_sparse[ # it is the inverse mask
            nearest_coords[..., 0],
            nearest_coords[..., 1]
        ][~mask_bool]

        # STEP 3: Guided Filter smoothing
        # Maybe the check is not necessary, but just in case
        if np.count_nonzero(depth_filled) > 0:
            guide = (rgb * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
            depth_smoothed = cv2.ximgproc.guidedFilter(
                guide=guide,
                src=depth_filled.astype(np.float32),
                radius=radius,
                eps=eps
            )
        else:
            depth_smoothed = depth_filled
        
        
        for i, (y, x) in enumerate(original_lidar_coords):
            depth_smoothed[y, x] = original_lidar_depths[i]
        
        if self.visual:
            restored_count = len(original_lidar_depths)
            print(f"\n[{step}/{total}] Densification Depth Map")
            print(f"Nearest Neighbor + Guided Filter")
            print(f"Parameters: radius={radius}, eps={eps}")
            print(f"Original Lidar Point Restored: {restored_count:,}")
            print(f"Depth range: [{depth_smoothed[depth_smoothed>0].min():.2f}, "
                  f"{depth_smoothed[depth_smoothed>0].max():.2f}] ")
        
        return depth_smoothed
    
    # ========== SALVATAGGIO ==========
    
    def _save_outputs(self, depth_sparse: np.ndarray, depth_dense: np.ndarray,
                     mask: np.ndarray, base_path: Path, step: int, total: int):
        """
        save depth maps (sparse and dense) in 16-bit PNG using GLOBAL normalization
        
        Formula: pixel_value = (depth_meters - MIN) / (MAX - MIN) * 65535

        binary mask saved as 8-bit PNG (0 or 255)


        """
        
        def scale_to_16bit_global(depth_map): # only this one methods need to use this function so it is defined inside
            """Scales depth map to 16-bit using GLOBAL min/max normalization."""
            scaled = np.zeros_like(depth_map, dtype=np.uint16)
            mask_valid = depth_map > 0
            
            # Clamp valori out of range
            depth_clamped = np.clip(depth_map[mask_valid], 
                                   self.GLOBAL_DEPTH_MIN, 
                                   self.GLOBAL_DEPTH_MAX)
            
            
            normalized = (depth_clamped - self.GLOBAL_DEPTH_MIN) / \
                        (self.GLOBAL_DEPTH_MAX - self.GLOBAL_DEPTH_MIN)
            
            scaled[mask_valid] = (normalized * 65535).astype(np.uint16)
            return scaled
        
    
        depth_sparse_16 = scale_to_16bit_global(depth_sparse)
        depth_dense_16 = scale_to_16bit_global(depth_dense)
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        Image.fromarray(depth_sparse_16).save(f"{base_path}_depth_sparse.png")
        Image.fromarray(depth_dense_16).save(f"{base_path}_depth_dense.png")
        Image.fromarray(mask_uint8).save(f"{base_path}_mask.png")
        
        if self.visual:
            
            valid_sparse = depth_sparse[depth_sparse > 0]
            valid_dense = depth_dense[depth_dense > 0]
            
            print(f"\n[{step}/{total}] Saving Outputs (16-bit)")
            print(f"Range: [{self.GLOBAL_DEPTH_MIN:.2f}, {self.GLOBAL_DEPTH_MAX:.2f}] ")
            print(f"Frame sparse: [{valid_sparse.min():.2f}, {valid_sparse.max():.2f}] ")
            print(f"Frame dense:  [{valid_dense.min():.2f}, {valid_dense.max():.2f}] ")

            print(f"{base_path}_depth_sparse.png")
            print(f"{base_path}_depth_dense.png")
            print(f"{base_path}_mask.png")
            
            # Warning if out of global range
            # Actually this can be removed it is just a sanity check of the data that is handled by the normalization function
            if valid_sparse.max() > self.GLOBAL_DEPTH_MAX:
                print(f"Attention: depth max ({valid_sparse.max():.2f}) > GLOBAL_MAX ({self.GLOBAL_DEPTH_MAX})")
            if valid_sparse.min() < self.GLOBAL_DEPTH_MIN:
                print(f"Attention: depth min ({valid_sparse.min():.2f}) < GLOBAL_MIN ({self.GLOBAL_DEPTH_MIN})")
    
    # ========== VISUALIZATION ==========
    
    def _generate_visualizations(self, depth_sparse: np.ndarray, depth_dense: np.ndarray,
                                mask: np.ndarray, rgb: np.ndarray, 
                                base_path: Path, step: int, total: int):
        
        if not (depth_sparse > 0).any():
            print("No valid points in sparse depth map, skipping visualizations.")
            return
        
        if self.visual:
            print(f"\n[{step}/{total}] Generating Visualizations")
        
        # 1. Depth Sparse - Colormap
        self._save_depth_colormap(depth_sparse, base_path, "sparse")
        
        # 2. Depth Dense - Colormap
        self._save_depth_colormap(depth_dense, base_path, "dense")
        
        # 3. RGB + Sparse Overlay
        self._save_rgb_overlay(rgb, depth_sparse, mask, base_path, "sparse")
        
        # 4. RGB + Dense Overlay
        self._save_rgb_overlay(rgb, depth_dense, None, base_path, "dense")
        
        if self.visual:
            print(f"Visualizations saved!")

    def _save_depth_colormap(self, depth_map: np.ndarray, base_path: Path, suffix: str):
        
        fig, ax = plt.subplots(figsize=(14, 8), facecolor='black')
        
        if suffix == "sparse":
            kernel = np.ones((5, 5), np.uint8)
            depth_viz = cv2.dilate(depth_map, kernel)
        else:
            depth_viz = depth_map
        
        
        valid = depth_viz[depth_viz > 0]
        if len(valid) == 0:
            plt.close()
            return
        
        vmin, vmax = valid.min(), valid.max()
        
        im = ax.imshow(depth_viz, cmap='jet', vmin=vmin, vmax=vmax)
        
        ax.set_title(f'Depth Map ({suffix.capitalize()}) - Frame Range [{vmin:.1f}-{vmax:.1f}]', 
                    color='white', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f'Depth (frame range)', 
                      rotation=270, labelpad=20, color='white')
        cbar.ax.yaxis.set_tick_params(color='white', labelcolor='white')
        
        plt.savefig(f"{base_path}_viz_{suffix}_colormap.png", dpi=150, bbox_inches='tight', facecolor='black')
        plt.close()

    def _save_rgb_overlay(self, rgb: np.ndarray, depth_map: np.ndarray, 
                         mask: np.ndarray, base_path: Path, suffix: str):
        
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.imshow(rgb)
        
        # if sparse, dilate for better visualization
        if suffix == "sparse" and mask is not None:
            kernel = np.ones((5, 5), np.uint8)
            depth_viz = cv2.dilate(depth_map, kernel)
            mask_dilated = cv2.dilate(mask, kernel)
        else:
            depth_viz = depth_map
            mask_dilated = None
        
        
        valid = depth_viz[depth_viz > 0]
        if len(valid) == 0:
            plt.close()
            return
        
        vmin, vmax = valid.min(), valid.max()
        
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        color_mapped = cm.jet(norm(depth_viz))
        
        # trasparency mask
        if mask_dilated is not None:
            color_mapped[mask_dilated == 0, 3] = 0
        else:
            color_mapped[depth_viz == 0, 3] = 0
        
        ax.imshow(color_mapped, alpha=0.6)
        ax.set_title(f'RGB + Depth Overlay ({suffix.capitalize()}) - Frame Range [{vmin:.1f}-{vmax:.1f}]', 
                    fontsize=16, fontweight='bold')
        ax.axis('off')
        
        sm = cm.ScalarMappable(cmap='jet', norm=norm)
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, shrink=0.8)
        cbar.set_label(f'Depth (frame range) ', 
                       rotation=270, labelpad=25, fontsize=13, fontweight='bold')
        
        plt.savefig(f"{base_path}_viz_{suffix}_overlay.png", dpi=150, bbox_inches='tight')
        plt.close()

#to check the results
if __name__ == "__main__":
    DATA_ROOT = "../smaller_dataset_toy"
    
    generator = DepthMapGenerator(
        dataset_root=DATA_ROOT,
        visual=True
    )
    
    result = generator.generate_depth(
        relative_path="interval5_CAM_LIDAR/interval5_AMtown02/interval5_CAM/1658132926.098563936.jpg",
        save=True
    )