"""
Aortic Geometry Processing Pipeline (v2.1)
==========================================
Fully rewritten pipeline for extracting thoracic aorta phenotypes from
TotalSegmentator segmentations.

Replaces VMTK with:
  - scikit-image (skeletonization, marching cubes, distance transform)
  - scipy (interpolation, spatial, curvature)
  - trimesh (mesh smoothing)
  - numpy / SimpleITK (image processing)

Key features:
  - T12-based thoracic aorta cropping (TotalSegmentator v2 labels)
  - Anatomical arch definition via left subclavian / brachiocephalic landmarks
  - Auto-detection of branch landmarks from multi-label segmentation
  - Distance-transform-based radius estimation (more accurate than nearest-mesh)
  - Cross-sectional area and eccentricity profiles
  - Taper ratio computation
  - JSON export for web-based 3D viewer
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union

import numpy as np
import SimpleITK as sitk
from scipy import ndimage, interpolate
from scipy.spatial import KDTree
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize, binary_dilation, binary_erosion, ball
from skimage.measure import marching_cubes

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TotalSegmentator label constants (v2 "total" task)
# ---------------------------------------------------------------------------
TS_LABELS = {
    # ---- Core aorta & spine ----
    "aorta": 52,
    "vertebrae_T1": 43,
    "vertebrae_T2": 42,
    "vertebrae_T3": 41,
    "vertebrae_T4": 40,
    "vertebrae_T5": 39,
    "vertebrae_T6": 38,
    "vertebrae_T7": 37,
    "vertebrae_T8": 36,
    "vertebrae_T9": 35,
    "vertebrae_T10": 34,
    "vertebrae_T11": 33,
    "vertebrae_T12": 32,
    "vertebrae_L1": 31,
    "vertebrae_L2": 30,
    # ---- Aortic branch vessels ----
    "brachiocephalic_trunk": 54,
    "subclavian_artery_right": 55,
    "subclavian_artery_left": 56,
    "common_carotid_artery_right": 57,
    "common_carotid_artery_left": 58,
    # ---- Other vascular landmarks ----
    "pulmonary_artery": 53,
    "inferior_vena_cava": 8,
    "iliac_artery_left": 61,
    "iliac_artery_right": 62,
}

# Reverse map for quick lookup
_LABEL_TO_NAME = {v: k for k, v in TS_LABELS.items()}

# Branch structures used for anatomical arch definition
BRANCH_NAMES = {
    "brachiocephalic_trunk",
    "subclavian_artery_left",
    "subclavian_artery_right",
    "common_carotid_artery_left",
    "common_carotid_artery_right",
}


# ---------------------------------------------------------------------------
# Data classes for results
# ---------------------------------------------------------------------------
@dataclass
class RegionMeasurements:
    """Phenotype measurements for a single aorta region."""
    name: str
    centerline_length_cm: float = -1.0
    mean_diameter_cm: float = -1.0
    min_diameter_cm: float = -1.0
    max_diameter_cm: float = -1.0
    median_diameter_cm: float = -1.0
    std_diameter_cm: float = -1.0
    tortuosity: float = -1.0
    linear_length_cm: float = -1.0
    mean_curvature: float = -1.0
    max_curvature: float = -1.0
    mean_torsion: float = -1.0
    mean_cross_section_area_cm2: float = -1.0
    mean_eccentricity: float = -1.0
    taper_ratio: float = -1.0
    n_centerline_points: int = 0


@dataclass
class AortaPhenotypes:
    """Complete set of aorta measurements for a single subject."""
    pid: str = ""
    # Regions
    overall: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("overall"))
    ascending_aorta: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("ascending_aorta"))
    aortic_arch: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("aortic_arch"))
    descending_arch: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("descending_arch"))
    descending_aorta: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("descending_aorta"))
    # Arch geometry
    arch_height_cm: float = -1.0
    arch_width_cm: float = -1.0
    # Volume and surface area
    volume_cm3: float = -1.0
    surface_area_cm2: float = -1.0
    # Branch angles (degrees)
    brachiocephalic_angle_deg: float = -1.0
    left_subclavian_angle_deg: float = -1.0
    left_carotid_angle_deg: float = -1.0
    # Processing metadata
    arch_definition_method: str = ""
    crop_method: str = ""
    errors: list = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Flatten to a single-row dict suitable for DataFrame export."""
        out = {"pid": self.pid}
        for region_name in ["overall", "ascending_aorta", "aortic_arch",
                            "descending_arch", "descending_aorta"]:
            region: RegionMeasurements = getattr(self, region_name)
            prefix = region_name
            for fld in [
                "centerline_length_cm", "mean_diameter_cm", "min_diameter_cm",
                "max_diameter_cm", "median_diameter_cm", "std_diameter_cm",
                "tortuosity", "linear_length_cm", "mean_curvature", "max_curvature",
                "mean_torsion", "mean_cross_section_area_cm2", "mean_eccentricity",
                "taper_ratio", "n_centerline_points",
            ]:
                out[f"{prefix}_{fld}"] = getattr(region, fld)
        out["arch_height_cm"] = self.arch_height_cm
        out["arch_width_cm"] = self.arch_width_cm
        out["volume_cm3"] = self.volume_cm3
        out["surface_area_cm2"] = self.surface_area_cm2
        out["brachiocephalic_angle_deg"] = self.brachiocephalic_angle_deg
        out["left_subclavian_angle_deg"] = self.left_subclavian_angle_deg
        out["left_carotid_angle_deg"] = self.left_carotid_angle_deg
        out["arch_definition_method"] = self.arch_definition_method
        out["crop_method"] = self.crop_method
        return out


# ===================================================================
# IMAGE PREPROCESSING
# ===================================================================

def extract_thoracic_aorta(
    seg_image: sitk.Image,
    crop_to_thorax: bool = True,
    inferior_vertebra: str = "vertebrae_T12",
    superior_vertebra: str = "vertebrae_T1",
) -> Optional[sitk.Image]:
    """
    Extract a binary aorta mask from a TotalSegmentator multi-label
    segmentation, optionally cropping inferiorly at a specified vertebral level.
    """
    seg_arr = sitk.GetArrayFromImage(seg_image)  # (z, y, x)
    uniq = set(np.unique(seg_arr).tolist())

    AORTA = TS_LABELS["aorta"]
    if AORTA not in uniq:
        logger.error("Aorta label (%d) not found in segmentation.", AORTA)
        return None

    aorta_mask = (seg_arr == AORTA).astype(np.uint8)

    if crop_to_thorax:
        INF_LABEL = TS_LABELS.get(inferior_vertebra)
        SUP_LABEL = TS_LABELS.get(superior_vertebra)

        if INF_LABEL is None or SUP_LABEL is None:
            logger.warning("Unknown vertebra name(s) – returning full aorta.")
        elif INF_LABEL not in uniq:
            logger.warning("%s (label %d) not found – returning full aorta.",
                           inferior_vertebra, INF_LABEL)
        elif SUP_LABEL not in uniq:
            logger.warning("%s (label %d) not found – returning full aorta.",
                           superior_vertebra, SUP_LABEL)
        else:
            inf_z = int(np.median(np.argwhere(seg_arr == INF_LABEL)[:, 0]))
            sup_z = int(np.median(np.argwhere(seg_arr == SUP_LABEL)[:, 0]))

            if sup_z < inf_z:
                aorta_mask[inf_z + 1:, :, :] = 0
            else:
                aorta_mask[:inf_z, :, :] = 0

            if not np.any(aorta_mask):
                logger.warning("Crop removed all aorta – flipping direction.")
                aorta_mask = (seg_arr == AORTA).astype(np.uint8)
                if sup_z < inf_z:
                    aorta_mask[:inf_z, :, :] = 0
                else:
                    aorta_mask[inf_z + 1:, :, :] = 0

    if not np.any(aorta_mask):
        logger.error("Empty aorta mask after processing.")
        return None

    out = sitk.GetImageFromArray(aorta_mask)
    out.CopyInformation(seg_image)
    return out


def detect_branch_landmarks_from_multilabel(
    seg_image: sitk.Image,
) -> Dict[str, np.ndarray]:
    """
    Auto-detect aortic branch take-off points directly from a TotalSegmentator
    multi-label segmentation. Finds voxels of each branch adjacent to the aorta
    and computes the centroid of that junction region in physical coordinates.
    """
    seg_arr = sitk.GetArrayFromImage(seg_image)
    uniq = set(np.unique(seg_arr).tolist())
    AORTA = TS_LABELS["aorta"]

    if AORTA not in uniq:
        return {}

    aorta_mask = (seg_arr == AORTA)
    aorta_dilated = binary_dilation(aorta_mask, ball(2))

    landmarks = {}
    for branch_name in BRANCH_NAMES:
        label_id = TS_LABELS.get(branch_name)
        if label_id is None or label_id not in uniq:
            continue

        branch_mask = (seg_arr == label_id)
        junction = branch_mask & aorta_dilated & (~aorta_mask)

        if not np.any(junction):
            branch_coords = np.argwhere(branch_mask)
            if len(branch_coords) == 0:
                continue
            aorta_coords = np.argwhere(aorta_mask)
            if len(aorta_coords) == 0:
                continue
            tree = KDTree(aorta_coords)
            dists, _ = tree.query(branch_coords, k=1)
            closest_idx = np.argmin(dists)
            centroid_zyx = branch_coords[closest_idx].astype(float)
        else:
            junction_coords = np.argwhere(junction)
            centroid_zyx = junction_coords.mean(axis=0)

        phys = seg_image.TransformContinuousIndexToPhysicalPoint(
            (float(centroid_zyx[2]), float(centroid_zyx[1]), float(centroid_zyx[0]))
        )
        landmarks[branch_name] = np.array(phys)
        logger.info("  Detected %s at physical (%.1f, %.1f, %.1f)",
                     branch_name, phys[0], phys[1], phys[2])

    return landmarks


def locate_branch_landmarks(
    seg_image: sitk.Image,
    branch_masks: Optional[Dict[str, sitk.Image]] = None,
) -> Dict[str, np.ndarray]:
    """
    Find physical coordinates of aortic branch take-off points.
    Accepts individual binary masks or auto-detects from multi-label seg.
    """
    landmarks = {}

    if branch_masks:
        for name, mask_img in branch_masks.items():
            arr = sitk.GetArrayFromImage(mask_img)
            if not np.any(arr):
                continue
            coords = np.argwhere(arr > 0)
            z_vals = coords[:, 0]
            z_min = z_vals.min()
            z_range = max(z_vals.max() - z_min, 1)
            bottom_mask = z_vals <= z_min + 0.1 * z_range
            centroid_ijk = coords[bottom_mask].mean(axis=0)
            phys = mask_img.TransformContinuousIndexToPhysicalPoint(
                (float(centroid_ijk[2]), float(centroid_ijk[1]), float(centroid_ijk[0]))
            )
            landmarks[name] = np.array(phys)
    else:
        landmarks = detect_branch_landmarks_from_multilabel(seg_image)

    return landmarks


# ===================================================================
# MORPHOLOGICAL PROCESSING
# ===================================================================

def preprocess_mask(
    itk_image: sitk.Image,
    closing_radius: int = 2,
) -> sitk.Image:
    """
    Clean binary mask: morphological closing, per-slice hole filling,
    largest connected component, remove empty border slices.
    """

    arr = sitk.GetArrayFromImage(itk_image).astype(np.uint8)
    spacing = itk_image.GetSpacing()
    origin = list(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    if closing_radius > 0:
        selem = ball(closing_radius)
        closed = binary_dilation(arr, selem).astype(np.uint8)
        closed = binary_erosion(closed, selem).astype(np.uint8)
        arr = np.maximum(arr, closed)

    # Fill internal holes per axial slice — fixes arch gaps where branch
    # vessels leave holes in the aorta cross-section without expanding
    # the outer boundary
    for z in range(arr.shape[0]):
        arr[z] = ndimage.binary_fill_holes(arr[z]).astype(np.uint8)

    labelled, n_features = ndimage.label(arr)
    if n_features > 1:
        sizes = ndimage.sum(arr, labelled, range(1, n_features + 1))
        largest = np.argmax(sizes) + 1
        arr = (labelled == largest).astype(np.uint8)

    z_has_data = np.any(arr, axis=(1, 2))
    if z_has_data.any():
        z_min = int(np.argmax(z_has_data))
        z_max = int(len(z_has_data) - np.argmax(z_has_data[::-1]))
        arr = arr[z_min:z_max, :, :]
    else:
        z_min = 0

    out = sitk.GetImageFromArray(arr)
    out.SetSpacing(spacing)
    out.SetDirection(itk_image.GetDirection())

    orig_arr = np.array(origin)
    orig_arr += z_min * spacing[2] * direction[:, 2]
    out.SetOrigin(tuple(orig_arr))

    # print(f"[DEBUG preprocess_mask] z_min={z_min}, z_max={z_max}, "
    #   f"orig_origin={list(itk_image.GetOrigin())}, "
    #   f"new_origin={list(out.GetOrigin())}, "
    #   f"spacing={list(spacing)}")

    return out


# ===================================================================
# MESH GENERATION
# ===================================================================

def binary_to_mesh(
    itk_image: sitk.Image,
    smooth_iterations: int = 50,
    step_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert binary mask to smoothed triangle mesh. Returns (vertices, faces)."""
    arr = sitk.GetArrayFromImage(itk_image).astype(np.float32)
    spacing = np.array(itk_image.GetSpacing())
    origin = np.array(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    if not np.any(arr):
        raise ValueError("Empty mask – cannot generate mesh.")

    spacing_zyx = spacing[::-1]
    verts, faces, normals, _ = marching_cubes(
        arr, level=0.5, spacing=tuple(spacing_zyx), step_size=step_size,
    )

    verts_xyz = verts[:, ::-1]
    verts_phys = verts_xyz @ direction.T + origin
    # print(f"[DEBUG binary_to_mesh] verts z=[{verts_phys[:,2].min():.1f}, {verts_phys[:,2].max():.1f}], "
    #   f"origin={list(origin)}")

    if smooth_iterations > 0:
        try:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts_phys, faces=faces)
            # trimesh.smoothing.filter_laplacian(mesh, iterations=smooth_iterations)
            trimesh.smoothing.filter_taubin(mesh, iterations=smooth_iterations)

            verts_phys = mesh.vertices
            faces = mesh.faces
        except ImportError:
            logger.warning("trimesh not installed – skipping mesh smoothing.")

    return verts_phys, faces


def compute_surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute total surface area in cm²."""
    if len(vertices) == 0 or len(faces) == 0:
        return -1.0

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    total_mm2 = 0.5 * np.sum(np.linalg.norm(cross, axis=1))
    return round(float(total_mm2) * 0.01, 4)


# ===================================================================
# CENTERLINE EXTRACTION
# ===================================================================

def extract_centerline(
    itk_image: sitk.Image,
    n_centerline_points: int = 200,
) -> np.ndarray:
    """
    Extract ordered, smoothed centerline from binary aorta mask using
    3D skeletonization + graph-based longest path + spline fitting.

    If any axis spacing > 1.5mm, resamples the mask to 1mm isotropic
    before skeletonization to resolve tortuous regions on thick-slice inputs.

    Returns array of shape (N, 4): [x, y, z, radius_mm].
    """
    spacing = np.array(itk_image.GetSpacing())
    origin = np.array(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    # ── Resample to isotropic if any axis is too coarse ──
    max_spacing = max(spacing)
    if max_spacing > 1.5:
        target_res = 1.0
        logger.info("  Resampling mask for centerline: spacing (%.2f, %.2f, %.2f) -> %.1fmm isotropic",
                     spacing[0], spacing[1], spacing[2], target_res)
        new_spacing = [target_res] * 3
        new_size = [
            int(round(itk_image.GetSize()[i] * spacing[i] / target_res))
            for i in range(3)
        ]
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(new_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputOrigin(itk_image.GetOrigin())
        resampler.SetOutputDirection(itk_image.GetDirection())
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        itk_image = resampler.Execute(itk_image)
        spacing = np.array(itk_image.GetSpacing())
        origin = np.array(itk_image.GetOrigin())
        logger.info("  Resampled mask size: %s", itk_image.GetSize())

    arr = sitk.GetArrayFromImage(itk_image).astype(np.uint8)

    # Distance transform for radius estimation
    dist_map = distance_transform_edt(arr, sampling=spacing[::-1])

    # Skeletonize
    skeleton = skeletonize(arr).astype(np.uint8)

    if not np.any(skeleton):
        logger.warning("Skeletonization empty – trying with dilated mask.")
        dilated = binary_dilation(arr, ball(1)).astype(np.uint8)
        skeleton = skeletonize(dilated).astype(np.uint8)

    if not np.any(skeleton):
        raise ValueError("Skeletonization produced empty result.")

    # Get skeleton voxel coordinates
    skel_coords = np.argwhere(skeleton > 0)  # (N, 3) in z,y,x
    n_skel = len(skel_coords)
    logger.info("  Skeleton: %d voxels", n_skel)

    if n_skel < 5:
        raise ValueError(f"Skeleton too small ({n_skel} voxels)")

    # Get radii at skeleton points
    skel_radii = dist_map[skeleton > 0]

    # ── Build adjacency graph from skeleton voxels ──
    coord_to_idx = {}
    for i, c in enumerate(skel_coords):
        coord_to_idx[tuple(c)] = i

    # 26-connectivity: neighbors within 1 voxel in each dimension
    adjacency = [[] for _ in range(n_skel)]
    neighbor_offsets = []
    for dz in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                neighbor_offsets.append((dz, dy, dx))

    for i, c in enumerate(skel_coords):
        for off in neighbor_offsets:
            nb = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
            j = coord_to_idx.get(nb)
            if j is not None:
                adjacency[i].append(j)

    # ── Find endpoints and junction points ──
    degree = np.array([len(adj) for adj in adjacency])
    endpoints = np.where(degree == 1)[0]
    junctions = np.where(degree >= 3)[0]

    logger.info("  Graph: %d endpoints, %d junctions", len(endpoints), len(junctions))

    # ── Find the longest path between endpoints (main trunk) ──
    skel_xyz = skel_coords[:, ::-1].astype(float)
    skel_phys = (skel_xyz * spacing) @ direction.T + origin
    # print(f"[DEBUG extract_centerline] skel z=[{skel_phys[:,2].min():.1f}, {skel_phys[:,2].max():.1f}], "f"origin={list(origin)}")

    if len(endpoints) >= 2:
        path_indices = _find_longest_path_between_endpoints(
            adjacency, skel_phys, endpoints
        )
    else:
        logger.warning("  Few endpoints (%d) – using distance-based fallback", len(endpoints))
        path_indices = _find_longest_path_fallback(adjacency, skel_phys, n_skel)

    if len(path_indices) < 5:
        logger.warning("  Graph path too short (%d) – falling back to NN ordering", len(path_indices))
        ordered, ordered_radii = _order_skeleton_points_nn(skel_phys, skel_radii)
        ordered, ordered_radii = _prune_to_longest_path(ordered, ordered_radii)
    else:
        ordered = skel_phys[path_indices]
        ordered_radii = skel_radii[path_indices]

    logger.info("  Ordered path: %d points", len(ordered))

    # Pre-smooth the skeleton path with a Gaussian filter to remove voxel staircase
    if len(ordered) > 10:
        from scipy.ndimage import gaussian_filter1d
        sigma = max(2.0, len(ordered) / 100)
        # sigma = max(2.0, len(ordered) / 80)
        for dim in range(3):
            ordered[:, dim] = gaussian_filter1d(ordered[:, dim], sigma=sigma, mode='nearest')

    # Smooth with spline
    # smooth_factor = len(ordered) * 0.25
    smooth_factor = len(ordered) * 0.1
    centerline = _spline_fit(ordered, n_points=n_centerline_points, smooth=smooth_factor)

    # Interpolate radii
    if len(ordered_radii) > 3:
        u_orig = np.linspace(0, 1, len(ordered_radii))
        u_new = np.linspace(0, 1, n_centerline_points)
        radii_interp = np.interp(u_new, u_orig, ordered_radii)
    else:
        radii_interp = np.full(n_centerline_points, -1.0)

    # print(f"[DEBUG extract_centerline] FINAL centerline z=[{centerline[:,2].min():.1f}, {centerline[:,2].max():.1f}]")
    # print(f"[DEBUG extract_centerline] PRE-SPLINE ordered z=[{ordered[:,2].min():.1f}, {ordered[:,2].max():.1f}]")

    return np.column_stack([centerline, radii_interp])





def _find_longest_path_between_endpoints(
    adjacency: list,
    phys_coords: np.ndarray,
    endpoints: np.ndarray,
) -> np.ndarray:
    """
    Find the longest shortest-path between any pair of endpoints
    in the skeleton graph. This traces the main aorta trunk and
    ignores branch spurs.

    Uses two-pass BFS:
      1. BFS from an arbitrary endpoint to find the farthest endpoint
      2. BFS from that farthest endpoint to find the true farthest endpoint
      3. Trace the path back

    This is the standard algorithm for finding the diameter of a tree.
    """
    from collections import deque

    def bfs_farthest(start, adjacency, phys_coords):
        """BFS returning (farthest_node, distances, predecessors)."""
        n = len(adjacency)
        dist = np.full(n, np.inf)
        pred = np.full(n, -1, dtype=int)
        dist[start] = 0
        queue = deque([start])

        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if dist[v] == np.inf:
                    # Weight by physical distance
                    edge_len = np.linalg.norm(phys_coords[v] - phys_coords[u])
                    dist[v] = dist[u] + edge_len
                    pred[v] = u
                    queue.append(v)

        # Find farthest among endpoints (or all nodes if no endpoints specified)
        farthest = start
        max_dist = 0
        for i in range(n):
            if dist[i] < np.inf and dist[i] > max_dist:
                max_dist = dist[i]
                farthest = i

        return farthest, dist, pred

    def trace_path(pred, end):
        """Trace path from end back to start using predecessor array."""
        path = []
        current = end
        while current != -1:
            path.append(current)
            current = pred[current]
        path.reverse()
        return np.array(path)

    # Pass 1: BFS from first endpoint to find one extreme
    start = endpoints[0]
    far1, _, _ = bfs_farthest(start, adjacency, phys_coords)

    # Pass 2: BFS from far1 to find the other extreme + path
    far2, dist2, pred2 = bfs_farthest(far1, adjacency, phys_coords)

    # Trace the path between the two extremes
    path = trace_path(pred2, far2)

    return path


def _find_longest_path_fallback(
    adjacency: list,
    phys_coords: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    """
    Fallback when there are few/no clear endpoints.
    Pick the two most physically distant skeleton points and
    find the shortest path between them via BFS.
    """
    from collections import deque

    # Find the two most distant points by z-coordinate
    z_vals = phys_coords[:, 2]
    start = int(np.argmin(z_vals))
    end = int(np.argmax(z_vals))

    # BFS from start
    dist = np.full(n_nodes, np.inf)
    pred = np.full(n_nodes, -1, dtype=int)
    dist[start] = 0
    queue = deque([start])

    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if dist[v] == np.inf:
                dist[v] = dist[u] + np.linalg.norm(phys_coords[v] - phys_coords[u])
                pred[v] = u
                queue.append(v)

    # Trace path to end
    if dist[end] == np.inf:
        # Disconnected — find the farthest reachable point instead
        reachable = np.where(dist < np.inf)[0]
        if len(reachable) < 2:
            return np.array([start])
        end = reachable[np.argmax(dist[reachable])]

    path = []
    current = end
    while current != -1:
        path.append(current)
        current = pred[current]
    path.reverse()

    return np.array(path)


def _order_skeleton_points_nn(
    points: np.ndarray, radii: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fallback: order by nearest-neighbour traversal from most inferior point.
    Used only when graph-based methods fail.
    """
    if len(points) < 3:
        return points, radii

    start_idx = np.argmin(points[:, 2])
    tree = KDTree(points)
    visited = np.zeros(len(points), dtype=bool)
    order = []
    current_idx = start_idx

    while len(order) < len(points):
        order.append(current_idx)
        visited[current_idx] = True
        dists, idxs = tree.query(points[current_idx], k=min(30, len(points)))
        found = False
        for idx in idxs:
            if not visited[idx]:
                current_idx = idx
                found = True
                break
        if not found:
            break

    order = np.array(order)
    return points[order], radii[order]


def _prune_to_longest_path(
    ordered_pts: np.ndarray, ordered_radii: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fallback pruning: detect large jumps in the NN-ordered path and
    keep the longest contiguous segment.
    """
    if len(ordered_pts) < 5:
        return ordered_pts, ordered_radii

    step_dists = np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)
    median_step = np.median(step_dists)
    jump_threshold = max(median_step * 4.0, 3.0)

    segments = []
    seg_start = 0
    for i, d in enumerate(step_dists):
        if d > jump_threshold:
            segments.append((seg_start, i + 1))
            seg_start = i + 1
    segments.append((seg_start, len(ordered_pts)))

    if not segments:
        return ordered_pts, ordered_radii

    best = max(segments, key=lambda s: s[1] - s[0])
    return ordered_pts[best[0]:best[1]], ordered_radii[best[0]:best[1]]


def _spline_fit(points: np.ndarray, n_points: int = 200, smooth: float = 0) -> np.ndarray:
    """Cubic spline fit and resample."""
    if len(points) < 4:
        return points

    try:
        dists = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        total_len = dists[-1]
        if total_len <= 0:
            return points

        u = dists / total_len
        mask = np.concatenate([[True], np.diff(u) > 1e-10])
        u, pts = u[mask], points[mask]
        if len(pts) < 4:
            return points

        tck, _ = interpolate.splprep(
            [pts[:, 0], pts[:, 1], pts[:, 2]],
            u=u, s=smooth, k=min(3, len(pts) - 1)
        )
        u_new = np.linspace(0, 1, n_points)
        x_new, y_new, z_new = interpolate.splev(u_new, tck)
        return np.column_stack([x_new, y_new, z_new])
    except Exception as e:
        logger.warning("Spline fitting failed (%s) – returning raw points.", e)
        return points


# ===================================================================
# AORTA REGION SEGMENTATION
# ===================================================================

def orient_centerline_inferior_to_superior(centerline: np.ndarray) -> np.ndarray:
    """
    Orient the centerline so it runs from the descending aorta base
    (inferior-posterior) through the arch apex to the ascending aorta
    root (inferior-anterior).

    The aorta forms a candy-cane shape:
      - The arch apex is the point of maximum z
      - The descending end is posterior (further back)
      - The ascending end is anterior (further forward)

    We orient so that index 0 = descending base and index -1 = ascending root.
    This means: ascending = start→apex, descending = apex→end.

    Strategy:
      1. Find the arch apex (max z)
      2. Look at which end of the centerline has the ascending vs descending
         anatomy. The descending aorta is typically more posterior and lateral
         than the ascending. If both ends have similar z, we use x or y
         position to disambiguate.
    """
    z = centerline[:, 2]
    apex_idx = int(np.argmax(z))

    # The "ascending" end should be the one that is more anterior.
    # In standard radiological coordinates (RAS or LPS), the anterior
    # direction varies. But we can use a robust heuristic:
    #
    # The descending aorta is LONGER than the ascending.
    # So we orient so the longer segment is at the END of the array.
    #
    # If the apex is closer to the start (first half), then the first
    # portion is ascending (short) and the rest is descending (long) → correct.
    # If the apex is closer to the end, we need to flip.

    n = len(centerline)
    if n < 5:
        return centerline

    # Fraction of the centerline before the apex
    apex_frac = apex_idx / (n - 1)

    # In a typical aorta, the ascending portion is ~30-40% of the total length
    # and the descending is ~60-70%. The arch apex should be in the first half
    # of the correctly-oriented centerline.
    #
    # If apex_frac > 0.5, the apex is past the midpoint, meaning the long
    # segment is before the apex → that's the descending → we need to flip.

    if apex_frac > 0.55:
        centerline = centerline[::-1]

    return centerline


def split_aorta_regions_by_geometry(centerline: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Split by z-coordinate profile. Apex = max z.

    With the standard orientation (ascending root → arch → descending base):
      - ascending = start to apex
      - descending = apex to end
      - arch = region around the apex (top 30% of z-range)
    """
    z = centerline[:, 2]
    apex_idx = int(np.argmax(z))

    ascending = centerline[:apex_idx + 1]
    descending = centerline[apex_idx:]

    z_min, z_max = z.min(), z.max()
    z_range = z_max - z_min
    if z_range < 1e-6:
        # Degenerate case
        return {
            "overall": centerline,
            "ascending_aorta": ascending,
            "aortic_arch": centerline[max(0, apex_idx-5):min(len(centerline), apex_idx+5)],
            "descending_arch": descending,
            "descending_aorta": descending,
        }

    arch_threshold = z_min + 0.7 * z_range
    arch_mask = z >= arch_threshold
    arch_indices = np.where(arch_mask)[0]

    if len(arch_indices) > 2:
        arch = centerline[arch_indices[0]:arch_indices[-1] + 1]
        descending_arch = centerline[apex_idx:]
    else:
        arch = centerline[max(0, apex_idx - 5):min(len(centerline), apex_idx + 5)]
        descending_arch = descending

    return {
        "overall": centerline,
        "ascending_aorta": ascending,
        "aortic_arch": arch,
        "descending_arch": descending_arch,
        "descending_aorta": descending,
    }


def split_aorta_regions_by_landmarks(
    centerline: np.ndarray, landmarks: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Split using brachiocephalic trunk and left subclavian artery landmarks.

    With standard orientation (ascending root → arch → descending base):
      - Ascending = start to BCT
      - Arch = BCT to LSA
      - Descending = LSA to end
    """
    bct = landmarks.get("brachiocephalic_trunk")
    lsa = landmarks.get("subclavian_artery_left")

    if bct is None or lsa is None:
        logger.info("Branch landmarks incomplete – falling back to geometric splitting.")
        return split_aorta_regions_by_geometry(centerline)

    cl_xyz = centerline[:, :3]
    tree = KDTree(cl_xyz)

    _, bct_idx = tree.query(bct)
    _, lsa_idx = tree.query(lsa)

    # BCT should come before LSA along the centerline
    # (ascending side → arch → descending side)
    # BCT is on the ascending/arch boundary, LSA is on the arch/descending boundary
    # If they're swapped, swap them
    if bct_idx > lsa_idx:
        bct_idx, lsa_idx = lsa_idx, bct_idx

    ascending = centerline[:bct_idx + 1]
    arch = centerline[bct_idx:lsa_idx + 1]
    descending = centerline[lsa_idx:]

    apex_idx = int(np.argmax(centerline[:, 2]))
    descending_arch = centerline[apex_idx:]

    return {
        "overall": centerline,
        "ascending_aorta": ascending,
        "aortic_arch": arch,
        "descending_arch": descending_arch,
        "descending_aorta": descending,
    }


# ===================================================================
# PHENOTYPE COMPUTATIONS
# ===================================================================

def compute_centerline_length(pts: np.ndarray) -> float:
    """Arc length in cm."""
    if len(pts) < 2:
        return -1.0
    length_mm = float(np.sum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1)))
    return round(length_mm * 0.1, 4)


def compute_tortuosity(pts: np.ndarray) -> Tuple[float, float]:
    """Returns (tortuosity, chord_length_cm)."""
    if len(pts) < 2:
        return -1.0, -1.0
    xyz = pts[:, :3]
    arc_cm = compute_centerline_length(pts)
    chord_cm = round(float(np.linalg.norm(xyz[-1] - xyz[0])) * 0.1, 4)
    if chord_cm <= 0:
        return -1.0, chord_cm
    return round((arc_cm / chord_cm) - 1.0, 4), chord_cm


def compute_diameter_from_radius_profile(pts: np.ndarray) -> Dict[str, float]:
    """Diameter stats from distance-transform radii in column 3."""
    if pts.shape[1] < 4:
        return {"mean": -1, "min": -1, "max": -1, "median": -1, "std": -1}
    radii = pts[:, 3]
    valid = radii > 0
    if not np.any(valid):
        return {"mean": -1, "min": -1, "max": -1, "median": -1, "std": -1}
    radii = radii[valid]
    d = radii * 2.0 * 0.1
    return {
        "mean": round(float(np.mean(d)), 4),
        "min": round(float(np.min(d)), 4),
        "max": round(float(np.max(d)), 4),
        "median": round(float(np.median(d)), 4),
        "std": round(float(np.std(d)), 4),
    }


def compute_diameter_from_mesh(
    mesh_vertices: np.ndarray, centerline_pts: np.ndarray, k_nearest: int = 10,
) -> Dict[str, float]:
    """Fallback diameter estimation from mesh surface distances."""
    if len(centerline_pts) < 1 or len(mesh_vertices) < 1:
        return {"mean": -1, "min": -1, "max": -1, "median": -1, "std": -1}
    tree = KDTree(mesh_vertices)
    diameters = []
    for pt in centerline_pts[:, :3]:
        dists, _ = tree.query(pt, k=min(k_nearest, len(mesh_vertices)))
        radius = np.mean(dists[:min(5, len(dists))])
        diameters.append(2.0 * radius)
    d = np.array(diameters) * 0.1
    return {
        "mean": round(float(np.mean(d)), 4),
        "min": round(float(np.min(d)), 4),
        "max": round(float(np.max(d)), 4),
        "median": round(float(np.median(d)), 4),
        "std": round(float(np.std(d)), 4),
    }


def compute_cross_section_area(pts: np.ndarray) -> float:
    """Mean cross-sectional area (π*r²) in cm²."""
    if pts.shape[1] < 4:
        return -1.0
    radii = pts[:, 3]
    valid = radii > 0
    if not np.any(valid):
        return -1.0
    areas_mm2 = np.pi * radii[valid] ** 2
    return round(float(np.mean(areas_mm2)) * 0.01, 4)


def compute_eccentricity_estimate(
    mask_arr: np.ndarray, centerline_pts: np.ndarray,
    spacing: np.ndarray, direction: np.ndarray, origin: np.ndarray,
) -> float:
    """Estimate mean cross-section eccentricity (0=circle, 1=max elongation)."""
    if len(centerline_pts) < 5 or not np.any(mask_arr):
        return -1.0

    xyz = centerline_pts[:, :3]
    tangents = np.gradient(xyz, axis=0)
    tn = np.linalg.norm(tangents, axis=1, keepdims=True)
    tn[tn < 1e-10] = 1.0
    tangents = tangents / tn

    mask_voxels = np.argwhere(mask_arr > 0).astype(float)
    if len(mask_voxels) < 10:
        return -1.0
    mask_phys = (mask_voxels[:, ::-1] * spacing) @ direction.T + origin
    tree = KDTree(mask_phys)

    sample_step = max(1, len(xyz) // 20)
    eccentricities = []

    for i in range(0, len(xyz), sample_step):
        pt = xyz[i]
        tangent = tangents[i]
        nearby_idx = tree.query_ball_point(pt, r=30.0)
        if len(nearby_idx) < 4:
            continue

        nearby_pts = mask_phys[nearby_idx]
        diff = nearby_pts - pt
        proj_along = np.outer(diff @ tangent, tangent)
        perp = diff - proj_along
        dist_along = np.abs(diff @ tangent)
        in_plane = dist_along < 2.0

        if np.sum(in_plane) < 4:
            continue

        perp_dists = np.linalg.norm(perp[in_plane], axis=1)
        if len(perp_dists) < 4:
            continue

        r_min = np.percentile(perp_dists, 10)
        r_max = np.percentile(perp_dists, 90)
        if r_max > 0:
            eccentricities.append(1.0 - (r_min / r_max))

    if not eccentricities:
        return -1.0
    return round(float(np.mean(eccentricities)), 4)


def compute_taper_ratio(pts: np.ndarray) -> float:
    """Proximal/distal diameter ratio from first/last 10% of radius profile."""
    if pts.shape[1] < 4 or len(pts) < 10:
        return -1.0
    radii = pts[:, 3]
    if not np.any(radii > 0):
        return -1.0
    n_sample = max(1, len(radii) // 10)
    proximal = np.mean(radii[:n_sample])
    distal = np.mean(radii[-n_sample:])
    if distal <= 0:
        return -1.0
    return round(float(proximal / distal), 4)


def compute_curvature_torsion(pts: np.ndarray) -> Dict[str, float]:
    """Discrete Frenet-Serret curvature and torsion."""
    if len(pts) < 5:
        return {"mean_curvature": -1, "max_curvature": -1, "mean_torsion": -1}

    xyz = pts[:, :3]
    dr = np.gradient(xyz, axis=0)
    ddr = np.gradient(dr, axis=0)
    dddr = np.gradient(ddr, axis=0)

    cross = np.cross(dr, ddr)
    cross_mag = np.linalg.norm(cross, axis=1)
    dr_mag = np.linalg.norm(dr, axis=1)

    valid = dr_mag > 1e-10
    curvature = np.zeros(len(xyz))
    curvature[valid] = cross_mag[valid] / (dr_mag[valid] ** 3)

    torsion = np.zeros(len(xyz))
    cross_mag_sq = cross_mag ** 2
    valid_t = cross_mag_sq > 1e-10
    torsion[valid_t] = np.sum(cross * dddr, axis=1)[valid_t] / cross_mag_sq[valid_t]

    trim = 3
    curv = curvature[trim:-trim]
    tors = torsion[trim:-trim]
    curv = curv[np.isfinite(curv)]
    tors = tors[np.isfinite(tors)]

    return {
        "mean_curvature": round(float(np.mean(curv)), 6) if len(curv) else -1.0,
        "max_curvature": round(float(np.max(curv)), 6) if len(curv) else -1.0,
        "mean_torsion": round(float(np.mean(tors)), 6) if len(tors) else -1.0,
    }


def compute_arch_height_width(arch_pts: np.ndarray) -> Tuple[float, float]:
    """Arch height (z extent) and width (endpoint distance) in cm."""
    if len(arch_pts) < 3:
        return -1.0, -1.0
    xyz = arch_pts[:, :3]
    height_mm = xyz[:, 2].max() - xyz[:, 2].min()
    width_mm = float(np.linalg.norm(xyz[-1] - xyz[0]))
    return round(height_mm * 0.1, 4), round(width_mm * 0.1, 4)


def compute_branch_angle(
    centerline: np.ndarray, branch_point: np.ndarray,
    branch_mask_arr: np.ndarray,
    spacing: np.ndarray, direction: np.ndarray, origin: np.ndarray,
) -> float:
    """Take-off angle (degrees) of a branch relative to the local aorta tangent."""
    cl_xyz = centerline[:, :3]
    tree = KDTree(cl_xyz)
    _, nearest_idx = tree.query(branch_point)

    if nearest_idx < 2:
        tangent = cl_xyz[nearest_idx + 2] - cl_xyz[nearest_idx]
    elif nearest_idx > len(cl_xyz) - 3:
        tangent = cl_xyz[nearest_idx] - cl_xyz[nearest_idx - 2]
    else:
        tangent = cl_xyz[nearest_idx + 2] - cl_xyz[nearest_idx - 2]

    t_norm = np.linalg.norm(tangent)
    if t_norm < 1e-10:
        return -1.0
    tangent /= t_norm

    branch_coords = np.argwhere(branch_mask_arr > 0).astype(float)
    if len(branch_coords) < 5:
        return -1.0
    branch_phys = (branch_coords[:, ::-1] * spacing) @ direction.T + origin
    branch_vec = branch_phys.mean(axis=0) - branch_point
    b_norm = np.linalg.norm(branch_vec)
    if b_norm < 1e-10:
        return -1.0
    branch_vec /= b_norm

    cos_angle = np.clip(np.dot(tangent, branch_vec), -1.0, 1.0)
    return round(float(np.degrees(np.arccos(np.abs(cos_angle)))), 2)


def compute_volume(itk_image: sitk.Image) -> float:
    """Volume of foreground in cm³."""
    arr = sitk.GetArrayFromImage(itk_image)
    spacing = itk_image.GetSpacing()
    voxel_vol = spacing[0] * spacing[1] * spacing[2]
    return round(float(np.sum(arr > 0) * voxel_vol * 1e-3), 4)


# ===================================================================
# MAIN PROCESSING PIPELINE
# ===================================================================

class AortaProcessor:
    """
    Main pipeline class for processing a single aorta segmentation.
    """

    def __init__(
        self,
        seg_image: sitk.Image,
        pid: str = "unknown",
        crop_to_thorax: bool = True,
        inferior_vertebra: str = "vertebrae_T12",
        branch_masks: Optional[Dict[str, sitk.Image]] = None,
        n_centerline_points: int = 200,
        smooth_iterations: int = 50,
    ):
        self.seg_image = seg_image
        self.pid = pid
        self.crop_to_thorax = crop_to_thorax
        self.inferior_vertebra = inferior_vertebra
        self.branch_masks = branch_masks
        self.n_centerline_points = n_centerline_points
        self.smooth_iterations = smooth_iterations

        self.results = AortaPhenotypes(pid=pid)
        self._aorta_mask: Optional[sitk.Image] = None
        self._mesh_verts: Optional[np.ndarray] = None
        self._mesh_faces: Optional[np.ndarray] = None
        self._centerline: Optional[np.ndarray] = None
        self._regions: Optional[Dict[str, np.ndarray]] = None
        self._landmarks: Dict[str, np.ndarray] = {}

    def run(self) -> AortaPhenotypes:
        """Execute the full pipeline."""
        self._extract_mask()
        self._generate_mesh()
        self._extract_centerline()
        self._detect_landmarks()
        self._split_regions()
        self._compute_all_phenotypes()
        self._compute_branch_angles()
        return self.results

    def _extract_mask(self):
        logger.info("[%s] Extracting thoracic aorta mask...", self.pid)
        self._aorta_mask = extract_thoracic_aorta(
            self.seg_image,
            crop_to_thorax=self.crop_to_thorax,
            inferior_vertebra=self.inferior_vertebra,
        )
        if self._aorta_mask is None:
            self.results.errors.append("mask_extraction_failed")
            raise RuntimeError("Failed to extract aorta mask.")
        self.results.crop_method = self.inferior_vertebra if self.crop_to_thorax else "none"
        self._aorta_mask = preprocess_mask(self._aorta_mask)

    def _generate_mesh(self):
        logger.info("[%s] Generating mesh...", self.pid)
        try:
            self._mesh_verts, self._mesh_faces = binary_to_mesh(
                self._aorta_mask, smooth_iterations=self.smooth_iterations
            )
        except Exception as e:
            logger.error("Mesh generation failed: %s", e)
            self.results.errors.append(f"mesh_generation: {e}")
            self._mesh_verts = np.zeros((0, 3))
            self._mesh_faces = np.zeros((0, 3), dtype=int)

    def _extract_centerline(self):
        logger.info("[%s] Extracting centerline...", self.pid)
        try:
            self._centerline = extract_centerline(
                self._aorta_mask, n_centerline_points=self.n_centerline_points
            )
            self._centerline = orient_centerline_inferior_to_superior(self._centerline)
        except Exception as e:
            logger.error("Centerline extraction failed: %s", e)
            self.results.errors.append(f"centerline_extraction: {e}")
            self._centerline = np.zeros((0, 4))

    def _detect_landmarks(self):
        logger.info("[%s] Detecting branch landmarks...", self.pid)
        try:
            self._landmarks = locate_branch_landmarks(
                self.seg_image, self.branch_masks
            )
            if self._landmarks:
                logger.info("  Found %d landmarks: %s",
                            len(self._landmarks), list(self._landmarks.keys()))
        except Exception as e:
            logger.warning("Landmark detection failed: %s", e)
            self._landmarks = {}

    def _split_regions(self):
        logger.info("[%s] Splitting into anatomical regions...", self.pid)
        if len(self._centerline) < 5:
            self.results.errors.append("centerline_too_short")
            ncol = self._centerline.shape[1] if len(self._centerline) > 0 else 4
            self._regions = {
                k: np.zeros((0, ncol))
                for k in ["overall", "ascending_aorta", "aortic_arch",
                           "descending_arch", "descending_aorta"]
            }
            return

        has_landmarks = (
            "brachiocephalic_trunk" in self._landmarks
            and "subclavian_artery_left" in self._landmarks
        )

        if has_landmarks:
            self._regions = split_aorta_regions_by_landmarks(
                self._centerline, self._landmarks
            )
            self.results.arch_definition_method = "landmark"
        else:
            self._regions = split_aorta_regions_by_geometry(self._centerline)
            self.results.arch_definition_method = "geometric"

    def _compute_all_phenotypes(self):
        logger.info("[%s] Computing phenotypes...", self.pid)
        mask_arr = sitk.GetArrayFromImage(self._aorta_mask) if self._aorta_mask else None

        for region_key in ["overall", "ascending_aorta", "aortic_arch",
                           "descending_arch", "descending_aorta"]:
            pts = self._regions.get(region_key, np.zeros((0, 4)))
            rm = RegionMeasurements(name=region_key)
            rm.n_centerline_points = len(pts)

            if len(pts) >= 2:
                rm.centerline_length_cm = compute_centerline_length(pts)
                rm.tortuosity, rm.linear_length_cm = compute_tortuosity(pts)

                diam = compute_diameter_from_radius_profile(pts)
                if diam["mean"] > 0:
                    rm.mean_diameter_cm = diam["mean"]
                    rm.min_diameter_cm = diam["min"]
                    rm.max_diameter_cm = diam["max"]
                    rm.median_diameter_cm = diam["median"]
                    rm.std_diameter_cm = diam["std"]
                elif len(self._mesh_verts) > 0:
                    diam = compute_diameter_from_mesh(self._mesh_verts, pts)
                    rm.mean_diameter_cm = diam["mean"]
                    rm.min_diameter_cm = diam["min"]
                    rm.max_diameter_cm = diam["max"]
                    rm.median_diameter_cm = diam["median"]
                    rm.std_diameter_cm = diam["std"]

                rm.mean_cross_section_area_cm2 = compute_cross_section_area(pts)
                rm.taper_ratio = compute_taper_ratio(pts)

                if len(pts) >= 5:
                    ct = compute_curvature_torsion(pts)
                    rm.mean_curvature = ct["mean_curvature"]
                    rm.max_curvature = ct["max_curvature"]
                    rm.mean_torsion = ct["mean_torsion"]

                if mask_arr is not None and region_key in [
                    "overall", "ascending_aorta", "descending_aorta"
                ]:
                    rm.mean_eccentricity = compute_eccentricity_estimate(
                        mask_arr, pts,
                        np.array(self._aorta_mask.GetSpacing()),
                        np.array(self._aorta_mask.GetDirection()).reshape(3, 3),
                        np.array(self._aorta_mask.GetOrigin()),
                    )

            setattr(self.results, region_key, rm)

        arch_pts = self._regions.get("aortic_arch", np.zeros((0, 4)))
        if len(arch_pts) >= 3:
            self.results.arch_height_cm, self.results.arch_width_cm = \
                compute_arch_height_width(arch_pts)

        if self._aorta_mask is not None:
            self.results.volume_cm3 = compute_volume(self._aorta_mask)
        if len(self._mesh_verts) > 0 and len(self._mesh_faces) > 0:
            self.results.surface_area_cm2 = compute_surface_area(
                self._mesh_verts, self._mesh_faces
            )

    def _compute_branch_angles(self):
        if not self._landmarks or self._centerline is None or len(self._centerline) < 5:
            return

        seg_arr = sitk.GetArrayFromImage(self.seg_image)
        spacing = np.array(self.seg_image.GetSpacing())
        direction = np.array(self.seg_image.GetDirection()).reshape(3, 3)
        origin = np.array(self.seg_image.GetOrigin())

        for branch_name, attr_name in [
            ("brachiocephalic_trunk", "brachiocephalic_angle_deg"),
            ("subclavian_artery_left", "left_subclavian_angle_deg"),
            ("common_carotid_artery_left", "left_carotid_angle_deg"),
        ]:
            if branch_name not in self._landmarks:
                continue
            label_id = TS_LABELS.get(branch_name)
            if label_id is None:
                continue
            branch_mask = (seg_arr == label_id).astype(np.uint8)
            if not np.any(branch_mask):
                continue
            try:
                angle = compute_branch_angle(
                    self._centerline, self._landmarks[branch_name],
                    branch_mask, spacing, direction, origin,
                )
                setattr(self.results, attr_name, angle)
            except Exception as e:
                logger.warning("Branch angle for %s failed: %s", branch_name, e)

    # ----- Export helpers -----

    def export_json(self, output_path: Union[str, Path]) -> Path:
        """Export measurements + geometry as JSON for the web viewer."""
        output_path = Path(output_path)

        cl_xyz = self._centerline[:, :3].tolist() if self._centerline is not None and len(self._centerline) > 0 else []
        cl_radii = self._centerline[:, 3].tolist() if self._centerline is not None and self._centerline.shape[1] > 3 else []

        regions_xyz = {}
        for k, v in (self._regions or {}).items():
            if v is not None and len(v) > 0:
                regions_xyz[k] = v[:, :3].tolist()

        data = {
            "pid": self.pid,
            "measurements": self.results.to_flat_dict(),
            "centerline": cl_xyz,
            "centerline_radii": cl_radii,
            "regions": regions_xyz,
            "landmarks": {k: v.tolist() for k, v in self._landmarks.items()},
            "mesh": {
                "vertices": self._mesh_verts.tolist() if self._mesh_verts is not None and len(self._mesh_verts) > 0 else [],
                "faces": self._mesh_faces.tolist() if self._mesh_faces is not None and len(self._mesh_faces) > 0 else [],
            },
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(data, f, indent=None, separators=(",", ":"))

        logger.info("Exported JSON to %s", output_path)
        return output_path

    def export_excel(self, output_path: Union[str, Path]) -> Path:
        """Export measurements to Excel."""
        import pandas as pd
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([self.results.to_flat_dict()])
        df.to_excel(str(output_path), index=False)
        logger.info("Exported Excel to %s", output_path)
        return output_path

    def export_diameter_profile_csv(self, output_path: Union[str, Path]) -> Path:
        """Export per-point diameter profile along the centerline."""
        import pandas as pd
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if self._centerline is None or len(self._centerline) == 0:
            logger.warning("No centerline data for diameter profile.")
            return output_path

        cl = self._centerline
        dists = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl[:, :3], axis=0), axis=1))])

        df = pd.DataFrame({
            "arc_length_mm": dists,
            "x_mm": cl[:, 0], "y_mm": cl[:, 1], "z_mm": cl[:, 2],
            "radius_mm": cl[:, 3] if cl.shape[1] > 3 else np.nan,
            "diameter_mm": cl[:, 3] * 2 if cl.shape[1] > 3 else np.nan,
        })
        df.to_csv(str(output_path), index=False)
        logger.info("Exported diameter profile to %s", output_path)
        return output_path

    def export_diameter_plot(
        self,
        output_path: Union[str, Path],
        dpi: int = 150,
        figsize: Tuple[float, float] = (12, 5),
    ) -> Path:
        """
        Generate a publication-quality plot of diameter vs distance from
        the aortic root along the centerline.

        The plot shows:
          - Diameter (cm) on the y-axis
          - Distance from aortic root (cm) on the x-axis
          - Color-coded anatomical regions as shaded bands
          - Branch landmark positions as vertical dashed lines
          - Mean diameter per region as horizontal lines
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if self._centerline is None or len(self._centerline) < 5:
            logger.warning("No centerline data for diameter plot.")
            return output_path

        cl = self._centerline  # (N, 4): x, y, z, radius
        if cl.shape[1] < 4 or not np.any(cl[:, 3] > 0):
            logger.warning("No radius data available for diameter plot.")
            return output_path

        # Compute cumulative arc length from aortic root (cm)
        arc_mm = np.concatenate([[0], np.cumsum(
            np.linalg.norm(np.diff(cl[:, :3], axis=0), axis=1)
        )])
        arc_cm = arc_mm * 0.1
        diameter_cm = cl[:, 3] * 2.0 * 0.1  # radius mm → diameter cm

        # ---- Region boundary indices on the overall centerline ----
        region_colors = {
            "ascending_aorta":  "#f472b6",
            "aortic_arch":      "#a78bfa",
            "descending_aorta": "#38bdf8",
        }
        region_labels = {
            "ascending_aorta":  "Ascending",
            "aortic_arch":      "Aortic Arch",
            "descending_aorta": "Descending",
        }

        # Map each region's centerline points back to the overall arc length
        cl_xyz = cl[:, :3]
        overall_tree = KDTree(cl_xyz)

        region_spans = {}
        for rname in ["ascending_aorta", "aortic_arch", "descending_aorta"]:
            rpts = self._regions.get(rname)
            if rpts is None or len(rpts) < 2:
                continue
            _, start_idx = overall_tree.query(rpts[0, :3])
            _, end_idx = overall_tree.query(rpts[-1, :3])
            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx
            region_spans[rname] = (start_idx, end_idx)

        # ---- Plot ----
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#0f1420")
        ax.set_facecolor("#0f1420")

        # Shaded region bands
        for rname, (si, ei) in region_spans.items():
            color = region_colors.get(rname, "#666")
            ax.axvspan(arc_cm[si], arc_cm[ei], alpha=0.12, color=color, zorder=0)

            # Mean diameter line for this region
            region_diam = diameter_cm[si:ei + 1]
            valid = region_diam > 0
            if np.any(valid):
                mean_d = np.mean(region_diam[valid])
                ax.hlines(
                    mean_d, arc_cm[si], arc_cm[ei],
                    colors=color, linestyles="--", linewidth=1.0, alpha=0.7,
                    zorder=3,
                )
                ax.text(
                    (arc_cm[si] + arc_cm[ei]) / 2, mean_d + 0.08,
                    f"{mean_d:.2f} cm",
                    ha="center", va="bottom", fontsize=8,
                    color=color, fontweight="bold", alpha=0.9,
                )

        # Main diameter curve
        valid_mask = diameter_cm > 0
        ax.plot(
            arc_cm[valid_mask], diameter_cm[valid_mask],
            color="#f97316", linewidth=1.8, zorder=5, alpha=0.95,
        )

        # Confidence band (±1 std rolling window)
        if np.sum(valid_mask) > 20:
            window = max(5, len(diameter_cm) // 20)
            d_valid = diameter_cm[valid_mask]
            a_valid = arc_cm[valid_mask]
            # Rolling mean/std
            kernel = np.ones(window) / window
            d_smooth = np.convolve(d_valid, kernel, mode="same")
            d_sq_smooth = np.convolve(d_valid ** 2, kernel, mode="same")
            d_std = np.sqrt(np.maximum(d_sq_smooth - d_smooth ** 2, 0))
            ax.fill_between(
                a_valid, d_smooth - d_std, d_smooth + d_std,
                color="#f97316", alpha=0.15, zorder=4,
            )

        # Branch landmark markers
        landmark_display = {
            "brachiocephalic_trunk": ("BCT", "#ef4444"),
            "subclavian_artery_left": ("LSA", "#8b5cf6"),
            "common_carotid_artery_left": ("LCA", "#06b6d4"),
        }
        for lname, (abbrev, lcolor) in landmark_display.items():
            if lname not in self._landmarks:
                continue
            _, lidx = overall_tree.query(self._landmarks[lname])
            ax.axvline(
                arc_cm[lidx], color=lcolor, linestyle=":", linewidth=1.2,
                alpha=0.7, zorder=6,
            )
            ax.text(
                arc_cm[lidx], ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else diameter_cm[valid_mask].max() * 1.05,
                f" {abbrev}", ha="left", va="top", fontsize=8,
                color=lcolor, fontweight="bold",
            )

        # Styling
        ax.set_xlabel("Distance from Aortic Root (cm)", fontsize=11,
                       color="#94a3b8", labelpad=8)
        ax.set_ylabel("Diameter (cm)", fontsize=11,
                       color="#94a3b8", labelpad=8)
        ax.set_title(
            f"Aortic Diameter Profile — {self.pid}",
            fontsize=13, color="#e2e8f0", fontweight="bold", pad=12,
        )

        ax.tick_params(colors="#64748b", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#2a3a52")
        ax.spines["bottom"].set_color("#2a3a52")
        ax.grid(axis="y", color="#1e293b", linewidth=0.5, alpha=0.8)

        # Set y limits with some padding
        if np.any(valid_mask):
            d_min = np.min(diameter_cm[valid_mask])
            d_max = np.max(diameter_cm[valid_mask])
            pad = (d_max - d_min) * 0.15
            ax.set_ylim(max(0, d_min - pad), d_max + pad)

        # Legend for regions
        legend_patches = []
        for rname in ["ascending_aorta", "aortic_arch", "descending_aorta"]:
            if rname in region_spans:
                legend_patches.append(Patch(
                    facecolor=region_colors[rname], alpha=0.3,
                    label=region_labels[rname],
                ))
        if legend_patches:
            legend = ax.legend(
                handles=legend_patches, loc="upper right",
                fontsize=8, framealpha=0.3, edgecolor="#2a3a52",
                facecolor="#111827", labelcolor="#94a3b8",
            )

        plt.tight_layout()
        fig.savefig(
            str(output_path), dpi=dpi, facecolor=fig.get_facecolor(),
            bbox_inches="tight", pad_inches=0.2,
        )
        plt.close(fig)

        logger.info("Exported diameter plot to %s", output_path)
        return output_path


# ===================================================================
# CLI ENTRY POINT
# ===================================================================

def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Aortic Geometry Processing Pipeline v2.1")
    parser.add_argument("--seg", required=True, help="TotalSegmentator multi-label NIfTI")
    parser.add_argument("--pid", default="unknown", help="Patient ID")
    parser.add_argument("--output-dir", default="./output", help="Output directory")
    parser.add_argument("--no-crop", action="store_true", help="Skip thoracic cropping")
    parser.add_argument("--inferior-vertebra", default="vertebrae_T12",
                        help="Inferior crop boundary (default: vertebrae_T12)")
    parser.add_argument("--branch-dir", default=None,
                        help="Directory with branch masks. If omitted, auto-detected from seg.")
    parser.add_argument("--format", choices=["json", "excel", "both"], default="both")
    parser.add_argument("--centerline-points", type=int, default=200)
    parser.add_argument("--smooth-iterations", type=int, default=50)
    parser.add_argument("--diameter-profile", action="store_true",
                        help="Export per-point diameter profile CSV")
    parser.add_argument("--diameter-plot", action="store_true", default=True,
                        help="Export diameter vs distance plot (default: enabled)")
    parser.add_argument("--no-diameter-plot", action="store_true",
                        help="Disable diameter plot generation")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    seg = sitk.ReadImage(args.seg)

    branch_masks = None
    if args.branch_dir:
        branch_dir = Path(args.branch_dir)
        branch_masks = {}
        for name in BRANCH_NAMES:
            fpath = branch_dir / f"{name}.nii.gz"
            if fpath.exists():
                branch_masks[name] = sitk.ReadImage(str(fpath))
                logger.info("Loaded branch mask: %s", name)

    processor = AortaProcessor(
        seg_image=seg, pid=args.pid,
        crop_to_thorax=not args.no_crop,
        inferior_vertebra=args.inferior_vertebra,
        branch_masks=branch_masks,
        n_centerline_points=args.centerline_points,
        smooth_iterations=args.smooth_iterations,
    )

    try:
        results = processor.run()
    except RuntimeError as e:
        logger.error("Pipeline failed: %s", e)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.format in ("json", "both"):
        processor.export_json(output_dir / f"{args.pid}_aorta.json")
    if args.format in ("excel", "both"):
        processor.export_excel(output_dir / f"{args.pid}_aorta.xlsx")
    if args.diameter_profile:
        processor.export_diameter_profile_csv(output_dir / f"{args.pid}_diameter_profile.csv")
    if args.diameter_plot and not args.no_diameter_plot:
        processor.export_diameter_plot(output_dir / f"{args.pid}_diameter_plot.png")

    flat = results.to_flat_dict()
    print("\n=== Aorta Phenotype Summary ===")
    for k, v in flat.items():
        if isinstance(v, float) and v == -1.0:
            continue
        print(f"  {k}: {v}")
    if results.errors:
        print(f"\n  Warnings/Errors: {results.errors}")


if __name__ == "__main__":
    main()