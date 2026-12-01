"""
Thoracic aorta phenotypes from TotalSegmentator segmentations.

Steps: crop the aorta at T12 -> clean the mask -> skeleton centerline ->
branch landmarks -> plane cross-sections normal to the centerline ->
ascending / arch / descending split -> regional phenotypes, branch angles.
"""

from __future__ import annotations

import logging
import warnings
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Optional, Tuple, Dict, Any

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage, interpolate
from scipy.spatial import KDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull, QhullError
from skimage.morphology import skeletonize, binary_dilation, binary_erosion, ball
from skimage.measure import marching_cubes

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "v2"
REGION_NAMES = ("overall", "ascending_aorta", "aortic_arch", "descending_aorta")

# ---------------------------------------------------------------------------
# TotalSegmentator label constants ("total" task)
# ---------------------------------------------------------------------------
TS_LABELS = {
    "aorta": 52,
    "vertebrae_T1": 43,                 # only to cross-check which way is superior
    "vertebrae_T12": 32,                # inferior crop level
    "brachiocephalic_trunk": 54,        # arch start, branch angle
    "common_carotid_artery_left": 58,   # branch angle
    "subclavian_artery_left": 56,       # arch end, branch angle
}

BRANCH_NAMES = {"brachiocephalic_trunk", "common_carotid_artery_left", "subclavian_artery_left"}

# ---------------------------------------------------------------------------
# Centerline column layout: (N, 4) after extraction, (N, 9) after cross-sections.
# Regions are slices of it, so they carry the section columns.
# ---------------------------------------------------------------------------
CL_R_EDT = 3                    # legacy distance-transform radius, mm
CL_AREA = 4                     # true section area, mm^2
CL_DMAX = 5                     # max Feret diameter, mm
CL_DMIN = 6                     # min caliper width, mm
CL_DEQUIV = 7                   # 2*sqrt(area/pi), mm
CL_VALID = 8                    # 1.0 if section usable else 0.0
N_SECTION_COLS = 5


# ---------------------------------------------------------------------------
# Data classes for results
# ---------------------------------------------------------------------------
@dataclass
class RegionMeasurements:
    """Phenotype measurements for a single aorta region."""
    name: str
    centerline_length_cm: float = -1.0
    tortuosity: float = -1.0
    linear_length_cm: float = -1.0
    mean_curvature: float = -1.0
    taper_ratio: float = -1.0
    n_centerline_points: int = 0
    # plane-based (double-oblique) cross-sections
    diameter_max_cm: float = -1.0              # main diameter, 2*sqrt(area/pi): max over sections
    diameter_mean_cm: float = -1.0
    feret_diameter_max_cm: float = -1.0        # largest distance across the section: max over sections
    feret_diameter_mean_cm: float = -1.0
    caliper_diameter_max_cm: float = -1.0      # narrowest width across the section: max over sections
    caliper_diameter_mean_cm: float = -1.0
    area_mean_cm2: float = -1.0
    # max Feret / min caliper width per section; 1.0 = circular
    ellipticity_mean: float = -1.0
    ellipticity_median: float = -1.0
    ellipticity_max: float = -1.0
    n_valid_sections: int = 0


@dataclass
class AortaPhenotypes:
    """Complete set of aorta measurements for a single subject."""
    pid: str = ""
    # Regions
    overall: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("overall"))
    ascending_aorta: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("ascending_aorta"))
    aortic_arch: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("aortic_arch"))
    descending_aorta: RegionMeasurements = field(default_factory=lambda: RegionMeasurements("descending_aorta"))
    # Volume
    volume_cm3: float = -1.0
    # Branch angles (degrees)
    brachiocephalic_angle_deg: float = -1.0
    left_subclavian_angle_deg: float = -1.0
    left_carotid_angle_deg: float = -1.0
    # Input voxel spacing (mm) of the segmentation, for slice-thickness adjustment
    spacing_x: float = -1.0
    spacing_y: float = -1.0
    spacing_z: float = -1.0
    # Input QC. incomplete = arch may be cut off by the top of the scan, the aorta
    # runs off the bottom with no T12 crop, or T12 itself is cut by the scan edge
    qc_t12_crop_applied: bool = False
    qc_aorta_touches_scan_top: bool = False
    qc_aorta_touches_scan_bottom: bool = False
    qc_incomplete_aorta: bool = False
    qc_t12_partial: bool = False
    qc_t1_direction_mismatch: bool = False
    # Cross-section QC. invalid_max_mm_from_end = distance from the nearer centerline end
    # to the farthest invalid section (-1 if none are invalid)
    qc_invalid_sections: bool = False
    n_invalid_sections: int = 0
    invalid_max_mm_from_end: float = -1.0
    # Region QC. True if the ascending aorta, arch or descending aorta has no measured diameter
    qc_region_missing: bool = False
    # Mask QC. Aorta voxels after cleaning / before cleaning. Low = the mask was in pieces and only the
    # largest was kept; can be slightly above 1 because cleaning also fills small gaps
    qc_mask_fraction_kept: float = -1.0
    # Processing metadata
    arch_definition_method: str = ""
    crop_method: str = ""
    pipeline_version: str = PIPELINE_VERSION
    isotropic_skeleton: bool = True
    drop_crop_face_sections: bool = True
    errors: list = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, Any]:
        """One row for a DataFrame: region fields become <region>_<field>."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, RegionMeasurements):
                out.update({f"{f.name}_{g.name}": getattr(v, g.name) for g in fields(v) if g.name != "name"})
                out.pop("aortic_arch_taper_ratio", None)            # arch taper not computed
            elif f.name == "errors":
                out["errors"] = "; ".join(v)
            else:
                out[f.name] = v
        return out


# ===================================================================
# IMAGE PREPROCESSING
# ===================================================================

def superior_direction(
    seg_image: sitk.Image,
    seg_arr: np.ndarray,
    inf_label: int,
    sup_label: int,
) -> Tuple[Optional[bool], Optional[bool]]:
    """Returns (superior_is_increasing_z_index, t1_agrees).
    Direction matrix decides; T1 vs T12 is the cross-check and the fallback."""
    dz = np.array(seg_image.GetDirection()).reshape(3, 3)[2, 2]
    from_matrix = bool(dz > 0) if abs(dz) >= 0.5 else None

    from_t1 = None
    if sup_label in seg_arr and inf_label in seg_arr:
        inf_z = np.median(np.argwhere(seg_arr == inf_label)[:, 0])
        sup_z = np.median(np.argwhere(seg_arr == sup_label)[:, 0])
        if sup_z != inf_z:
            from_t1 = bool(sup_z > inf_z)

    if from_matrix is None:
        return from_t1, None
    t1_agrees = None if from_t1 is None else (from_t1 == from_matrix)
    return from_matrix, t1_agrees


def extract_thoracic_aorta(
    seg_image: sitk.Image,
    crop_to_thorax: bool = True,
) -> Optional[sitk.Image]:
    """
    Binary aorta mask from a TotalSegmentator segmentation.
    With crop_to_thorax, everything below the middle of T12 is removed.
    """
    seg_arr = sitk.GetArrayFromImage(seg_image)  # (z, y, x)
    aorta_mask = (seg_arr == TS_LABELS["aorta"]).astype(np.uint8)

    t12_mask = seg_arr == TS_LABELS["vertebrae_T12"]
    if not crop_to_thorax or not t12_mask.any():
        return _as_image(aorta_mask, seg_image)

    # which way is superior: direction matrix first, T1 as fallback
    sup_inc, _ = superior_direction(seg_image,
                                    seg_arr,
                                    TS_LABELS["vertebrae_T12"],
                                    TS_LABELS["vertebrae_T1"])
    if sup_inc is None:
        return _as_image(aorta_mask, seg_image)

    # remove everything inferior to the middle of T12
    t12_z = int(np.median(np.argwhere(t12_mask)[:, 0]))
    if sup_inc:
        aorta_mask[:t12_z] = 0
    else:
        aorta_mask[t12_z + 1:] = 0

    return _as_image(aorta_mask, seg_image)


def _as_image(aorta_mask: np.ndarray, seg_image: sitk.Image) -> Optional[sitk.Image]:
    if not np.any(aorta_mask):
        return None
    out = sitk.GetImageFromArray(aorta_mask)
    out.CopyInformation(seg_image)
    return out


def locate_branch_landmarks(
    seg_image: sitk.Image,
) -> Dict[str, np.ndarray]:
    """
    Branch points (where each branch leaves the aorta) in physical mm: the centroid of each branch's
    voxels that touch the aorta, or the branch voxel nearest the aorta if none do.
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
        label_id = TS_LABELS[branch_name]
        if label_id not in uniq:
            continue

        branch_mask = (seg_arr == label_id)
        junction = branch_mask & aorta_dilated & (~aorta_mask)

        if not np.any(junction):
            branch_coords = np.argwhere(branch_mask)
            aorta_coords = np.argwhere(aorta_mask)
            tree = KDTree(aorta_coords)
            dists, _ = tree.query(branch_coords, k=1)
            closest_idx = np.argmin(dists)
            centroid_zyx = branch_coords[closest_idx].astype(float)
        else:
            junction_coords = np.argwhere(junction)
            centroid_zyx = junction_coords.mean(axis=0)

        phys = seg_image.TransformContinuousIndexToPhysicalPoint((float(centroid_zyx[2]),
                                                                  float(centroid_zyx[1]),
                                                                  float(centroid_zyx[0])))
        landmarks[branch_name] = np.array(phys)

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
    largest connected component, trim to the aorta's slices plus two empty
    slices above and below.
    """
    # 0. read the mask and its geometry
    arr = sitk.GetArrayFromImage(itk_image).astype(np.uint8)
    spacing = itk_image.GetSpacing()
    origin = list(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    # 1. closing (dilate then erode). Zero-pad first: skimage erosion treats
    #    outside the array as foreground, so an unpadded closing grows the
    #    mask out to the scan edge.
    if closing_radius > 0:
        selem = ball(closing_radius)
        pad = closing_radius
        padded = np.pad(arr, pad, mode="constant")
        closed = binary_dilation(padded, selem).astype(np.uint8)
        closed = binary_erosion(closed, selem).astype(np.uint8)
        closed = closed[pad:-pad, pad:-pad, pad:-pad]
        arr = np.maximum(arr, closed)

    # 2. fill enclosed holes in each axial slice
    for z in range(arr.shape[0]):
        arr[z] = ndimage.binary_fill_holes(arr[z]).astype(np.uint8)

    # 3. keep the largest connected piece
    labelled, n_features = ndimage.label(arr)
    if n_features > 1:
        sizes = ndimage.sum(arr, labelled, range(1, n_features + 1))
        largest = np.argmax(sizes) + 1
        arr = (labelled == largest).astype(np.uint8)

    # 4. trim to the aorta's slices plus EDGE_SLICES empty slices above and
    #    below, so the arch top and T12 face are not on the array edge
    EDGE_SLICES = 2
    z_has_data = np.any(arr, axis=(1, 2))
    z_min = int(np.argmax(z_has_data)) - EDGE_SLICES
    z_max = int(len(z_has_data) - np.argmax(z_has_data[::-1])) + EDGE_SLICES
    trimmed = np.zeros((z_max - z_min,) + arr.shape[1:], dtype=arr.dtype)
    src_lo, src_hi = max(z_min, 0), min(z_max, arr.shape[0])
    trimmed[src_lo - z_min:src_hi - z_min] = arr[src_lo:src_hi]
    arr = trimmed

    # 5. rebuild the image; shift the origin by the trimmed slices
    out = sitk.GetImageFromArray(arr)
    out.SetSpacing(spacing)
    out.SetDirection(itk_image.GetDirection())

    orig_arr = np.array(origin)
    orig_arr += z_min * spacing[2] * direction[:, 2]
    out.SetOrigin(tuple(orig_arr))

    return out


# ===================================================================
# CENTERLINE EXTRACTION
# ===================================================================

def extract_centerline(
    itk_image: sitk.Image,
    n_centerline_points: int = 200,
    isotropic_resample: bool = False,
) -> np.ndarray:
    """Smoothed centerline of the aorta mask: skeleton -> longest path -> spline.
    Returns (N, 4): x, y, z (mm) and the legacy radius (mm)."""
    spacing = np.array(itk_image.GetSpacing())
    origin = np.array(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    # 1. resample to 1 mm isotropic (skeletonize ignores voxel spacing)
    max_spacing = max(spacing)
    if isotropic_resample or max_spacing > 1.5:
        target_res = 1.0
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
        resampler.SetDefaultPixelValue(0)
        if isotropic_resample:
            resampler.SetInterpolator(sitk.sitkLinear)
            itk_image = resampler.Execute(sitk.Cast(itk_image, sitk.sitkFloat32))
            itk_image = sitk.Cast(itk_image >= 0.5, sitk.sitkUInt8)
        else:
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
            itk_image = resampler.Execute(itk_image)
        spacing = np.array(itk_image.GetSpacing())

    arr = sitk.GetArrayFromImage(itk_image).astype(np.uint8)

    # 2. the mask must still be one piece; resampling can cut a thin neck
    _, n_pieces = ndimage.label(arr, structure=np.ones((3, 3, 3)))
    if n_pieces > 1:
        raise ValueError(f"Mask split into {n_pieces} pieces after resampling")

    # 3. distance transform, for the legacy radius (column 3)
    dist_map = distance_transform_edt(arr, sampling=spacing[::-1])

    # 4. skeletonize
    skeleton = skeletonize(arr)
    skel_coords = np.argwhere(skeleton)  # (N, 3) in z,y,x
    skel_radii = dist_map[skeleton]

    # 5. graph: link each skeleton voxel to its 26 neighbours
    coord_to_idx = {}
    adjacency = []
    for i, c in enumerate(skel_coords):
        coord_to_idx[tuple(c)] = i
        adjacency.append([])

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

    # 6. ends of the skeleton: voxels with exactly one neighbour
    degree = np.array([len(adj) for adj in adjacency])
    endpoints = np.where(degree == 1)[0]
    if len(endpoints) < 2:
        raise ValueError(f"Skeleton has {len(endpoints)} endpoints; cannot find the main trunk")

    # 7. main trunk: longest path between two ends, in physical mm
    skel_xyz = skel_coords[:, ::-1].astype(float)
    skel_phys = (skel_xyz * spacing) @ direction.T + origin
    path_indices = _find_longest_path_between_endpoints(adjacency, skel_phys, endpoints)
    if len(path_indices) < 5:
        raise ValueError(f"Centerline path too short ({len(path_indices)} points)")
    ordered = skel_phys[path_indices]
    ordered_radii = skel_radii[path_indices]

    # 8. Gaussian pre-smoothing to remove the voxel staircase
    if len(ordered) > 10:
        sigma = max(2.0, len(ordered) / 100)
        for dim in range(3):
            ordered[:, dim] = gaussian_filter1d(ordered[:, dim], sigma=sigma, mode='nearest')

    # 9. smoothing spline, resampled to n_centerline_points
    smooth_factor = len(ordered) * 0.1
    centerline = _spline_fit(ordered, n_points=n_centerline_points, smooth=smooth_factor)

    # 10. legacy radius interpolated onto the new points
    u_orig = np.linspace(0, 1, len(ordered_radii))
    u_new = np.linspace(0, 1, n_centerline_points)
    radii_interp = np.interp(u_new, u_orig, ordered_radii)

    return np.column_stack([centerline, radii_interp])


def _find_longest_path_between_endpoints(
    adjacency: list,
    phys_coords: np.ndarray,
    endpoints: np.ndarray,
) -> np.ndarray:
    """Main trunk of the skeleton graph: two BFS passes (farthest node from an
    endpoint, then farthest from that) and the path between the two."""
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
    far2, _, pred2 = bfs_farthest(far1, adjacency, phys_coords)

    # Trace the path between the two extremes
    path = trace_path(pred2, far2)

    return path


def _spline_fit(points: np.ndarray, n_points: int = 200, smooth: float = 0) -> np.ndarray:
    """Cubic smoothing spline through the points, resampled to n_points."""
    dists = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    u = dists / dists[-1]
    keep = np.concatenate([[True], np.diff(u) > 1e-10])
    u, pts = u[keep], points[keep]

    tck, _ = interpolate.splprep([pts[:, 0], pts[:, 1], pts[:, 2]],
                                 u=u,
                                 s=smooth,
                                 k=min(3, len(pts) - 1))
    u_new = np.linspace(0, 1, n_points)
    x_new, y_new, z_new = interpolate.splev(u_new, tck)
    return np.column_stack([x_new, y_new, z_new])


# ===================================================================
# AORTA REGION SEGMENTATION
# ===================================================================

def orient_centerline_root_first(
    centerline: np.ndarray,
    landmarks: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Order the centerline root -> arch -> T12 end (index 0 = aortic root).
    With BCT and LSA landmarks: flip if BCT comes after LSA.
    Otherwise: the descending aorta is the longer limb, so the arch apex (max z)
    should be in the first half; flip if it is past 55% of the points."""
    landmarks = landmarks or {}
    bct = landmarks.get("brachiocephalic_trunk")
    lsa = landmarks.get("subclavian_artery_left")

    if bct is not None and lsa is not None:
        tree = KDTree(centerline[:, :3])
        _, bct_idx = tree.query(bct)
        _, lsa_idx = tree.query(lsa)
        return centerline[::-1] if bct_idx > lsa_idx else centerline

    n = len(centerline)
    apex_frac = int(np.argmax(centerline[:, 2])) / (n - 1)
    return centerline[::-1] if apex_frac > 0.55 else centerline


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
    arch_threshold = z_min + 0.7 * z_range
    arch_mask = z >= arch_threshold
    arch_indices = np.where(arch_mask)[0]

    if len(arch_indices) > 2:
        arch = centerline[arch_indices[0]:arch_indices[-1] + 1]
    else:
        arch = centerline[max(0, apex_idx - 5):min(len(centerline), apex_idx + 5)]

    return {
        "overall": centerline,
        "ascending_aorta": ascending,
        "aortic_arch": arch,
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
    bct = landmarks["brachiocephalic_trunk"]
    lsa = landmarks["subclavian_artery_left"]

    cl_xyz = centerline[:, :3]
    tree = KDTree(cl_xyz)

    _, bct_idx = tree.query(bct)
    _, lsa_idx = tree.query(lsa)

    ascending = centerline[:bct_idx + 1]
    arch = centerline[bct_idx:lsa_idx + 1]
    descending = centerline[lsa_idx:]

    return {
        "overall": centerline,
        "ascending_aorta": ascending,
        "aortic_arch": arch,
        "descending_aorta": descending,
    }


# ===================================================================
# PHENOTYPE COMPUTATIONS
# ===================================================================

def compute_centerline_length(pts: np.ndarray) -> float:
    """Arc length in cm."""
    length_mm = float(np.sum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1)))
    return round(length_mm * 0.1, 4)


def compute_tortuosity(pts: np.ndarray) -> Tuple[float, float]:
    """Returns (tortuosity, chord_length_cm)."""
    xyz = pts[:, :3]
    arc_cm = compute_centerline_length(pts)
    chord_cm = round(float(np.linalg.norm(xyz[-1] - xyz[0])) * 0.1, 4)
    if chord_cm <= 0:
        return -1.0, chord_cm
    return round((arc_cm / chord_cm) - 1.0, 4), chord_cm


# ===================================================================
# ORTHOGONAL (DOUBLE-OBLIQUE) CROSS-SECTIONS
# ===================================================================

def _plane_basis(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal (u, v) spanning the plane normal to unit tangent t.
    Feret/area are rotation-invariant in the plane, so no rotation-minimising
    frame is needed; any consistent basis will do."""
    helper = np.zeros(3)
    helper[int(np.argmin(np.abs(t)))] = 1.0
    u = np.cross(t, helper)
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    return u, v


def _unit_tangents(xyz: np.ndarray) -> np.ndarray:
    t = np.gradient(xyz, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    n[n < 1e-10] = 1.0
    return t / n


def _sample_plane(arr: np.ndarray,                    # mask array, (z, y, x)
                  spacing: np.ndarray,                # voxel size (x, y, z), mm
                  origin: np.ndarray,                 # physical position of voxel (0, 0, 0), mm
                  d_inv: np.ndarray,                  # inverse of the 3x3 direction matrix
                  point: np.ndarray,                  # centerline point (x, y, z), mm
                  tangent: np.ndarray,                # unit tangent at that point = plane normal
                  GX: np.ndarray,                     # grid offsets along u (in-plane), mm
                  GY: np.ndarray) -> np.ndarray:      # grid offsets along v (in-plane), mm
    """Trilinearly sample the (z,y,x) float mask on the square grid (GX, GY) [mm]
    lying in the plane through `point` normal to `tangent`. Returns the
    interpolated float field (M, M); the section is `field >= 0.5`."""
    u, v = _plane_basis(tangent)
    P = point + GX[..., None] * u + GY[..., None] * v            # (M, M, 3) mm
    idx = ((P - origin) @ d_inv.T) / spacing                     # continuous xyz index
    # mode="grid-constant" keeps the half-voxel at the array edge
    vals = map_coordinates(arr,
                           [idx[..., 2].ravel(), idx[..., 1].ravel(), idx[..., 0].ravel()],
                           order=1,
                           mode="grid-constant",
                           cval=0.0).reshape(GX.shape)
    return vals


def _select_component(sec: np.ndarray) -> Optional[np.ndarray]:
    """Keep the blob containing the centerline point (grid centre).
    None if the centre is outside the aorta."""
    lbl, _ = ndimage.label(sec)
    c = sec.shape[0] // 2
    if lbl[c, c] == 0:
        return None
    return lbl == lbl[c, c]


def _min_caliper_width(hull_pts: np.ndarray) -> float:
    """Rotating calipers on an ordered convex hull: the narrowest width."""
    h = len(hull_pts)
    best_w = np.inf
    for i in range(h):
        e = hull_pts[(i + 1) % h] - hull_pts[i]
        L = np.linalg.norm(e)
        if L < 1e-9:
            continue
        nrm = np.array([-e[1], e[0]]) / L
        proj = (hull_pts - hull_pts[i]) @ nrm
        w = proj.max() - proj.min()
        if w < best_w:
            best_w = w
    return float(best_w)


def _section_metrics(aorta_cross_section: np.ndarray,
                     GX: np.ndarray,
                     GY: np.ndarray,
                     res_mm: float) -> Dict[str, Any]:
    """Area, equivalent diameter, max Feret diameter and min caliper width for one section.
    The outline is the centres of the edge pixels, which sit half a pixel inside the
    true edge, so one pixel (half on each side) is added to d_max and d_min."""
    # 1. area from the pixel count
    area = float(aorta_cross_section.sum()) * res_mm ** 2

    # 2. d_equiv: diameter of a circle with the same area
    d_equiv = 2.0 * np.sqrt(area / np.pi)
    out = {"area": area, "d_equiv": d_equiv}

    # 3. outline: centres of the edge pixels, in mm
    edge = aorta_cross_section & ~ndimage.binary_erosion(aorta_cross_section)
    edge_pts = np.column_stack([GX[edge], GY[edge]])
    # safety exits: too few outline points, or the hull fails -> d_max = d_min = d_equiv
    if len(edge_pts) < 3:
        out.update(d_max=d_equiv, d_min=d_equiv)
        return out

    # 4. convex hull of the outline points
    try:
        hull = ConvexHull(edge_pts)
    except QhullError:
        out.update(d_max=d_equiv, d_min=d_equiv)
        return out
    hull_pts = edge_pts[hull.vertices]                             # ordered CCW

    # 5. d_max (Feret): largest distance between any two hull points
    dmat = np.linalg.norm(hull_pts[:, None, :] - hull_pts[None, :, :], axis=-1)
    d_max = float(dmat.max()) + res_mm

    # 6. d_min (caliper): narrowest width of the hull
    d_min = _min_caliper_width(hull_pts) + res_mm

    out.update(d_max=d_max, d_min=d_min)
    return out


def find_crop_face_slice(mask_image: sitk.Image) -> Optional[int]:
    """Array (z) index of the most inferior mask slice. That end of the
    thoracic mask is a flat axial cut (the T12 crop, or the scan's field of
    view), so a section that reaches this slice is truncated. Returns None if
    the image is not axially acquired."""
    arr = sitk.GetArrayFromImage(mask_image)
    nz = np.where(arr.any(axis=(1, 2)))[0]
    if len(nz) == 0:
        return None
    dz = np.array(mask_image.GetDirection()).reshape(3, 3)[2, 2]
    if abs(dz) < 0.5:
        return None
    return int(nz[0]) if dz > 0 else int(nz[-1])    # lowest physical z


def compute_orthogonal_cross_sections(
    mask_image: sitk.Image,
    centerline: np.ndarray,
    window_mm: float = 80.0,
    res_mm: float = 0.5,
    face_slice: Optional[int] = None,
) -> np.ndarray:
    """
    Cross-section perpendicular to the centerline at every centerline point.
    Returns (N, 5): area_mm2, d_max_mm, d_min_mm, d_equiv_mm, valid.
    A section is invalid if no blob is found, it touches the window border,
    or it reaches the crop face.
    """
    arr = sitk.GetArrayFromImage(mask_image).astype(np.float32)   # (z, y, x)
    spacing = np.array(mask_image.GetSpacing())
    origin = np.array(mask_image.GetOrigin())
    direction = np.array(mask_image.GetDirection()).reshape(3, 3)
    d_inv = np.linalg.inv(direction)

    xyz = centerline[:, :3]
    N = len(xyz)
    tangents = _unit_tangents(xyz)

    g = np.arange(-window_mm / 2.0, window_mm / 2.0 + res_mm / 2.0, res_mm)
    GX, GY = np.meshgrid(g, g)
    M = len(g)
    border = np.zeros((M, M), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True

    out = np.full((N, N_SECTION_COLS), -1.0)
    out[:, 4] = 0.0

    # crop face as a 3-slice sub-volume (face in the middle) so it can be sampled
    # on the same plane grid without copying the whole mask
    if face_slice is not None:
        face_vol = np.zeros((3,) + arr.shape[1:], dtype=np.float32)
        face_vol[1] = arr[face_slice] >= 0.5
        face_origin = origin + direction @ (np.array([0.0, 0.0, face_slice - 1.0]) * spacing)

    for i in range(N):
        field = _sample_plane(arr, spacing, origin, d_inv, xyz[i], tangents[i], GX, GY)
        aorta_cross_section = _select_component(field >= 0.5)

        if aorta_cross_section is None:
            continue
        if (aorta_cross_section & border).any():
            # window too small or plane nearly tangent to the vessel: truncated
            continue
        if face_slice is not None:
            # crop-face check: sample the same plane through only the crop slice. ff is nonzero
            # where the plane sits on the crop line; if any blob pixel does, the blob is cut off
            ff = _sample_plane(face_vol, spacing, face_origin, d_inv, xyz[i], tangents[i], GX, GY)
            if (ff[aorta_cross_section] >= 0.5).any():
                continue
        m = _section_metrics(aorta_cross_section, GX, GY, res_mm)
        out[i] = [m["area"], m["d_max"], m["d_min"], m["d_equiv"], 1.0]

    return out


def summarize_orthogonal_sections(pts: np.ndarray, min_valid: int = 3) -> Dict[str, float]:
    """Regional summary of the section columns, in cm / cm^2 (-1 if too few valid)."""
    empty = {
        "diameter_max_cm": -1.0, "diameter_mean_cm": -1.0,
        "feret_diameter_max_cm": -1.0, "feret_diameter_mean_cm": -1.0,
        "caliper_diameter_max_cm": -1.0, "caliper_diameter_mean_cm": -1.0,
        "area_mean_cm2": -1.0, "ellipticity_mean": -1.0,
        "ellipticity_median": -1.0, "ellipticity_max": -1.0, "n_valid_sections": 0,
    }
    if pts.shape[1] <= CL_VALID:
        return empty
    v = pts[:, CL_VALID] > 0
    if v.sum() < min_valid:
        empty["n_valid_sections"] = int(v.sum())
        return empty
    dmax, dmin = pts[v, CL_DMAX], pts[v, CL_DMIN]
    deq, area = pts[v, CL_DEQUIV], pts[v, CL_AREA]
    ok = dmin > 0
    ell = dmax[ok] / dmin[ok]                     # per-section ellipticity index (>= 1)
    return {
        "diameter_max_cm": round(float(deq.max()) * 0.1, 4),
        "diameter_mean_cm": round(float(deq.mean()) * 0.1, 4),
        "feret_diameter_max_cm": round(float(dmax.max()) * 0.1, 4),
        "feret_diameter_mean_cm": round(float(dmax.mean()) * 0.1, 4),
        "caliper_diameter_max_cm": round(float(dmin.max()) * 0.1, 4),
        "caliper_diameter_mean_cm": round(float(dmin.mean()) * 0.1, 4),
        "area_mean_cm2": round(float(area.mean()) * 0.01, 4),
        "ellipticity_mean": round(float(ell.mean()), 4) if ok.any() else -1.0,
        "ellipticity_median": round(float(np.median(ell)), 4) if ok.any() else -1.0,
        "ellipticity_max": round(float(ell.max()), 4) if ok.any() else -1.0,
        "n_valid_sections": int(v.sum()),
    }


def compute_taper_ratio(pts: np.ndarray) -> float:
    """Mean diameter over the first 10% of the valid sections / the same over the last 10%."""
    if pts.shape[1] <= CL_VALID:
        return -1.0
    diameters = pts[pts[:, CL_VALID] > 0, CL_DEQUIV]          # valid sections, root -> T12
    n = int(0.1 * len(diameters))
    if n < 2:
        return -1.0
    return round(float(diameters[:n].mean() / diameters[-n:].mean()), 4)


def compute_curvature(pts: np.ndarray) -> Dict[str, float]:
    """Discrete Frenet-Serret curvature."""
    if len(pts) < 5:
        return {"mean_curvature": -1}

    xyz = pts[:, :3]
    dr = np.gradient(xyz, axis=0)
    ddr = np.gradient(dr, axis=0)

    cross = np.cross(dr, ddr)
    cross_mag = np.linalg.norm(cross, axis=1)
    dr_mag = np.linalg.norm(dr, axis=1)

    valid = dr_mag > 1e-10
    curvature = np.zeros(len(xyz))
    curvature[valid] = cross_mag[valid] / (dr_mag[valid] ** 3)

    trim = 3
    curv = curvature[trim:-trim]
    curv = curv[np.isfinite(curv)]

    return {
        "mean_curvature": round(float(np.mean(curv)), 6) if len(curv) else -1.0,
    }


def compute_branch_angle(
    centerline: np.ndarray, branch_point: np.ndarray,
    branch_mask_arr: np.ndarray,
    spacing: np.ndarray, direction: np.ndarray, origin: np.ndarray,
    radius_mm: float = 15.0,
) -> float:
    """Take-off angle (degrees) between the aorta's flow direction (root -> T12)
    and the branch: 0 = downstream, 90 = perpendicular, 180 = upstream. The branch
    direction uses only branch voxels within ``radius_mm`` of the branch point.
    """
    # 1. centerline point nearest the branch point (where the branch leaves the aorta)
    cl_xyz = centerline[:, :3]
    tree = KDTree(cl_xyz)
    _, nearest_idx = tree.query(branch_point)

    # 2. aorta direction: from 2 points before to 2 points after (~6 mm), unit length.
    #    A branch at either end of the centerline has no such points: not computed.
    if nearest_idx < 2 or nearest_idx > len(cl_xyz) - 3:
        return -1.0
    tangent = cl_xyz[nearest_idx + 2] - cl_xyz[nearest_idx - 2]
    tangent /= np.linalg.norm(tangent)

    # 3. branch voxels as physical positions, mm
    branch_coords = np.argwhere(branch_mask_arr > 0).astype(float)
    branch_phys = (branch_coords[:, ::-1] * spacing) @ direction.T + origin

    # 4. keep the branch voxels within radius_mm of the branch point
    branch_phys = branch_phys[np.linalg.norm(branch_phys - branch_point, axis=1) <= radius_mm]
    if len(branch_phys) < 5:
        return -1.0

    # 5. branch direction: from the branch point to the centre of those voxels, unit length
    branch_vec = branch_phys.mean(axis=0) - branch_point
    branch_vec /= np.linalg.norm(branch_vec)

    # 6. angle between the two directions, degrees
    cos_angle = np.clip(np.dot(tangent, branch_vec), -1.0, 1.0)
    return round(float(np.degrees(np.arccos(cos_angle))), 2)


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
    """Runs the pipeline on one segmentation; results in self.results."""

    def __init__(
        self,
        seg_image: sitk.Image,
        pid: str = "unknown",
        crop_to_thorax: bool = True,
        n_centerline_points: int = 200,
        section_window_mm: float = 80.0,
        section_res_mm: float = 0.5,
        isotropic_skeleton: bool = True,
        drop_crop_face_sections: bool = True,
    ):
        self.seg_image = seg_image
        self.pid = pid
        self.crop_to_thorax = crop_to_thorax
        self.n_centerline_points = n_centerline_points
        self.section_window_mm = section_window_mm
        self.section_res_mm = section_res_mm
        # end-effect fixes (False/False reproduces the earlier behaviour)
        self.isotropic_skeleton = isotropic_skeleton
        self.drop_crop_face_sections = drop_crop_face_sections

        self.results = AortaPhenotypes(pid=pid, isotropic_skeleton=isotropic_skeleton,
                                       drop_crop_face_sections=drop_crop_face_sections)
        self.results.spacing_x, self.results.spacing_y, self.results.spacing_z = (
            float(v) for v in seg_image.GetSpacing())
        self._aorta_mask: Optional[sitk.Image] = None
        self._centerline: Optional[np.ndarray] = None
        self._regions: Optional[Dict[str, np.ndarray]] = None
        self._landmarks: Dict[str, np.ndarray] = {}

    def run(self) -> AortaPhenotypes:
        """Execute the full pipeline."""
        try:
            self._extract_mask()
            self._detect_landmarks()         # before _extract_centerline, which orients by them
            self._extract_centerline()
            self._compute_cross_sections()   # before _split_regions so regions carry the section columns
            self._split_regions()
            self._compute_all_phenotypes()
            self._compute_branch_angles()
        finally:
            if self.results.errors:
                logger.warning("[%s] finished with errors: %s", self.pid, "; ".join(self.results.errors))
            else:
                logger.info("[%s] processed successfully", self.pid)
        return self.results

    def _input_qc(self):
        """Flag scans whose thoracic aorta is not fully in the field of view."""
        seg_arr = sitk.GetArrayFromImage(self.seg_image)            # (z, y, x)
        labels = set(np.unique(seg_arr).tolist())
        aorta = seg_arr == TS_LABELS["aorta"]
        dz = np.array(self.seg_image.GetDirection()).reshape(3, 3)[2, 2]
        top, bottom = (-1, 0) if dz > 0 else (0, -1)                # array index of max / min physical z
        r = self.results
        inf_label = TS_LABELS["vertebrae_T12"]
        sup_inc, t1_agrees = superior_direction(self.seg_image,
                                                seg_arr,
                                                inf_label,
                                                TS_LABELS["vertebrae_T1"])
        r.qc_t12_crop_applied = bool(self.crop_to_thorax and inf_label in labels and sup_inc is not None)
        r.qc_t1_direction_mismatch = t1_agrees is False
        r.qc_aorta_touches_scan_top = bool(aorta[top].any())
        r.qc_aorta_touches_scan_bottom = bool(aorta[bottom].any())
        t12 = seg_arr == inf_label
        r.qc_t12_partial = bool(t12[0].any() or t12[-1].any())
        r.qc_incomplete_aorta = r.qc_aorta_touches_scan_top or (
            r.qc_aorta_touches_scan_bottom and not r.qc_t12_crop_applied) or (
            r.qc_t12_crop_applied and r.qc_t12_partial)

    def _extract_mask(self):
        self._input_qc()
        self._aorta_mask = extract_thoracic_aorta(self.seg_image,
                                                  crop_to_thorax=self.crop_to_thorax)
        if self._aorta_mask is None:
            self.results.errors.append("mask_extraction_failed")
            raise RuntimeError("Failed to extract aorta mask.")
        self.results.crop_method = "vertebrae_T12" if self.crop_to_thorax else "none"
        voxels_before = sitk.GetArrayFromImage(self._aorta_mask).sum(dtype=np.int64)
        self._aorta_mask = preprocess_mask(self._aorta_mask)
        voxels_after = sitk.GetArrayFromImage(self._aorta_mask).sum(dtype=np.int64)
        self.results.qc_mask_fraction_kept = round(float(voxels_after / voxels_before), 4)

    def _extract_centerline(self):
        try:
            self._centerline = extract_centerline(self._aorta_mask,
                                                  n_centerline_points=self.n_centerline_points,
                                                  isotropic_resample=self.isotropic_skeleton)
            self._centerline = orient_centerline_root_first(self._centerline, self._landmarks)
        except Exception as e:
            self.results.errors.append(f"centerline_extraction: {e}")
            self._centerline = np.zeros((0, 4))

    def _detect_landmarks(self):
        try:
            self._landmarks = locate_branch_landmarks(self.seg_image)
        except Exception as e:
            self.results.errors.append(f"landmark_detection: {e}")
            self._landmarks = {}

    def _compute_cross_sections(self):
        """Section at every centerline point; extends self._centerline to (N, 9)."""
        if self._centerline is None or len(self._centerline) < 5 or self._aorta_mask is None:
            return
        try:
            # slice of the flat bottom cut (T12 / scan edge); sections reaching it are dropped as truncated
            face = find_crop_face_slice(self._aorta_mask) if self.drop_crop_face_sections else None
            sec = compute_orthogonal_cross_sections(self._aorta_mask,
                                                    self._centerline,
                                                    window_mm=self.section_window_mm,
                                                    res_mm=self.section_res_mm,
                                                    face_slice=face)
            self._centerline = np.column_stack([self._centerline[:, :4], sec])

            # how many sections are invalid, and how far the farthest one is from the nearer end
            invalid = self._centerline[:, CL_VALID] == 0
            self.results.qc_invalid_sections = bool(invalid.any())
            self.results.n_invalid_sections = int(invalid.sum())
            if invalid.any():
                s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self._centerline[:, :3], axis=0), axis=1))])
                mm_from_end = np.minimum(s, s[-1] - s)
                self.results.invalid_max_mm_from_end = float(mm_from_end[invalid].max())
        except Exception as e:
            self.results.errors.append(f"cross_sections: {e}")

    def _split_regions(self):
        if len(self._centerline) < 5:
            self.results.errors.append("centerline_too_short")
            ncol = self._centerline.shape[1] if len(self._centerline) > 0 else 4
            self._regions = {k: np.zeros((0, ncol)) for k in REGION_NAMES}
            return

        has_landmarks = (
            "brachiocephalic_trunk" in self._landmarks
            and "subclavian_artery_left" in self._landmarks
        )

        if has_landmarks:
            self._regions = split_aorta_regions_by_landmarks(self._centerline, self._landmarks)
            self.results.arch_definition_method = "landmark"
        else:
            self._regions = split_aorta_regions_by_geometry(self._centerline)
            self.results.arch_definition_method = "geometric"

    def _compute_all_phenotypes(self):
        for region_key in REGION_NAMES:
            pts = self._regions.get(region_key, np.zeros((0, 4)))
            rm = RegionMeasurements(name=region_key)
            rm.n_centerline_points = len(pts)

            if len(pts) >= 2:
                rm.centerline_length_cm = compute_centerline_length(pts)
                rm.tortuosity, rm.linear_length_cm = compute_tortuosity(pts)

                # No taper for the arch: too short for a 10% window.
                if region_key != "aortic_arch":
                    rm.taper_ratio = compute_taper_ratio(pts)

                for k, val in summarize_orthogonal_sections(pts).items():
                    setattr(rm, k, val)

                if len(pts) >= 5:
                    for k, val in compute_curvature(pts).items():
                        setattr(rm, k, val)

            setattr(self.results, region_key, rm)

        self.results.qc_region_missing = any(getattr(self.results, region_key).diameter_mean_cm < 0
                                             for region_key in ("ascending_aorta", "aortic_arch", "descending_aorta"))

        if self._aorta_mask is not None:
            self.results.volume_cm3 = compute_volume(self._aorta_mask)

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
            branch_mask = (seg_arr == TS_LABELS[branch_name]).astype(np.uint8)
            try:
                angle = compute_branch_angle(self._centerline,
                                             self._landmarks[branch_name],
                                             branch_mask,
                                             spacing,
                                             direction,
                                             origin)
                setattr(self.results, attr_name, angle)
            except Exception as e:
                self.results.errors.append(f"branch_angle_{branch_name}: {e}")


# ===================================================================
# OUTDATED: NOT USED BY THE PIPELINE. OLD DISTANCE-TRANSFORM (RADIUS) DIAMETER,
# REPLACED BY THE CROSS-SECTION DIAMETERS. KEPT FOR REFERENCE ONLY.
# ===================================================================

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


# ===================================================================
# OUTDATED: NOT USED BY THE PIPELINE. ARCH HEIGHT / WIDTH OF THE SHORT
# BCT -> LSA ARCH SEGMENT (WIDTH DUPLICATES aortic_arch_linear_length_cm).
# KEPT FOR REFERENCE ONLY.
# ===================================================================

def compute_arch_height_width(arch_pts: np.ndarray) -> Tuple[float, float]:
    """Arch height (z extent) and width (endpoint distance) in cm."""
    if len(arch_pts) < 3:
        return -1.0, -1.0
    xyz = arch_pts[:, :3]
    height_mm = xyz[:, 2].max() - xyz[:, 2].min()
    width_mm = float(np.linalg.norm(xyz[-1] - xyz[0]))
    return round(height_mm * 0.1, 4), round(width_mm * 0.1, 4)


# ===================================================================
# OUTDATED: NOT USED BY THE PIPELINE. TRIANGLE MESH AND SURFACE AREA
# (surface_area_cm2 DROPPED). KEPT FOR REFERENCE ONLY.
# ===================================================================

def binary_to_mesh(
    itk_image: sitk.Image,
    smooth_iterations: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert binary mask to smoothed triangle mesh. Returns (vertices, faces)."""
    arr = sitk.GetArrayFromImage(itk_image).astype(np.float32)
    spacing = np.array(itk_image.GetSpacing())
    origin = np.array(itk_image.GetOrigin())
    direction = np.array(itk_image.GetDirection()).reshape(3, 3)

    spacing_zyx = spacing[::-1]
    # pad one voxel so the surface is closed at the array edge; shift back afterwards
    arr = np.pad(arr, 1, mode="constant")
    verts, faces, _, _ = marching_cubes(arr, level=0.5, spacing=tuple(spacing_zyx))
    verts -= spacing_zyx

    verts_xyz = verts[:, ::-1]
    verts_phys = verts_xyz @ direction.T + origin

    if smooth_iterations > 0:
        mesh = trimesh.Trimesh(vertices=verts_phys, faces=faces)
        trimesh.smoothing.filter_taubin(mesh, iterations=smooth_iterations)
        verts_phys = mesh.vertices
        faces = mesh.faces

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
