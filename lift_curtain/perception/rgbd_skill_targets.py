"""Visible RGB-D guidance in a local odometry frame; never a passage certificate.

Optical coordinates are ROS (+z forward, +x right, +y down), depth is axial
metres, and robot coordinates are pelvis +x forward/+y left/+z up. Timestamps
use time.monotonic(), including segmentation time. No simulator state is an
input to this module. Reach boxes are provisional necessary checks, not IK.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import importlib
import sys
import time
import numpy as np


@dataclass
class VisibleEdges:
    valid: bool
    left_robot_m: np.ndarray | None = None
    right_robot_m: np.ndarray | None = None
    plane_normal_robot: np.ndarray | None = None
    width_m: float | None = None
    uncertainty_m: float | None = None
    latency_s: float = 0.
    reason: str = ''
    left_visible: bool = True
    right_visible: bool = True


def rigid_transform(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError('INVALID_RIGID_TRANSFORM')
    return t


def transform_edges(edges, transform):
    t = rigid_transform(transform)
    if not edges.valid:
        return replace(edges)
    def point(p):
        return None if p is None else t[:3, :3] @ p + t[:3, 3]
    return replace(edges, left_robot_m=point(edges.left_robot_m),
                   right_robot_m=point(edges.right_robot_m),
                   plane_normal_robot=t[:3, :3] @ edges.plane_normal_robot)


def mask_from_box(rgb, depth, box):
    """Image-only GrabCut initialization; return mask before filtering depth."""
    import cv2
    rgb = np.asarray(rgb)
    h, w = np.asarray(depth).shape
    if rgb.shape != (h, w, 3) or len(box) != 4 or not np.isfinite(box).all():
        raise ValueError('INVALID_VISUAL_BOX_OR_IMAGE')
    x0, y0, x1, y1 = map(int, box)
    x0, y0, x1, y1 = max(1, x0), max(1, y0), min(w-1, x1), min(h-1, y1)
    if x1 <= x0+2 or y1 <= y0+2:
        raise ValueError('INVALID_VISUAL_BOX')
    mask = np.zeros((h, w), np.uint8)
    cv2.grabCut(rgb.astype(np.uint8), mask, (x0, y0, x1-x0, y1-y0),
                np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    return (mask == 1) | (mask == 3)


class GroundedMask:
    """Optional local Grounding-DINO + SAM; never download model files."""
    def __init__(self, detector_path=None, sam_path=None, python_overlay_path=None, vision_device='cuda:0'):
        self.detector_path = detector_path
        self.sam_path = sam_path
        self.python_overlay_path = python_overlay_path
        if vision_device not in ('cpu', 'cuda:0'):
            raise ValueError('Vision must share the authorized cuda:0 device or use cpu')
        self.vision_device = vision_device
        self.loaded = None

    def preflight(self, *, probe_dependencies=False):
        """Readiness only: no model loading, CUDA initialization or downloads.

        Dependency probing is explicit because transformers lazy imports may
        load optional audio/video backends. Importing this module never does.
        """
        assets = {}
        for name, value in (('grounding_dino', self.detector_path), ('sam', self.sam_path)):
            path = Path(value) if value else None
            assets[name] = bool(path and (path/'config.json').is_file()
                and (path/'preprocessor_config.json').is_file()
                and any(path.glob('*.safetensors*')))
        result = dict(ready=False, missing_local_weights=[name for name, present in assets.items() if not present],
            dependency_probe='NOT_REQUESTED',
            python_overlay_path=self.python_overlay_path, overlay_sha256=None, vision_device=self.vision_device)
        if self.python_overlay_path:
            overlay = Path(self.python_overlay_path)
            if not overlay.is_dir():
                result['error'] = 'VISION_OVERLAY_UNAVAILABLE: '+str(overlay)
                return result
            digest = hashlib.sha256()
            try:
                for path in sorted(overlay.rglob('*')):
                    if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                        digest.update(str(path.relative_to(overlay)).encode()+b'\0')
                        with path.open('rb') as handle:
                            for chunk in iter(lambda: handle.read(1024*1024), b''):
                                digest.update(chunk)
                result['overlay_sha256'] = digest.hexdigest()
            except OSError as exc:
                result['error'] = f'VISION_OVERLAY_UNREADABLE: {exc}'
                return result
        if probe_dependencies:
            try:
                self.dependencies()
                result['dependency_probe'] = 'READY'
            except RuntimeError as exc:
                result['dependency_probe'] = 'FAILED'
                result['error'] = str(exc)
                return result
        result['ready'] = not result['missing_local_weights'] and result['dependency_probe'] == 'READY'
        if result['missing_local_weights']:
            result['error'] = 'VISION_LOCAL_WEIGHTS_UNAVAILABLE: '+','.join(result['missing_local_weights'])
        return result

    def dependencies(self):
        """Prepend only the explicitly configured overlay before lazy imports."""
        if self.python_overlay_path:
            overlay = Path(self.python_overlay_path)
            if not overlay.is_dir():
                raise RuntimeError('VISION_OVERLAY_UNAVAILABLE: '+str(overlay))
            value = str(overlay.resolve())
            if value in sys.path:
                sys.path.remove(value)
            sys.path.insert(0, value)
        names = ('GroundingDinoProcessor', 'GroundingDinoForObjectDetection', 'SamProcessor', 'SamModel')
        try:
            module = importlib.import_module('transformers')
            return tuple(getattr(module, name) for name in names)
        except Exception as exc:
            # Keep the complete lazy-import cause (e.g. a torchaudio CUDA .so
            # mismatch), not only transformers' outer ModuleNotFoundError.
            causes, current = [], exc
            while current is not None and len(causes) < 8:
                causes.append(f'{type(current).__name__}: {current}')
                current = current.__cause__ or current.__context__
            raise RuntimeError('VISION_DEPENDENCY_UNAVAILABLE: '+' <- '.join(causes)) from exc

    def __call__(self, rgb, depth, box=None, *, box_filter=None):
        if box is not None:
            return mask_from_box(rgb, depth, box)
        if not all(p and Path(p).is_dir() for p in (self.detector_path, self.sam_path)):
            raise RuntimeError('VISION_UNAVAILABLE: supply local detector/SAM directories or an image-only box')
        GroundingDinoProcessor, GroundingDinoForObjectDetection, SamProcessor, SamModel = self.dependencies()
        import torch
        from PIL import Image
        if self.loaded is None:
            self.loaded = (GroundingDinoProcessor.from_pretrained(self.detector_path, local_files_only=True),
                GroundingDinoForObjectDetection.from_pretrained(self.detector_path, local_files_only=True).to(self.vision_device),
                SamProcessor.from_pretrained(self.sam_path, local_files_only=True),
                SamModel.from_pretrained(self.sam_path, local_files_only=True).to(self.vision_device))
        proc, model, sproc, sam = self.loaded
        im = Image.fromarray(rgb[:, :, :3].astype(np.uint8))
        inputs = proc(images=im, text='curtain.', return_tensors='pt').to(self.vision_device)
        with torch.no_grad():
            det = model(**inputs)
        result = proc.post_process_grounded_object_detection(det, inputs.input_ids, target_sizes=[im.size[::-1]])[0]
        if not len(result['boxes']):
            raise RuntimeError('NO_VISUAL_CURTAIN_DETECTION')
        # A high-scoring text detection can be a visible robot arm. Optional
        # encoder/depth rejection selects another *current image* detection;
        # it never carries an old mask forward or invents an occluded surface.
        ranked=result['scores'].argsort(descending=True).cpu().tolist()
        self.last_box_candidates=[]
        box=None
        for index in ranked:
            candidate=result['boxes'][index].cpu().tolist()
            accepted=box_filter is None or bool(box_filter(candidate))
            self.last_box_candidates.append(dict(box=candidate,score=float(result['scores'][index]),accepted=accepted))
            if accepted:
                box=candidate;break
        if box is None:raise RuntimeError('NO_NONROBOT_VISUAL_CURTAIN_DETECTION')
        inputs = sproc(images=im, input_boxes=[[box]], return_tensors='pt').to(self.vision_device)
        with torch.no_grad():
            out = sam(**inputs)
        masks = sproc.image_processor.post_process_masks(out.pred_masks.cpu(), inputs['original_sizes'].cpu(),
                                                         inputs['reshaped_input_sizes'].cpu())[0]
        return masks[0, int(out.iou_scores[0, 0].argmax())].numpy().astype(bool)


def extract_edges(rgb, depth, intrinsic, camera_to_robot, mask, *, stamp=None,
                  depth_range=(.1, 8.), now=None, allow_partial=False):
    """Fit a visible surface; reject missing depth, clipping and major occlusion.

    Unknown fully occluded outer edges cannot be recovered. A first estimate
    therefore bounds only the visible region, never expands the legal boundary.
    Partial mode permits one lateral crop after initialization; that edge is
    absent (None), never inferred from the image border or assigned a width.
    """
    started = time.monotonic() if now is None else float(now)
    age = 0. if stamp is None else started-float(stamp)
    def invalid(reason):
        return VisibleEdges(False, latency_s=max(0., age), reason=reason)
    z, rgb, mask = np.asarray(depth), np.asarray(rgb), np.asarray(mask)
    k = np.asarray(intrinsic, dtype=float)
    if not np.isfinite(age) or age < 0:
        return invalid('INVALID_TIMESTAMP')
    if (z.ndim != 2 or mask.shape != z.shape or rgb.shape != (*z.shape, 3)
            or k.shape != (3, 3) or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1])+abs(k[1, 0]) > 1e-8):
        return invalid('INVALID_IMAGE_OR_INTRINSICS')
    try:
        t = rigid_transform(camera_to_robot)
    except ValueError:
        return invalid('INVALID_EXTRINSICS')
    m = mask.astype(bool)
    if m.sum() < 100:
        return invalid('INSUFFICIENT_VISIBLE_DEPTH')
    yy, xx = np.where(m)
    image_low_clipped = xx.min() <= 1
    image_high_clipped = xx.max() >= z.shape[1]-2
    if (image_low_clipped or image_high_clipped) and not allow_partial:
        return invalid('LATERAL_EDGE_CLIPPED')
    if image_low_clipped and image_high_clipped:
        return invalid('BOTH_LATERAL_EDGES_CLIPPED')
    good = m & np.isfinite(z) & (z > depth_range[0]) & (z < depth_range[1])
    if good.sum() < 100 or good.sum()/m.sum() < .85:
        return invalid('DEPTH_OCCLUDED_OR_MISSING')
    # Large holes/split masks must not be treated as a continuous visible panel.
    rows = np.unique(yy)
    fills = [m[y].sum()/(np.flatnonzero(m[y])[-1]-np.flatnonzero(m[y])[0]+1) for y in rows]
    if np.mean(np.asarray(fills) < .8) > .2:
        return invalid('MASK_OCCLUDED_OR_FRAGMENTED')
    y, x = np.where(good)
    sample = np.linspace(0, len(x)-1, min(5000, len(x)), dtype=int)
    x, y = x[sample], y[sample]
    points = np.c_[(x-k[0, 2])*z[y, x]/k[0, 0], (y-k[1, 2])*z[y, x]/k[1, 1], z[y, x]]
    points = points @ t[:3, :3].T + t[:3, 3]
    center = np.median(points, axis=0)
    _, singular, v = np.linalg.svd(points-center, full_matrices=False)
    if singular[1]/np.sqrt(len(points)) < .03:
        return invalid('DEGENERATE_SURFACE')
    normal = v[-1]
    if np.dot(normal, center) > 0:
        normal = -normal
    residual = np.abs((points-center) @ normal)
    uncertainty = max(.01, float(np.quantile(residual, .95)), float(np.median(z[y, x])/min(k[0, 0], k[1, 1])))
    if uncertainty > .05 or abs(normal[2]) > .5 or abs(normal[0]) < .5:
        return invalid('UNCERTAIN_OR_NONFRONTAL_SURFACE')
    # Trim only plane outliers; percentile edges conservatively shrink coverage.
    keep = residual <= max(.02, 3*uncertainty)
    points, x = points[keep], x[keep]
    lo, hi = np.quantile(points[:, 1], [.02, .98])
    left = np.median(points[points[:, 1] >= hi], axis=0)
    right = np.median(points[points[:, 1] <= lo], axis=0)
    # Label image crop sides in robot coordinates, including cameras with a
    # reversed image axis. The cropped sample is not a measured cloth edge.
    left_uses_image_low = np.median(x[points[:, 1] >= hi]) < np.median(x[points[:, 1] <= lo])
    left_visible = not (image_low_clipped if left_uses_image_low else image_high_clipped)
    right_visible = not (image_high_clipped if left_uses_image_low else image_low_clipped)
    width = float(np.linalg.norm((left-right)[:2]))
    latency = age + (0. if now is not None else time.monotonic()-started)
    partial = not (left_visible and right_visible)
    reason = 'RGBD_PARTIAL_VISIBLE_SURFACE_ONLY' if partial else 'RGBD_VISIBLE_SURFACE_ONLY'
    return VisibleEdges(width > .2, left if left_visible else None, right if right_visible else None,
                        normal, None if partial else width, uncertainty, latency,
                        reason if width > .2 else 'INSUFFICIENT_VISIBLE_WIDTH', left_visible, right_visible)


def body_candidate(edges, swept_width, margin, side, *, initial_edges=None,
                   stand_off=.4, edge_inset=.075, hand_height=.37,
                   reach_bounds=(((.20, -.12, .15), (.50, .50, .55)),
                                 ((.20, -.50, .15), (.50, .12, .55))),
                   max_uncertainty=.05):
    """A legal stance with at least one possible hand; no assertion of opening.

    The fixed initial extent constrains stance. Current edges select the contact
    point. Robot yaw remains fixed to initial odometry heading; reach boxes and
    body footprint are expressed in that robot frame.
    """
    if side not in ('left', 'right'):
        raise ValueError('INVALID_SIDE')
    initial = edges if initial_edges is None else initial_edges
    if not edges.valid or not initial.valid:
        raise ValueError('VISION_INVALID')
    if not (initial.left_visible and initial.right_visible):
        raise ValueError('INITIAL_BOUNDARY_REQUIRES_BOTH_EDGES')
    if not (edges.left_visible if side == 'left' else edges.right_visible):
        raise ValueError('OPERATION_EDGE_NOT_VISIBLE')
    for estimate in (edges, initial):
        vectors = [estimate.plane_normal_robot]
        if estimate.left_visible:
            vectors.append(estimate.left_robot_m)
        if estimate.right_visible:
            vectors.append(estimate.right_robot_m)
        if (any(np.asarray(v).shape != (3,) or not np.isfinite(v).all() for v in vectors)
                or estimate.uncertainty_m is None or abs(estimate.plane_normal_robot[0]) < .5):
            raise ValueError('INVALID_OR_UNCERTAIN_GEOMETRY')
    values = np.r_[swept_width, margin, stand_off, edge_inset, hand_height,
                   edges.uncertainty_m, initial.uncertainty_m]
    if (not np.isfinite(values).all() or swept_width <= 0 or margin < 0 or stand_off <= 0
            or edge_inset < 0 or not 0 <= edges.uncertainty_m <= max_uncertainty
            or not 0 <= initial.uncertainty_m <= max_uncertainty):
        raise ValueError('INVALID_OR_UNCERTAIN_GEOMETRY')
    delta = initial.left_robot_m-initial.right_robot_m
    tangent = delta.copy(); tangent[2] = 0
    length = np.linalg.norm(tangent)
    if not np.isfinite(length) or length < .2:
        raise ValueError('INVALID_BOUNDARY')
    tangent /= length
    normal = np.array([-tangent[1], tangent[0], 0.])  # points toward the robot
    if normal[0] > 0:
        normal = -normal
    center = (initial.left_robot_m+initial.right_robot_m)/2
    # Square swept footprint; conservative for an oblique obstacle boundary.
    half = swept_width/2*(abs(tangent[0])+abs(tangent[1]))
    allowance = length/2-half-margin-max(edges.uncertainty_m, initial.uncertainty_m)
    if allowance < 0:
        raise ValueError('GEOMETRICALLY_INFEASIBLE_CANDIDATE')
    sign = 1 if side == 'left' else -1
    target = (edges.left_robot_m if sign == 1 else edges.right_robot_m).copy()
    live_tangent = tangent.copy()
    if edges.left_visible and edges.right_visible:
        live_tangent = edges.left_robot_m-edges.right_robot_m
        live_tangent[2] = 0
        live_tangent /= np.linalg.norm(live_tangent)
    target -= sign*edge_inset*live_tangent
    target[2] = hand_height
    # Project height onto the fitted visible plane at the chosen lateral point.
    anchor = edges.left_robot_m if sign == 1 else edges.right_robot_m
    n = edges.plane_normal_robot
    target[0] = anchor[0]-(n[1]*(target[1]-anchor[1])+n[2]*(target[2]-anchor[2]))/n[0]
    goal = center + sign*allowance*tangent + stand_off*normal
    # Follow the current surface in depth without moving original lateral bounds.
    goal += np.dot(target-goal, normal)*normal + stand_off*normal
    goal[2] = 0
    bounds = np.asarray(reach_bounds, dtype=float)
    if bounds.shape != (2, 2, 3) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('INVALID_REACH_BOUNDS')
    relative = target-goal
    padding = edges.uncertainty_m
    reachable = ((relative >= bounds[:, 0]+padding) & (relative <= bounds[:, 1]-padding)).all(axis=1)
    if not reachable.any():
        raise ValueError('HAND_TARGET_UNREACHABLE')
    return goal, target, reachable


class RGBDGuidance:
    """Public 21D command boundary: images, calibration, FK and legal odometry."""
    def __init__(self, config, side):
        self.config, self.side = config, side
        self.initial_boundary = None
        self.live = None
        self.capture_pose = None
        self.stamp = None
        self.reason = 'NO_RGBD_FRAME'

    def observe(self, rgb, depth, intrinsic, camera_to_robot, mask, robot_to_odometry, *, stamp, now=None):
        pose = rigid_transform(robot_to_odometry)
        self.live = extract_edges(rgb, depth, intrinsic, camera_to_robot, mask, stamp=stamp, now=now,
                                  depth_range=self.config['clipping_range_m'],
                                  allow_partial=self.initial_boundary is not None)
        if self.live.valid and not (self.live.left_visible if self.side == 'left' else self.live.right_visible):
            self.live = replace(self.live, valid=False, reason='OPERATION_EDGE_NOT_VISIBLE')
        self.capture_pose, self.stamp = pose.copy(), stamp
        self.reason = self.live.reason
        if (self.live.valid and self.live.left_visible and self.live.right_visible
                and self.initial_boundary is None and self.live.latency_s <= self.config['max_target_age_s']):
            # Detached copy in a fixed episode odometry frame. Never refit it.
            self.initial_boundary = transform_edges(self.live, pose)
        return self.live

    def condition(self, robot_to_odometry, *, now=None, odometry_uncertainty=0.):
        """Same appended21 order as existing checkpoints; latency gates validity."""
        zero = np.zeros(21, dtype=np.float32)
        now = time.monotonic() if now is None else now
        if self.live is None or not self.live.valid or self.initial_boundary is None:
            return zero
        age = now-self.stamp
        if not np.isfinite(age) or age < 0 or age > self.config['max_target_age_s']:
            self.reason = 'STALE_RGBD_TARGET'
            return zero
        inverse = np.linalg.inv(rigid_transform(robot_to_odometry))
        live = transform_edges(self.live, inverse @ self.capture_pose)
        initial = transform_edges(self.initial_boundary, inverse)
        if not np.isfinite(odometry_uncertainty) or odometry_uncertainty < 0:
            self.reason = 'INVALID_ODOMETRY'
            return zero
        live.uncertainty_m += odometry_uncertainty
        initial.uncertainty_m += odometry_uncertainty
        try:
            goal, target, reachable = body_candidate(live, self.config['swept_width_m'], self.config['candidate_margin_m'],
                self.side, initial_edges=initial, stand_off=self.config['stand_off_m'],
                edge_inset=self.config['edge_inset_m'], hand_height=self.config['hand_height_root_m'],
                reach_bounds=self.config['hand_reach_bounds_root_m'], max_uncertainty=self.config['max_uncertainty_m'])
        except ValueError as exc:
            self.reason = str(exc)
            return zero
        # Targets are optional for either hand, not a demand to co-locate palms.
        # PPO chooses one/both/alternation. Impossible hand gets a zero target.
        targets = np.where(reachable[:, None], target, 0.).ravel()
        self.reason = 'VALID_VISIBLE_GOAL_REACH_BOX_ONLY'
        left_input = live.left_robot_m if live.left_visible else np.zeros(3)
        right_input = live.right_robot_m if live.right_visible else np.zeros(3)
        return np.r_[1 if self.side == 'left' else -1, goal, left_input, right_input,
                     targets, live.plane_normal_robot, 1., live.uncertainty_m].astype(np.float32)


class ProprioceptiveOdometry:
    """Planar stationary-foot FK + IMU yaw integration, without world pose.

    Lowest-foot support is an estimate, not contact truth. Slip and simultaneous
    foot motion cause drift; a growing uncertainty eventually stops guidance.
    """
    def __init__(self):
        self.pose = np.eye(4)
        self.previous_feet = None
        self.uncertainty_m = .005

    def update(self, feet_robot, yaw_rate, dt):
        feet = np.asarray(feet_robot, dtype=float)
        if feet.shape != (2, 3) or not np.isfinite(feet).all() or not np.isfinite([yaw_rate, dt]).all() or dt <= 0:
            raise ValueError('INVALID_PROPRIOCEPTIVE_ODOMETRY')
        angle = yaw_rate*dt
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        if self.previous_feet is not None:
            supported = (feet[:, 2] <= feet[:, 2].min()+.02) & (self.previous_feet[:, 2] <= self.previous_feet[:, 2].min()+.02)
            if supported.any():
                shifts = self.previous_feet-feet @ rotation.T
                shift = np.mean(shifts[supported], axis=0); shift[2] = 0
                self.pose[:3, 3] += self.pose[:3, :3] @ shift
                self.uncertainty_m += .02*np.linalg.norm(shift)+.001*dt
            else:
                self.uncertainty_m += .1*dt
        self.pose[:3, :3] = self.pose[:3, :3] @ rotation
        self.previous_feet = feet.copy()
        return self.pose.copy()


def save_rgbd_evidence(directory, frame_id, rgb, depth, intrinsic, camera_to_robot, mask, **metadata):
    """Lossless sensor arrays + viewable RGB/depth PNGs and per-frame calibration."""
    from PIL import Image
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory/f'{frame_id:08d}'
    np.savez_compressed(stem.with_suffix('.npz'), rgb=rgb, depth_m=depth, mask=mask,
                        intrinsic=intrinsic, camera_to_robot=camera_to_robot, **metadata)
    Image.fromarray(np.asarray(rgb, np.uint8)).save(str(stem)+'_rgb.png')
    # Preview in integer millimetres; NPZ retains the original floats/invalids.
    preview = np.clip(np.nan_to_num(depth, nan=0., posinf=0., neginf=0.)*1000, 0, 65535).astype(np.uint16)
    Image.fromarray(preview).save(str(stem)+'_depth_mm.png')
    return stem.with_suffix('.npz')
