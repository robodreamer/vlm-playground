# Tracked 6D Object-Pose Exploration — 2026-08-07

## Deferred implementation

Revisit after the live VLM and detector experience is stable.

### Current state

RF-DETR Nano currently produces independent per-frame labels, confidence scores, and 2D
bounding boxes. Despite their visual continuity, detections do not yet have persistent
track IDs. A box alone cannot provide a true 6D pose: metric translation and orientation
also require camera intrinsics, object geometry or reference views, and usually depth or
reliable RGB correspondences.

### Recommended low-overhead pipeline

1. Associate RF-DETR detections with persistent track IDs using a lightweight tracker.
2. Use [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) with each detection box as a
   prompt, then propagate the object mask between detector keyframes.
3. Calibrate the webcam once and retain its intrinsic matrix and distortion parameters.
4. Select a pose backend per object:
   - Known CAD mesh, RGB only: [GoTrack](https://github.com/facebookresearch/gotrack), with
     a coarse initial pose and known camera intrinsics.
   - CAD mesh or reference views with RGB-D: [FoundationPose](https://github.com/NVlabs/FoundationPose)
     for initialization and subsequent tracking/refinement.
   - No object model: provide an explicitly approximate mode using a mask, depth, a
     back-projected point cloud, PCA/oriented bounding box, and temporal filtering.
5. Render the resulting `SE(3)` transform as XYZ axes and a projected 3D cuboid. Keep VLM
   narration outside the real-time pose loop.
6. Run expensive detection and pose initialization only on acquisition, low confidence,
   or track loss. Use the mask and pose trackers on intervening frames.

### Model notes

- [SAM 3.1](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) is the
  current full SAM option and adds faster multiplexed multi-object video tracking. It is
  likely unnecessary overhead here because RF-DETR already supplies object labels and
  boxes; revisit it if text-prompted open-vocabulary tracking becomes a requirement.
- EdgeTAM is the preferred initial mask tracker because it accepts box prompts and targets
  efficient video operation.
- [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) could generate an
  approximate mesh once from a masked image. Treat this as an experimental bootstrap, not
  a precision or metric CAD replacement.
- [Any6D](https://github.com/taeyeopl/Any6D) is another model-free option when a single
  RGB-D anchor observation is available.
- If only a regular webcam is available, metric monocular depth can be approximated with
  [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything). Its small
  model is still material GPU overhead, so a depth camera or an RGB-only CAD tracker is
  preferable while a large VLM is resident.

### Constraints and expected behavior

- Monocular video without known object scale cannot guarantee metric translation.
- PCA-derived axes are geometric rather than semantic; axes may flip for symmetric or
  weakly textured objects.
- Cups, bottles, balls, and other symmetric objects have inherently ambiguous rotations.
- Gemma 4 E4B leaves limited headroom on a 24 GB GPU. A pose-enabled profile should use
  Gemma 4 E2B, quantize/offload the VLM, or avoid keeping every perception model resident.
- A depth camera plus FoundationPose is the preferred route for robotics-grade results.
  GoTrack is the preferred low-overhead experiment for calibrated RGB and known meshes.

### Suggested first milestone

Add an experimental **Pose mode** that tracks one user-selected object, assigns a stable
ID, obtains an EdgeTAM mask, and draws a temporally stable approximate XYZ frame. Keep the
pose backend behind an interface so GoTrack or FoundationPose can replace the approximate
estimator later without changing the webcam UI.
