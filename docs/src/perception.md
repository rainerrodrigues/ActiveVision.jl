# Perception and data

## Real-time filters

* [`EncoderFilter`](@ref) / [`HampelFilter`](@ref): a causal, slope-compensated
  Hampel filter for encoder spikes.
* [`KeypointFilter`](@ref): a temporal spike detector for keypoints, suited to
  slow image motion.
* [`MotionKeypointFilter`](@ref): predicts keypoints from the head's own
  rotation (infinite homography), so it keeps working through saccades.

## Geometry

* [`CameraModel`](@ref): pinhole plus radial–tangential distortion, with
  [`undistort_pixel`](@ref).
* [`triangulate`](@ref): multi-view DLT plus Gauss–Newton refinement.

## ROS 2 bags (SpatialRender extension)

* [`write_calibration_bag`](@ref) / [`read_bag_streams`](@ref) handle
  `sensor_msgs/JointState` plus keypoints as `geometry_msgs/PolygonStamped`.
  Each keypoint is one point in landmark order: x = u, y = v, NaN when missing.
* [`replay_bag`](@ref) interpolates joint angles and velocities at each image
  stamp and feeds a calibrator.

## Rendered images (SpatialRender extension)

* [`render_landmarks_image`](@ref) draws landmarks as uniquely coloured dots
  ([`landmark_colors`](@ref)).
* [`detect_color_blobs`](@ref) finds them again.
* [`simulate_image_calibration`](@ref) closes the loop through real rendered
  images, a stand-in for a fiducial detector.

## Offline logs (KaosCleaner extension)

[`clean_sensor_log`](@ref) runs KaosCleaner's centred Hampel filter and
imputation over CSV/Parquet/JSON logs.
