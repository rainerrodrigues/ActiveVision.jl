"""
    ActiveVision

Differentiable hand-eye calibration and active gaze control for robot heads
and arms: SE(3) Lie-algebra parameterisation, Zygote-compatible forward
kinematics on RigidBodyDynamics.jl, online robust reprojection-based
calibration, visual servoing by AD, and a synthetic closed-loop plant.
"""
module ActiveVision

using LinearAlgebra
using Printf
using Random
using Statistics: median, median!
using TOML
using StaticArrays
using ChainRulesCore
using ForwardDiff
using Zygote
using Optimisers
using RigidBodyDynamics
using RigidBodyDynamics: Bounds
using PrecompileTools: @setup_workload, @compile_workload

include("se3_manifold.jl")
include("kinematics_ad.jl")
include("preprocessing.jl")
include("calibration.jl")
include("camera_model.jl")
include("calibration_full.jl")
include("gaze_control.jl")
include("gaze_advanced.jl")
include("perception.jl")
include("io.jl")
include("simulation.jl")
include("precompile.jl")

# SE(3)
export hat3, vee3, hat_se3, exp_so3, log_so3, exp_se3, log_se3, inv_se3, left_jacobian_so3,
       homogeneous, rotation_part, translation_part, transform_point, retract, se3_minus,
       rotation_angle_error, translation_error, is_se3
# kinematics
export KinematicChain, forward_kinematics, fk_jacobian, fk_spatial_jacobian!, num_dofs, JointLimits, within_limits,
       pan_tilt_head, serial_chain
# preprocessing
export HampelFilter, hampel!, EncoderFilter, filter_encoders!, KeypointFilter, filter_keypoints!,
       residual_inliers, clean_sensor_log
# calibration
export CameraIntrinsics, intrinsic_matrix, project, is_visible, in_image, camera_pose,
       project_landmarks, huber, reprojection_loss, OnlineHandEyeCalibrator, update!,
       handeye_transform, window_loss, calibration_covariance, relative_motions, solve_ax_xb,
       ax_xb_residual, refine_ax_xb
# camera models
export CameraModel, params, project_params, distort_normalized, undistort_pixel, undistort_points,
       normalized_coordinates, ZoomLens, focal_length, zoom_for_focal, intrinsics
# full calibration
export OnlineCalibrator, CalibrationState, ParameterLayout, calibration_state, target_pose, time_offset,
       joint_offsets, camera_models, predict_observations, ObservabilityReport, observability,
       view_information, candidate_views, next_best_view
# gaze control
export GazeController, gaze_error, gaze_loss, gaze_step, safe_command, safe_position, safe_step,
       limit_penalty, image_center, ibvs_interaction_matrix, SphereOccluder, line_of_sight_clearance,
       TargetTracker, predict!, correct!, target_position, target_velocity, track_step, GazeMPC, mpc_step!,
       PTZController, ptz_step, apparent_size
# persistence
export save_calibration, load_calibration, write_camera_info, read_camera_info
# perception
export MotionKeypointFilter, predict_keypoint, triangulate, landmark_colors, detect_color_blobs
# simulation
export random_landmarks, optical_mount, simulate_observations, WalkingPerturbation, BacklashPlant,
       step!, EncoderModel, measure, simulate_calibration, RigTruth, calibration_errors,
       simulate_rig_calibration, render_camera_view, spatialrender_camera, render_landmarks_image,
       simulate_image_calibration, write_calibration_bag, read_bag_streams, replay_bag

end
