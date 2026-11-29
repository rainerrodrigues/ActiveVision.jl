# Hand-eye calibration: differentiable projection, robust reprojection loss,
# an online (per-frame) solver, and the classical batch AX = XB solution.
#
# Frames:
#   base  — robot base / world (where landmarks Pᵢ are expressed)
#   head  — the link the camera is bolted to (tip of the KinematicChain)
#   cam   — the camera optical frame (OpenCV: z forward, x right, y down)
#
#   X(ξ) = T_head^cam = exp(ξ^),      T_base^cam(q, ξ) = T_base^head(q) · X(ξ)
#   ûᵢ = π(K · (T_base^cam)⁻¹ · Pᵢ)

"""
    CameraIntrinsics(fx, fy, cx, cy; width=640, height=480)

Pinhole intrinsics (pixels). Lens distortion is assumed to be removed upstream.
"""
struct CameraIntrinsics
    fx::Float64
    fy::Float64
    cx::Float64
    cy::Float64
    width::Int
    height::Int
end
CameraIntrinsics(fx, fy, cx, cy; width::Integer=640, height::Integer=480) =
    CameraIntrinsics(fx, fy, cx, cy, width, height)

"The 3×3 matrix `K`."
intrinsic_matrix(K::CameraIntrinsics) = SMatrix{3, 3}(K.fx, 0.0, 0.0, 0.0, K.fy, 0.0, K.cx, K.cy, 1.0)

const MIN_DEPTH = 1e-3

"""
    project(K, p_cam) -> SVector{2}

Pinhole projection `π(K p)` of a point in the camera optical frame. Depth is
clamped at $(MIN_DEPTH) m so points behind the camera give large but finite
residuals (and finite gradients); check [`is_visible`](@ref) to mask them.
"""
@inline function project(K::CameraIntrinsics, p::AbstractVector)
    z = max(p[3], MIN_DEPTH)
    return SVector(K.fx * p[1] / z + K.cx, K.fy * p[2] / z + K.cy)
end

"Whether a camera-frame point is in front of the camera and inside the image."
is_visible(K::CameraIntrinsics, p::AbstractVector; margin=0.0) =
    p[3] > MIN_DEPTH && in_image(K, project(K, p); margin)

"Whether pixel `u` lies inside the image (with `margin` pixels of slack)."
in_image(K::CameraIntrinsics, u::AbstractVector; margin=0.0) =
    -margin <= u[1] <= K.width + margin && -margin <= u[2] <= K.height + margin

"""
    camera_pose(T_base_head, ξ) -> SMatrix{4,4}

`T_base^cam = T_base^head · exp(ξ^)`.
"""
camera_pose(T_bh::AbstractMatrix, ξ::AbstractVector) = T_bh * exp_se3(ξ)

"""
    project_landmarks(ξ, T_base_head, K, P) -> Vector{SVector{2}}

Predicted pixels of base-frame landmarks `P` for hand-eye twist `ξ`.
"""
function project_landmarks(ξ::AbstractVector, T_bh::AbstractMatrix, K::CameraIntrinsics, P::AbstractVector)
    Tcb = inv_se3(camera_pose(T_bh, ξ))
    return map(p -> project(K, transform_point(Tcb, p)), P)
end

"""
    huber(r2, δ)

Huber penalty written in terms of the *squared* residual norm `r2 = ‖e‖²`, so it
is smooth at `e = 0` (no `sqrt` there): `r2/2` if `‖e‖ ≤ δ`, else `δ(‖e‖ - δ/2)`.
"""
@inline huber(r2, δ) = r2 <= δ^2 ? r2 / 2 : δ * (sqrt(r2) - δ / 2)

"IRLS weight of the Huber penalty for residual norm `r`."
@inline huber_weight(r, δ) = r <= δ ? one(r) : δ / r

"""
    reprojection_loss(ξ, T_base_head, K, P, u_obs; δ=2.0, weights=nothing)

`Σᵢ wᵢ ρ_Huber(‖ûᵢ(ξ) - uᵢ‖)` over the landmarks of one frame. `weights` (e.g. a
visibility / inlier mask as 0/1) defaults to all ones.
"""
function reprojection_loss(ξ::AbstractVector, T_bh::AbstractMatrix, K::CameraIntrinsics,
                           P::AbstractVector, u_obs::AbstractVector; δ=2.0, weights=nothing)
    û = project_landmarks(ξ, T_bh, K, P)
    w = weights === nothing ? Ones(length(P)) : weights
    return sum(map((a, b, wi) -> wi * huber(sum(abs2, a - b), δ), û, u_obs, w))
end

# A tiny "vector of ones" so the unweighted loss allocates nothing extra.
struct Ones <: AbstractVector{Float64}
    n::Int
end
Base.size(o::Ones) = (o.n,)
Base.getindex(::Ones, ::Int) = 1.0

# ---------------------------------------------------------------------------
# Online solver

"""
    CalibrationFrame(T_base_head, u_obs, weights)

One camera frame: head pose from (cleaned) encoders, observed pixels of the
landmarks, and per-landmark 0/1 weights (visible and inlier).
"""
struct CalibrationFrame
    T_bh::SMatrix{4, 4, Float64, 16}
    u_obs::Vector{SVector{2, Float64}}
    weights::Vector{Float64}
end

"""
    OnlineHandEyeCalibrator(K, landmarks; ξ0=zeros(6), method=:gauss_newton, kwargs...)

Online estimator of the head-to-camera transform `X = exp(ξ^)`. Call
[`update!`](@ref) once per camera frame (30–60 Hz). It keeps a sliding window of
the last `window` frames and takes `steps` iterations per frame:

* `method = :gauss_newton` — Levenberg–Marquardt with Huber IRLS weights on the
  manifold (`X ← X · exp(δ^)`); converges in a handful of frames.
* `method = :adam` — `Zygote.gradient` of the Huber loss w.r.t. ξ and an
  `Optimisers.Adam` step; cheaper per step, slower to converge.

Frames leaving the window are not thrown away: their Gauss–Newton information
`JᵀWJ` is folded into a Gaussian prior on `X` (sliding-window marginalisation),
discounted by `forgetting` per merged frame, so the estimate keeps tightening
over time (`forgetting = 1` never forgets; `marginalize=false` turns the prior
off).

Landmarks whose residual is an outlier relative to the frame's other residuals
(median + `outlier_k` scaled MADs, but never below `outlier_floor_px`) are
dropped before the frame enters the window.

Keyword arguments: `huber_δ=2.0` px, `window=10`, `steps=2`, `λ=1e-3` (initial
LM damping), `lr=1e-3` (Adam), `outlier_k=4.0`, `outlier_floor_px=8.0`,
`marginalize=true`, `forgetting=0.999`.
"""
mutable struct OnlineHandEyeCalibrator{R, S}
    ξ::SVector{6, Float64}
    K::CameraIntrinsics
    landmarks::Vector{SVector{3, Float64}}
    method::Symbol
    huber_δ::Float64
    window::Int
    steps::Int
    λ::Float64
    outlier_k::Float64
    outlier_floor_px::Float64
    rule::R
    opt_state::S
    frames::Vector{CalibrationFrame}
    marginalize::Bool
    forgetting::Float64
    H_prior::SMatrix{6, 6, Float64, 36}
    X_prior::SMatrix{4, 4, Float64, 16}
    nupdates::Int
    last_cost::Float64
end

function OnlineHandEyeCalibrator(K::CameraIntrinsics, landmarks::AbstractVector;
                                 ξ0=zeros(6), method::Symbol=:gauss_newton, huber_δ=2.0,
                                 window::Integer=10, steps::Integer=2, λ=1e-3, lr=1e-3,
                                 outlier_k=4.0, outlier_floor_px=8.0, marginalize::Bool=true,
                                 forgetting=0.999)
    method in (:gauss_newton, :adam) || throw(ArgumentError("method must be :gauss_newton or :adam"))
    window >= 1 || throw(ArgumentError("window must be ≥ 1"))
    0 < forgetting <= 1 || throw(ArgumentError("forgetting must be in (0, 1]"))
    ξ = SVector{6, Float64}(ξ0)
    rule = Optimisers.Adam(lr)
    P = [SVector{3, Float64}(p) for p in landmarks]
    return OnlineHandEyeCalibrator(ξ, K, P, method, Float64(huber_δ), Int(window), Int(steps),
                                   Float64(λ), Float64(outlier_k), Float64(outlier_floor_px),
                                   rule, Optimisers.setup(rule, ξ), CalibrationFrame[],
                                   marginalize, Float64(forgetting), zeros(SMatrix{6, 6, Float64, 36}),
                                   exp_se3(ξ), 0, Inf)
end

"Current estimate of `X = T_head^cam`."
handeye_transform(cal::OnlineHandEyeCalibrator) = exp_se3(cal.ξ)

_has_prior(cal::OnlineHandEyeCalibrator) = cal.marginalize && any(!iszero, cal.H_prior)

"""
    window_loss(ξ, cal)

Huber reprojection cost of twist `ξ` over the calibrator's window, plus the
marginalisation prior `½‖L·log(X_prior⁻¹ X(ξ))‖²`.
"""
function window_loss(ξ::AbstractVector, cal::OnlineHandEyeCalibrator)
    # (sum(f, xs; init) has no Zygote rule, hence map + sum)
    c = isempty(cal.frames) ? zero(eltype(ξ)) :
        sum(map(f -> reprojection_loss(ξ, f.T_bh, cal.K, cal.landmarks, f.u_obs; δ=cal.huber_δ,
                                       weights=f.weights), cal.frames))
    if _has_prior(cal)
        L = SMatrix{6, 6, Float64}(_prior_chol(cal))
        c += sum(abs2, L * se3_minus(exp_se3(ξ), cal.X_prior)) / 2
    end
    return c
end

"""
    update!(cal, T_base_head, u_obs; visible=nothing, steps=cal.steps) -> cal
    update!(cal, chain, q, u_obs; kwargs...) -> cal

Feed one frame (head pose, or chain + cleaned joint angles) and observed pixels
(`NaN` for undetected landmarks) and refine the estimate.
"""
function update!(cal::OnlineHandEyeCalibrator, chain::KinematicChain, q::AbstractVector, u_obs; kwargs...)
    return update!(cal, forward_kinematics(chain, q), u_obs; kwargs...)
end

function update!(cal::OnlineHandEyeCalibrator, T_bh::AbstractMatrix, u_obs::AbstractVector;
                 visible=nothing, steps::Integer=cal.steps)
    length(u_obs) == length(cal.landmarks) ||
        throw(DimensionMismatch("expected $(length(cal.landmarks)) observations, got $(length(u_obs))"))
    all(isfinite, T_bh) || return cal                              # corrupt encoder frame: skip
    U = [SVector{2, Float64}(u[1], u[2]) for u in u_obs]
    w = Float64[(visible === nothing || visible[i]) && all(isfinite, U[i]) for i in eachindex(U)]
    U = [all(isfinite, u) ? u : SVector(0.0, 0.0) for u in U]   # masked anyway
    # Gate gross outliers relative to the current estimate.
    û = project_landmarks(cal.ξ, T_bh, cal.K, cal.landmarks)
    r = [norm(û[i] - U[i]) for i in eachindex(U)]
    w .*= residual_inliers(r, w .> 0; k=cal.outlier_k, floor=cal.outlier_floor_px)
    count(>(0), w) >= 3 || return cal                              # not enough support
    push!(cal.frames, CalibrationFrame(SMatrix{4, 4, Float64}(T_bh), U, w))
    if length(cal.frames) > cal.window
        old = popfirst!(cal.frames)
        cal.marginalize && _marginalize!(cal, old)
    end
    for _ in 1:steps
        cal.method === :gauss_newton ? _lm_step!(cal) : _adam_step!(cal)
    end
    cal.nupdates += 1
    return cal
end

function _adam_step!(cal::OnlineHandEyeCalibrator)
    g = Zygote.gradient(ξ -> window_loss(ξ, cal), cal.ξ)[1]
    g === nothing && return cal
    all(isfinite, g) || return cal
    cal.opt_state, cal.ξ = Optimisers.update(cal.opt_state, cal.ξ, SVector{6, Float64}(g))
    cal.last_cost = window_loss(cal.ξ, cal)
    return cal
end

# ---- analytic Gauss–Newton machinery (allocation-free, static 6×6 systems) ----

# Jacobian of the pinhole projection w.r.t. the camera-frame point (zero
# depth derivative where `project` clamps the depth).
@inline function _pinhole_jacobian(K::CameraIntrinsics, p::SVector{3})
    clamped = p[3] <= MIN_DEPTH
    iz = 1 / max(p[3], MIN_DEPTH)
    return SMatrix{2, 3}(K.fx * iz, 0.0, 0.0, K.fy * iz,
                         clamped ? 0.0 : -K.fx * p[1] * iz^2, clamped ? 0.0 : -K.fy * p[2] * iz^2)
end

# ∂p/∂δ of the camera-frame point p when the camera pose is perturbed on the
# right, T_bc ← T_bc · exp(δ^):  p ← exp(-δ^) p ≈ p - ρ + p^ φ.
@inline _dp_dδ(p::SVector{3}) = hcat(-SMatrix{3, 3}(1.0I), hat3(p))

# Huber/IRLS normal equations (H, g, cost, nobs) of `frames` at X.
function _pixel_system(cal::OnlineHandEyeCalibrator, X::SMatrix{4, 4, Float64}, frames)
    H = zeros(SMatrix{6, 6, Float64, 36}); g = zeros(SVector{6, Float64})
    cost = 0.0; nobs = 0
    for f in frames
        Tcb = inv_se3(f.T_bh * X)
        @inbounds for i in eachindex(cal.landmarks)
            f.weights[i] > 0 || continue
            p = transform_point(Tcb, cal.landmarks[i])
            e = project(cal.K, p) - f.u_obs[i]
            r2 = dot(e, e)
            w = huber_weight(sqrt(r2), cal.huber_δ)
            J = _pinhole_jacobian(cal.K, p) * _dp_dδ(p)
            H += w * (J' * J); g += w * (J' * e)
            cost += huber(r2, cal.huber_δ); nobs += 1
        end
    end
    return H, g, cost, nobs
end

function _pixel_cost(cal::OnlineHandEyeCalibrator, X::SMatrix{4, 4, Float64}, frames)
    cost = 0.0
    for f in frames
        Tcb = inv_se3(f.T_bh * X)
        @inbounds for i in eachindex(cal.landmarks)
            f.weights[i] > 0 || continue
            cost += huber(sum(abs2, project(cal.K, transform_point(Tcb, cal.landmarks[i])) - f.u_obs[i]), cal.huber_δ)
        end
    end
    return cost
end

_prior_chol(cal::OnlineHandEyeCalibrator) = cholesky(Symmetric(cal.H_prior + 1e-9I)).U

# Marginalisation prior ½‖L log(X_prior⁻¹ X)‖² and its linearisation at X.
function _prior_system(cal::OnlineHandEyeCalibrator, X::SMatrix{4, 4, Float64})
    _has_prior(cal) || return zeros(SMatrix{6, 6, Float64, 36}), zeros(SVector{6, Float64}), 0.0
    L = SMatrix{6, 6, Float64}(_prior_chol(cal))
    r = L * se3_minus(X, cal.X_prior)
    J = ForwardDiff.jacobian(δ -> L * se3_minus(X * exp_se3(δ), cal.X_prior), zeros(SVector{6, Float64}))
    return J' * J, J' * r, dot(r, r) / 2
end

function _prior_cost(cal::OnlineHandEyeCalibrator, X::SMatrix{4, 4, Float64})
    _has_prior(cal) || return 0.0
    r = SMatrix{6, 6, Float64}(_prior_chol(cal)) * se3_minus(X, cal.X_prior)
    return dot(r, r) / 2
end

function _lm_step!(cal::OnlineHandEyeCalibrator)
    X = exp_se3(cal.ξ)
    H, g, cost0, nobs = _pixel_system(cal, X, cal.frames)
    nobs == 0 && return cal
    Hp, gp, cp = _prior_system(cal, X)
    H += Hp; g += gp; cost0 += cp
    for _ in 1:8                                   # LM: raise damping until the cost drops
        Δ = -((H + cal.λ * Diagonal(diag(H) .+ 1e-9)) \ g)
        Xn = X * exp_se3(Δ)
        cost = _pixel_cost(cal, Xn, cal.frames) + _prior_cost(cal, Xn)
        if isfinite(cost) && cost <= cost0
            cal.ξ = log_se3(Xn)
            cal.λ = max(cal.λ / 3, 1e-7)
            cal.last_cost = cost
            return cal
        end
        cal.λ = min(cal.λ * 10, 1e7)
    end
    cal.last_cost = cost0
    return cal
end

# Fold a frame leaving the window into the Gaussian prior on X.
function _marginalize!(cal::OnlineHandEyeCalibrator, f::CalibrationFrame)
    X = exp_se3(cal.ξ)
    H, g, _, nobs = _pixel_system(cal, X, (f,))
    nobs == 0 && return cal
    # New prior = argmin of (γ · old prior + this frame only), by one Gauss–Newton
    # step from the current estimate. Re-centring on the current estimate instead
    # would double-count the frames still in the window.
    if _has_prior(cal)
        L = SMatrix{6, 6, Float64}(_prior_chol(cal))
        H += cal.forgetting * cal.H_prior
        g += cal.forgetting * (L' * (L * se3_minus(X, cal.X_prior)))
    end
    Δ = -((H + 1e-9I) \ g)
    cal.X_prior = X * exp_se3(Δ)
    cal.H_prior = (H + H') / 2
    return cal
end

"""
    calibration_covariance(cal; σ_px=1.0) -> SMatrix{6,6}

Gauss–Newton covariance `σ² (JᵀWJ + H_prior)⁻¹` of the right-perturbation δ of
`X` (ρ in m², φ in rad²) — a first-order uncertainty bound. `σ_px` is the pixel
noise standard deviation (it scales the prior too, which was accumulated in
units of pixels).
"""
function calibration_covariance(cal::OnlineHandEyeCalibrator; σ_px=1.0)
    isempty(cal.frames) && !_has_prior(cal) && return SMatrix{6, 6}(fill(Inf, 6, 6))
    X = exp_se3(cal.ξ)
    H = _pixel_system(cal, X, cal.frames)[1] + _prior_system(cal, X)[1]
    return σ_px^2 * inv(Symmetric(H))
end

# ---------------------------------------------------------------------------
# Classical batch AX = XB (Park & Martin 1994)

"""
    relative_motions(T_base_head, T_cam_target) -> (As, Bs)

Turn absolute head poses `T_base^head(i)` and target-in-camera poses
`T_cam^target(i)` (e.g. from PnP on a checkerboard) into consecutive relative
motions with `Aₖ X = X Bₖ`:

    Aₖ = T_base^head(k+1)⁻¹ · T_base^head(k),   Bₖ = T_cam^target(k+1) · T_cam^target(k)⁻¹
"""
function relative_motions(T_bh::AbstractVector, T_ct::AbstractVector)
    length(T_bh) == length(T_ct) || throw(DimensionMismatch("pose lists differ in length"))
    length(T_bh) >= 3 || throw(ArgumentError("need at least 3 poses (2 motions)"))
    As = [inv_se3(T_bh[k + 1]) * T_bh[k] for k in 1:length(T_bh)-1]
    Bs = [T_ct[k + 1] * inv_se3(T_ct[k]) for k in 1:length(T_ct)-1]
    return As, Bs
end

"""
    solve_ax_xb(As, Bs) -> SMatrix{4,4}

Closed-form least-squares solution of `Aᵢ X = X Bᵢ` on SE(3) (Park & Martin):
rotation by orthogonal Procrustes on the log-rotations (`αᵢ = R_X βᵢ`), then
translation from the stacked linear system `(R_Aᵢ - I) t_X = R_X t_Bᵢ - t_Aᵢ`.
Needs at least two motions with non-parallel rotation axes.
"""
function solve_ax_xb(As::AbstractVector, Bs::AbstractVector)
    length(As) == length(Bs) || throw(DimensionMismatch("As and Bs differ in length"))
    length(As) >= 2 || throw(ArgumentError("need at least 2 motions"))
    M = zeros(SMatrix{3, 3, Float64, 9})
    for (A, B) in zip(As, Bs)
        α = log_so3(rotation_part(A)); β = log_so3(rotation_part(B))
        M += α * β'
    end
    F = svd(Matrix(M))
    D = Diagonal([1.0, 1.0, sign(det(F.U * F.Vt))])
    RX = SMatrix{3, 3}(F.U * D * F.Vt)
    C = reduce(vcat, [Matrix(rotation_part(A) - I) for A in As])
    d = reduce(vcat, [Vector(RX * translation_part(B) - translation_part(A)) for (A, B) in zip(As, Bs)])
    tX = SVector{3}(C \ d)
    return homogeneous(RX, tX)
end

"""
    ax_xb_residual(X, A, B) -> SVector{6}

`log((X B)⁻¹ A X)`, zero when `A X = X B` holds exactly.
"""
ax_xb_residual(X::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix) = log_se3(inv_se3(X * B) * (A * X))

"""
    refine_ax_xb(X0, As, Bs; iters=10) -> SMatrix{4,4}

Gauss–Newton refinement of `X` on SE(3), minimising `Σ ‖log((X B)⁻¹ A X)‖²`.
"""
function refine_ax_xb(X0::AbstractMatrix, As::AbstractVector, Bs::AbstractVector; iters::Integer=10)
    X = SMatrix{4, 4, Float64}(X0)
    res(δ, X) = reduce(vcat, [ax_xb_residual(X * exp_se3(δ), A, B) for (A, B) in zip(As, Bs)])
    for _ in 1:iters
        r = res(zeros(6), X)
        J = ForwardDiff.jacobian(δ -> res(δ, X), zeros(6))
        Δ = -(J' * J + 1e-9I) \ (J' * r)
        X = X * exp_se3(SVector{6}(Δ))
        norm(Δ) < 1e-12 && break
    end
    return X
end
