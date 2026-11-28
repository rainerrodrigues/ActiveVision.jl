# Lie group utilities for SO(3) / SE(3).
#
# Conventions (Solà et al. 2018, "A micro Lie theory"):
#   * twist ξ = [ρ; φ] ∈ ℝ⁶: translational part ρ first, rotational part φ second
#   * X(ξ) = exp(ξ^) ∈ SE(3), returned as a 4×4 homogeneous SMatrix
#   * right perturbation: X ⊕ δ = X · exp(δ^)
#
# Everything is written with StaticArrays and branch-on-scalar Taylor expansions
# so that Zygote, ForwardDiff and ChainRules all produce finite gradients, also
# at the identity (θ → 0) where the closed forms are 0/0.

const SMat3{T} = SMatrix{3, 3, T, 9}
const SMat4{T} = SMatrix{4, 4, T, 16}

"""
    hat3(ω) -> SMatrix{3,3}

Skew-symmetric matrix with `hat3(ω) * v == ω × v`.
"""
@inline hat3(ω::AbstractVector) = SMatrix{3, 3}(0, ω[3], -ω[2], -ω[3], 0, ω[1], ω[2], -ω[1], 0)

"""
    vee3(W) -> SVector{3}

Inverse of [`hat3`](@ref). Uses the antisymmetric part so it is robust to round-off.
"""
@inline vee3(W::AbstractMatrix) = SVector((W[3, 2] - W[2, 3]) / 2, (W[1, 3] - W[3, 1]) / 2, (W[2, 1] - W[1, 2]) / 2)

"""
    hat_se3(ξ) -> SMatrix{4,4}

The 4×4 matrix of the twist `ξ = [ρ; φ]` in 𝔰𝔢(3).
"""
function hat_se3(ξ::AbstractVector)
    ρ = SVector(ξ[1], ξ[2], ξ[3]); W = hat3(SVector(ξ[4], ξ[5], ξ[6]))
    z = zero(eltype(W))
    return SMatrix{4, 4}(W[1, 1], W[2, 1], W[3, 1], z,
                         W[1, 2], W[2, 2], W[3, 2], z,
                         W[1, 3], W[2, 3], W[3, 3], z,
                         ρ[1], ρ[2], ρ[3], z)
end

# Coefficients A = sinθ/θ, B = (1-cosθ)/θ², C = (θ-sinθ)/θ³ as functions of θ²,
# with Taylor expansions near 0 so the derivative is well defined there.
@inline function _rodrigues_coeffs(θ2)
    if θ2 < 1e-6
        A = 1 - θ2 / 6 + θ2^2 / 120
        B = one(θ2) / 2 - θ2 / 24 + θ2^2 / 720
        C = one(θ2) / 6 - θ2 / 120 + θ2^2 / 5040
    else
        θ = sqrt(θ2)
        s, c = sincos(θ)
        A = s / θ
        B = (1 - c) / θ2
        C = (θ - s) / (θ2 * θ)
    end
    return A, B, C
end

"""
    exp_so3(φ) -> SMatrix{3,3}

Rodrigues' formula `R = I + A φ^ + B (φ^)²`.
"""
function exp_so3(φ::AbstractVector)
    φs = SVector{3}(φ[1], φ[2], φ[3])
    W = hat3(φs)
    A, B, _ = _rodrigues_coeffs(dot(φs, φs))
    return one(SMat3{eltype(W)}) + A * W + B * (W * W)
end

"""
    left_jacobian_so3(φ) -> SMatrix{3,3}

`V(φ) = I + B φ^ + C (φ^)²`, the matrix mapping ρ to the translation of `exp_se3`.
"""
function left_jacobian_so3(φ::AbstractVector)
    φs = SVector{3}(φ[1], φ[2], φ[3])
    W = hat3(φs)
    _, B, C = _rodrigues_coeffs(dot(φs, φs))
    return one(SMat3{eltype(W)}) + B * W + C * (W * W)
end

"""
    homogeneous(R, t) -> SMatrix{4,4}

Pack a rotation and a translation into a homogeneous transform.
"""
@inline function homogeneous(R::AbstractMatrix, t::AbstractVector)
    T = promote_type(eltype(R), eltype(t))
    z, o = zero(T), one(T)
    return SMatrix{4, 4, T}(R[1, 1], R[2, 1], R[3, 1], z,
                            R[1, 2], R[2, 2], R[3, 2], z,
                            R[1, 3], R[2, 3], R[3, 3], z,
                            t[1], t[2], t[3], o)
end

"The 3×3 rotation block of a homogeneous transform."
@inline rotation_part(T::AbstractMatrix) = SMatrix{3, 3}(T[1, 1], T[2, 1], T[3, 1], T[1, 2], T[2, 2], T[3, 2], T[1, 3], T[2, 3], T[3, 3])
"The translation of a homogeneous transform."
@inline translation_part(T::AbstractMatrix) = SVector(T[1, 4], T[2, 4], T[3, 4])

"""
    exp_se3(ξ) -> SMatrix{4,4}

Exponential map 𝔰𝔢(3) → SE(3) for `ξ = [ρ; φ]`, via Rodrigues' formula
(no matrix `exp`). Zygote- and ForwardDiff-friendly, finite gradients at `ξ = 0`.
"""
function exp_se3(ξ::AbstractVector)
    ρ = SVector(ξ[1], ξ[2], ξ[3])
    φ = SVector(ξ[4], ξ[5], ξ[6])
    W = hat3(φ)
    A, B, C = _rodrigues_coeffs(dot(φ, φ))
    I3 = one(SMat3{eltype(W)})
    W2 = W * W
    R = I3 + A * W + B * W2
    V = I3 + B * W + C * W2
    return homogeneous(R, V * ρ)
end

"""
    log_so3(R) -> SVector{3}

Logarithm SO(3) → 𝔰𝔬(3) (rotation vector), accurate near 0 and near π.
"""
function log_so3(R::AbstractMatrix)
    tr = R[1, 1] + R[2, 2] + R[3, 3]
    c = clamp((tr - 1) / 2, -one(tr), one(tr))
    w = vee3(R)                       # = sinθ · axis
    if c > 1 - 1e-8                   # θ ≈ 0: R ≈ I + φ^ (dot, not norm: AD-safe at 0)
        return w * (1 + dot(w, w) / 6)
    end
    s = norm(w)
    if false
    elseif c < -1 + 1e-6              # θ ≈ π: use the symmetric part
        θ = atan(s, c)
        S = (R + R') / 2
        # axis from the column of (S + I) with largest diagonal entry
        d = SVector(S[1, 1], S[2, 2], S[3, 3])
        k = argmax(d)
        v = SVector(S[1, k], S[2, k], S[3, k]) + SVector(k == 1, k == 2, k == 3)
        axis = v / norm(v)
        # fix the sign so the axis agrees with the (tiny) antisymmetric part
        axis = dot(axis, w) < 0 ? -axis : axis
        return θ * axis
    else
        θ = atan(s, c)
        return w * (θ / s)
    end
end

"""
    log_se3(T) -> SVector{6}

Logarithm SE(3) → 𝔰𝔢(3), returning `ξ = [ρ; φ]` with `exp_se3(ξ) ≈ T`.
"""
function log_se3(T::AbstractMatrix)
    R = rotation_part(T); t = translation_part(T)
    φ = log_so3(R)
    ρ = left_jacobian_so3(φ) \ t
    return vcat(ρ, φ)
end

"""
    inv_se3(T) -> SMatrix{4,4}

Closed-form inverse `[Rᵀ  -Rᵀt; 0 1]`.
"""
@inline function inv_se3(T::AbstractMatrix)
    R = rotation_part(T); t = translation_part(T)
    Rt = R'
    return homogeneous(Rt, -(Rt * t))
end

"""
    transform_point(T, p) -> SVector{3}

Apply the homogeneous transform `T` to the 3-D point `p`.
"""
@inline transform_point(T::AbstractMatrix, p::AbstractVector) =
    rotation_part(T) * SVector(p[1], p[2], p[3]) + translation_part(T)

"""
    retract(T, δ) = T * exp_se3(δ)

Right-⊕ on SE(3): a local update that stays on the manifold.
"""
retract(T::AbstractMatrix, δ::AbstractVector) = T * exp_se3(δ)

"""
    se3_minus(T1, T2) = log_se3(inv(T2) * T1)

Right-⊖: the twist δ with `T2 ⊕ δ = T1`.
"""
se3_minus(T1::AbstractMatrix, T2::AbstractMatrix) = log_se3(inv_se3(T2) * T1)

"""
    rotation_angle_error(T1, T2) -> radians

Geodesic angle between the rotation parts.
"""
rotation_angle_error(T1::AbstractMatrix, T2::AbstractMatrix) =
    norm(log_so3(rotation_part(T1)' * rotation_part(T2)))

"""
    translation_error(T1, T2) -> metres

Euclidean distance between the translation parts.
"""
translation_error(T1::AbstractMatrix, T2::AbstractMatrix) =
    norm(translation_part(T1) - translation_part(T2))

"""
    is_se3(T; atol=1e-9) -> Bool

Whether `T` is a valid rigid transform (orthonormal rotation with det +1,
bottom row `[0 0 0 1]`).
"""
function is_se3(T::AbstractMatrix; atol=1e-9)
    size(T) == (4, 4) || return false
    R = rotation_part(T)
    isapprox(R' * R, one(SMat3{Float64}); atol) && isapprox(det(R), 1; atol) &&
        isapprox(SVector(T[4, 1], T[4, 2], T[4, 3], T[4, 4]), SVector(0, 0, 0, 1); atol)
end
