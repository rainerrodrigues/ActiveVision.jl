# Non-mutating, differentiable forward kinematics on top of RigidBodyDynamics.jl.
#
# RigidBodyDynamics computes kinematics by mutating a `MechanismState`. Zygote
# cannot trace through that, so `forward_kinematics` is a pure function from the
# caller's point of view (the mutation happens on a private, locked cache) and
# gets its reverse-mode rule from `ChainRulesCore.rrule` below.

"""
    KinematicChain(mechanism, base, tip; tip_frame=default_frame(tip), jacobian=:analytic)

A differentiable kinematic chain from body `base` to body `tip` (bodies or body
names) of a RigidBodyDynamics `Mechanism`. `tip_frame` may be any frame fixed to
`tip` (e.g. one added with `add_frame!`).

`jacobian` picks how the reverse-mode rule gets ∂T/∂q:

* `:analytic`    — RigidBodyDynamics' geometric Jacobian, `∂T/∂qᵢ = ξ̂ᵢ T`.
  Exact and cheapest. Requires every joint to be `Revolute`, `Prismatic` or
  `Fixed` (so that q̇ = v); otherwise the chain falls back to `:forwarddiff`.
* `:forwarddiff` — forward-mode AD through RigidBodyDynamics. Works for any
  joint type; for the < 15 joints of a neck or an arm it is sub-millisecond.
"""
struct KinematicChain{M, F}
    mechanism::Mechanism{M}
    base::RigidBody{M}
    tip::RigidBody{M}
    base_frame::CartesianFrame3D
    tip_frame::CartesianFrame3D
    path::F
    cache::StateCache
    jacobian::Symbol
    lock::ReentrantLock
end

function KinematicChain(mechanism::Mechanism, base, tip;
                        tip_frame=nothing, jacobian::Symbol=:analytic)
    jacobian in (:analytic, :forwarddiff) ||
        throw(ArgumentError("jacobian must be :analytic or :forwarddiff, got :$jacobian"))
    b = base isa RigidBody ? base : findbody(mechanism, String(base))
    t = tip isa RigidBody ? tip : findbody(mechanism, String(tip))
    tf = tip_frame === nothing ? default_frame(t) : tip_frame
    body_fixed_frame_to_body(mechanism, tf) == t ||
        throw(ArgumentError("tip_frame must be attached to body $(t)"))
    if jacobian === :analytic && !all(_qdot_is_v, tree_joints(mechanism))
        @warn "Mechanism has joints with q̇ ≠ v; using ForwardDiff for the FK pullback"
        jacobian = :forwarddiff
    end
    p = RigidBodyDynamics.path(mechanism, b, t)
    return KinematicChain(mechanism, b, t, default_frame(b), tf, p,
                          StateCache(mechanism), jacobian, ReentrantLock())
end

_qdot_is_v(j::Joint) = joint_type(j) isa Union{Revolute, Prismatic, Fixed}

"""
    KinematicChain(urdf_path, base_name, tip_name; kwargs...)

Load a URDF and build the chain between two links.
"""
KinematicChain(urdf::AbstractString, base, tip; floating::Bool=false, kwargs...) =
    KinematicChain(parse_urdf(urdf; floating), base, tip; kwargs...)

"Number of configuration coordinates (joint angles) of the chain."
num_dofs(chain::KinematicChain) = num_positions(chain.mechanism)

Base.show(io::IO, c::KinematicChain) =
    print(io, "KinematicChain(", c.base, " → ", c.tip, ", ", num_dofs(c), " dofs, :", c.jacobian, ")")

"""
    forward_kinematics(chain, q) -> SMatrix{4,4}

Homogeneous transform `T_base^tip(q)` mapping tip-frame coordinates to base-frame
coordinates. Pure from the caller's perspective, safe to call from several
tasks, and differentiable with Zygote (custom `rrule`) and ForwardDiff.
"""
function forward_kinematics(chain::KinematicChain, q::AbstractVector)
    length(q) == num_dofs(chain) ||
        throw(DimensionMismatch("q has length $(length(q)), chain has $(num_dofs(chain)) dofs"))
    lock(chain.lock) do
        state = chain.cache[eltype(q)]
        set_configuration!(state, q)
        return relative_transform(state, chain.tip_frame, chain.base_frame).mat
    end
end

"""
    fk_jacobian(chain, q) -> Matrix (16 × n)

Jacobian of `vec(forward_kinematics(chain, q))` with respect to `q`, computed
with the method chosen when the chain was built.
"""
fk_jacobian(chain::KinematicChain, q::AbstractVector) =
    chain.jacobian === :analytic ? fk_jacobian_analytic(chain, q) : fk_jacobian_forwarddiff(chain, q)

fk_jacobian_forwarddiff(chain::KinematicChain, q::AbstractVector) =
    ForwardDiff.jacobian(q_ -> vec(forward_kinematics(chain, q_)), collect(float.(q)))

"""
    fk_jacobian_analytic(chain, q) -> Matrix (16 × n)

`∂T/∂qᵢ = (W⁻¹ ξ̂ᵢ W) T`, with `ξᵢ` the i-th column of RigidBodyDynamics'
geometric Jacobian of tip relative to base (expressed in the root frame) and
`W` the base-to-root transform.
"""
function fk_jacobian_analytic(chain::KinematicChain, q::AbstractVector)
    qf = float.(q)
    lock(chain.lock) do
        state = chain.cache[eltype(qf)]
        set_configuration!(state, qf)
        J = geometric_jacobian(state, chain.path)
        W = relative_transform(state, chain.base_frame, root_frame(chain.mechanism)).mat
        T = relative_transform(state, chain.tip_frame, chain.base_frame).mat
        Winv = inv_se3(W)
        n = num_velocities(chain.mechanism)
        out = Matrix{eltype(T)}(undef, 16, n)
        for i in 1:n
            ξ = SVector(J.linear[1, i], J.linear[2, i], J.linear[3, i],
                        J.angular[1, i], J.angular[2, i], J.angular[3, i])
            out[:, i] = vec(Winv * hat_se3(ξ) * W * T)
        end
        return out
    end
end

function ChainRulesCore.rrule(::typeof(forward_kinematics), chain::KinematicChain, q::AbstractVector)
    T = forward_kinematics(chain, q)
    J = fk_jacobian(chain, q)
    project_q = ProjectTo(q)
    function forward_kinematics_pullback(ΔT)
        Δ = unthunk(ΔT)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent()
        Δq = J' * vec(collect(Δ))
        return NoTangent(), NoTangent(), project_q(Δq)
    end
    return T, forward_kinematics_pullback
end

# ---------------------------------------------------------------------------
# Joint limits

"""
    JointLimits(lower, upper, vmax)
    JointLimits(chain)

Position (rad or m) and velocity limits for every configuration coordinate.
The chain constructor reads RigidBodyDynamics' `position_bounds` /
`velocity_bounds` (set from URDF `<limit>` tags or by hand).
"""
struct JointLimits
    lower::Vector{Float64}
    upper::Vector{Float64}
    vmax::Vector{Float64}
    function JointLimits(lower, upper, vmax)
        length(lower) == length(upper) == length(vmax) || throw(DimensionMismatch("limit vectors differ in length"))
        all(lower .<= upper) || throw(ArgumentError("lower limits must not exceed upper limits"))
        all(vmax .> 0) || throw(ArgumentError("velocity limits must be positive"))
        new(collect(Float64, lower), collect(Float64, upper), collect(Float64, vmax))
    end
end

function JointLimits(chain::KinematicChain)
    lo, hi, vm = Float64[], Float64[], Float64[]
    for j in tree_joints(chain.mechanism)
        num_positions(j) == num_velocities(j) ||
            throw(ArgumentError("JointLimits(chain) needs q̇ = v joints; build JointLimits by hand"))
        for (pb, vb) in zip(position_bounds(j), velocity_bounds(j))
            push!(lo, RigidBodyDynamics.lower(pb)); push!(hi, RigidBodyDynamics.upper(pb))
            push!(vm, max(abs(RigidBodyDynamics.lower(vb)), abs(RigidBodyDynamics.upper(vb))))
        end
    end
    return JointLimits(lo, hi, vm)
end

Base.length(l::JointLimits) = length(l.lower)

"Whether `q` lies inside the position limits (with tolerance `atol`)."
within_limits(l::JointLimits, q; atol=0.0) = all(l.lower .- atol .<= q .<= l.upper .+ atol)

# ---------------------------------------------------------------------------
# Ready-made mechanisms

_link_inertia(frame) = SpatialInertia(frame; moment_about_com=SMatrix{3, 3}(0.002I), com=zero(SVector{3}), mass=0.3)

"""
    pan_tilt_head(; neck_offset, tilt_offset, pan_limits, tilt_limits, vmax) -> KinematicChain

A humanoid pan–tilt head: `world → pan (revolute z) → tilt (revolute y) → head`.
Head frame convention: x forward, y left, z up. Useful for examples and tests;
real robots should use [`KinematicChain`](@ref) on their URDF.
"""
function pan_tilt_head(; neck_offset=SVector(0.0, 0.0, 0.45), tilt_offset=SVector(0.02, 0.0, 0.06),
                       pan_limits=(-2.0, 2.0), tilt_limits=(-0.8, 0.8), vmax=3.0, jacobian=:analytic)
    world = RigidBody{Float64}("world")
    mech = Mechanism(world; gravity=SVector(0.0, 0.0, -9.81))
    Bounds = RigidBodyDynamics.Bounds{Float64}
    pan = Joint("pan", Revolute(SVector(0.0, 0.0, 1.0));
                position_bounds=[Bounds(pan_limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
    neck = RigidBody("neck", _link_inertia(frame_after(pan)))
    attach!(mech, world, neck, pan; joint_pose=Transform3D(frame_before(pan), default_frame(world), neck_offset))
    tilt = Joint("tilt", Revolute(SVector(0.0, 1.0, 0.0));
                 position_bounds=[Bounds(tilt_limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
    head = RigidBody("head", _link_inertia(frame_after(tilt)))
    attach!(mech, neck, head, tilt; joint_pose=Transform3D(frame_before(tilt), default_frame(neck), tilt_offset))
    return KinematicChain(mech, world, head; jacobian)
end

"""
    serial_chain(axes, offsets; vmax=3.0) -> KinematicChain

A serial chain of revolute joints, `axes[i]` about which joint i turns and
`offsets[i]` the translation from the parent link to joint i. Handy for
humanoid neck/torso chains of arbitrary length.
"""
function serial_chain(axes::AbstractVector, offsets::AbstractVector; limits=(-π, π), vmax=3.0, jacobian=:analytic)
    length(axes) == length(offsets) || throw(DimensionMismatch("axes and offsets differ in length"))
    world = RigidBody{Float64}("world")
    mech = Mechanism(world; gravity=SVector(0.0, 0.0, -9.81))
    Bounds = RigidBodyDynamics.Bounds{Float64}
    parent = world
    for (i, (ax, off)) in enumerate(zip(axes, offsets))
        j = Joint("joint$i", Revolute(normalize(SVector{3, Float64}(ax)));
                  position_bounds=[Bounds(limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
        body = RigidBody("link$i", _link_inertia(frame_after(j)))
        attach!(mech, parent, body, j; joint_pose=Transform3D(frame_before(j), default_frame(parent), SVector{3, Float64}(off)))
        parent = body
    end
    return KinematicChain(mech, world, parent; jacobian)
end
