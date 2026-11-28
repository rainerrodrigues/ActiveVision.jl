# Verification

`test/verification.jl` combines three kinds of evidence:

1. **Interval proof of the safety filter.** [`safe_position`](@ref) and
   [`safe_step`](@ref) are written only with `min`/`max`, so IntervalArithmetic.jl
   can evaluate them over the *entire* input domain (every real command, every
   position inside the limits) with rigorous outward rounding. It proves:
   * the output never passes a hard stop;
   * the step never exceeds ``v_{max}\,dt``.

   The two forms are algebraically identical (clamp is translation invariant),
   which is checked in floating point to rounding. Non-finite commands are
   replaced before these functions run.
2. **Property-based closed-loop tests.** Randomised rollouts include noisy and
   corrupted targets, encoder spikes, and targets behind the head or out of
   reach. VeriJul.jl's functional coverage fails the test unless every
   interesting input region was actually exercised.
3. **Statistical calibration bounds.** The final errors stay within fixed
   bounds and inside 5σ of the reported covariance.
