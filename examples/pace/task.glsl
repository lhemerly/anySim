// The walker learns to follow a requested forward speed. In the original
// scene goal.x is zero. Set noise.target in the scene for different commands.
#include "gait.glsl"

float desiredSpeed(World w) { return clamp(0.8+w.goal.x,0.3,1.1); }

// Invariant to absolute position. Keep the two state variables of each
// hinge and express the chassis signals in its local coordinate frame.
float feature(World w,uint c) {
    vec4 local=inverseQ(rotationOf(w,1u));
    if (c<3u) return turn(local,EZ)[c];
    if (c<6u) return turn(local,velocityOf(w,1u))[c-3u];
    if (c<9u) return turn(local,spinOf(w,1u))[c-6u];
    if (c==9u) return desiredSpeed(w);
    uint joint=(c-10u)/2u;
    uint b=2u+joint;
    uint a=(joint&1u)==0u ? 1u : b-1u;
    vec4 qa=rotationOf(w,a);
    if ((c&1u)==1u) return dot(spinOf(w,b)-spinOf(w,a),turn(qa,EY));
    vec4 q=compose(inverseQ(qa),rotationOf(w,b));
    return 2.0*atan(side(q.w)*q.y,max(abs(q.w),1e-12));
}

// Called independently per action before the first substep.
float controller(World w,uint elapsed,uint channel) {
    return strideCommand(channel,elapsed,rotationOf(w,1u),positionOf(w,1u).y,spinOf(w,1u).z,desiredSpeed(w));
}

// Called once per world after the last substep. Time limits, numerical
// fault handling, final observations and reset are managed by the simulator.
Outcome objective(World w,uint elapsed,float effort) {
    vec3 v=velocityOf(w,1u);
    float up=turn(rotationOf(w,1u),EZ).z;
    float err=v.x-desiredSpeed(w);
    float score=exp(-4.0*(err*err+v.y*v.y))+0.2*up-0.005*effort;
    bool fallen=positionOf(w,1u).z<0.22 || up<0.5;
    bool tracking=!fallen && abs(err)<0.15 && abs(v.y)<0.15;
    return Outcome(score,fallen,tracking);
}
