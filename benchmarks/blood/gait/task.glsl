// Eight independent PD servos evaluated at 60 Hz, before physics.
// All hinges are about the parent's local Y. Relative angular rates
// use the same axis expressed in world space.
vec2 hingeState(World w,uint a) {
    uint child=2u+a;
    uint parent=(a&1u)==0u ? 1u : child-1u;
    vec4 q=rotationOf(w,parent);
    vec4 rel=compose(inverseQ(q),rotationOf(w,child));
    rel*=side(rel.w);
    float theta=2.0*atan(rel.y,rel.w);
    float speed=dot(spinOf(w,child)-spinOf(w,parent),turn(q,EY));
    return vec2(theta,speed);
}
float feature(World w,uint channel) {
    return hingeState(w,channel%8u)[channel/8u];
}
float triangle(uint k) { return abs(float(k%32u)*0.125-2.0)-1.0; }
float controller(World w,uint elapsed,uint a) {
    uint leg=a/2u;
    uint phase=elapsed+((leg==0u || leg==3u) ? 16u : 0u);
    float ramp=min(float(elapsed)/32.0,1.0);
    float knee=-0.5*ramp*max(0.0,triangle(phase));
    float hip=-0.5*knee+0.125*ramp*triangle(phase+24u);
    vec2 state=hingeState(w,a);
    bool upper=(a&1u)==0u;
    float torque=(upper ? 24.0 : 14.0)*((upper ? hip : knee)-state.x)
                 -(upper ? 0.5625 : 0.15625)*state.y;
    return clamp(torque/8.0,-1.0,1.0);
}
Outcome objective(World w,uint elapsed,float effort) {
    vec3 p=positionOf(w,1u);
    float dh=p.z-0.56;
    float score=1.0-velocityOf(w,1u).x-dh*dh-p.y*p.y-0.001*effort;
    return Outcome(score,p.z<0.28,p.z>=0.28);
}
