// Closed-loop comparison. Both joints are simulated by the general 3D
// constraint solver, with feedback once per complete control interval.
vec4 feedbackState(World w) {
    vec4 q=rotationOf(w,2u);
    return vec4(positionOf(w,1u).x,2.0*atan(q.y,q.w),
                velocityOf(w,1u).x,spinOf(w,2u).y);
}
float feature(World w,uint c) { return feedbackState(w)[c]; }
float controller(World w,uint elapsed,uint a) {
    return tanh(dot(feedbackState(w),vec4(0.35,4.6,1.25,2.0)));
}
Outcome objective(World w,uint elapsed,float effort) {
    vec4 s=feedbackState(w);
    float cost=dot(s.xy,s.xy)+0.01*dot(s.zw,s.zw)+0.001*effort;
    bool fail=abs(s.x)>2.4 || abs(s.y)>PI/15.0;
    return Outcome(1.0-cost,fail,!fail);
}
