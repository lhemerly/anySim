// Diagonal gait with yaw and lateral feedback. The same function is used
// by the standalone compute controller and by the fused pace environment.
float strideCommand(uint channel,uint elapsed,vec4 orientation,float y,float yawRate,float speed) {
    precise float time=float(elapsed)*model[0].w;
    precise float amplitude=smoothstep(0.1,0.55,time);
    vec4 q=orientation;
    precise float yaw=atan(2.0*(q.x*q.y+q.w*q.z),1.0-2.0*(q.y*q.y+q.z*q.z));
    precise float steer=clamp(3.0*yaw+0.8*y+0.03*yawRate,-0.25,0.25);
    uint i=channel/2u;
    precise float phase=TAU*time*2.65+((i==0u || i==3u) ? PI : 0.0);
    precise float knee=-1.1*amplitude*max(0.0,cos(phase));
    if ((channel&1u)!=0u) { precise float result=knee/1.2; return result; }
    precise float stride=(0.275*speed)*(1.0+((i&1u)==1u ? steer : -steer));
    precise float hip=-0.5*knee-stride*amplitude*sin(phase);
    precise float result=hip/0.85;
    return result;
}
