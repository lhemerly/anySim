// Compile-time extension points for custom rigid environments. A function
// can run in any lane of its world. Read state only, without barriers.
// Call actionAt and contactForce only during scoring, after dynamics.
struct World { uint column; vec3 goal; };
struct Outcome { float reward; bool terminal; bool success; };

uint bodyIndex(World w,uint link) { return link*REPLICAS+w.column; }
vec3 positionOf(World w,uint link) { return centre[bodyIndex(w,link)].xyz; }
vec4 rotationOf(World w,uint link) { return attitude[bodyIndex(w,link)]; }
vec3 velocityOf(World w,uint link) { return velocity[bodyIndex(w,link)].xyz; }
vec3 spinOf(World w,uint link) { return omega[bodyIndex(w,link)].xyz; }
vec3 contactForce(World w,uint link) { return reaction[bodyIndex(w,link)].xyz/model[0].w; }
float actionAt(World w,uint index) { return driveValue[index*REPLICAS+w.column]; }

float stateFeature(World w,uint channel) {
    if (channel>=13u*LINKS) return w.goal[channel-13u*LINKS];
    uint id=bodyIndex(w,channel/13u);
    uint j=channel%13u;
    if (j<3u) return centre[id][j];
    if (j<7u) return attitude[id][j-3u];
    if (j<10u) return velocity[id][j-7u];
    return omega[id][j-10u];
}

#ifdef ANYSIM_ENV
#include "task.glsl"
#else
float feature(World w,uint channel) { return stateFeature(w,channel); }

Outcome objective(World w,uint elapsed,float cost) {
    uint id=bodyIndex(w,uint(model[3].w));
    vec3 x=centre[id].xyz, v=velocity[id].xyz;
    float up=turn(attitude[id],EZ).z;
    float reward=0.0;
    bool success=false;
    bool done=SYSTEM!=0u && x.z<model[3].y;
    if (SYSTEM==1u) {
        float distance=length(x-w.goal);
        success=model[2].w>0.0 && distance<=model[2].w;
        reward=-distance+(success ? 5.0 : 0.0);
        done=done||success;
    } else if (SYSTEM==2u) {
        reward=v.x+0.3*up-0.08*abs(v.y);
        done=done||up<0.1;
    } else if (SYSTEM==3u) {
        reward=up-0.01*squared(omega[id].xyz);
        done=done||up<0.0;
    }
    if (SYSTEM!=0u) reward-=model[3].x*cost;
    return Outcome(reward,done,success);
}
#endif
