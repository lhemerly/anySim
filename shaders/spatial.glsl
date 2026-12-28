// Shared scratch for a group of independent rigid worlds. The transposed
// index is body * REPLICAS + worldWithinGroup. Static links are never written
// by a constraint worker. All floating-point writes have a unique owner.
const uint BODY_SLOTS=LINKS*REPLICAS+1u;
shared vec4 centre[BODY_SLOTS]; // w = inverse mass
shared vec4 attitude[BODY_SLOTS];
shared vec4 velocity[BODY_SLOTS]; // w = friction
shared vec4 omega[BODY_SLOTS]; // w = restitution
shared mat3 mobility[BODY_SLOTS];
shared vec4 reaction[BODY_SLOTS];
shared float driveValue[INPUTS*REPLICAS+1u];
shared uint contacts[REPLICAS];
shared uint invalid[REPLICAS];
shared vec4 feedback[REPLICAS];

#include "geometry.glsl"
mat3 hat(vec3 a) { return mat3(cross(a,EX),cross(a,EY),cross(a,EZ)); }
mat3 worldTensor(vec4 q,vec3 diagonal) {
    mat3 r=basis(q);
    return mat3(diagonal.x*r[0],diagonal.y*r[1],diagonal.z*r[2])*transpose(r);
}
vec3 tensorProduct(vec4 q,vec3 diagonal,vec3 v) {
    return turn(q,diagonal*turn(inverseQ(q),v));
}
vec4 rotateOver(vec4 q,vec3 angularVelocity,float h) {
    vec3 halfStep=0.5*h*angularVelocity;
    float a=length(halfStep);
    vec4 dq = a<0.0001 ? vec4(halfStep,1) : vec4(halfStep*(sin(a)/a),cos(a));
    return normalize(compose(dq,q));
}

vec4 orientationAt(vec4 q,vec3 w,vec3 invI,vec3 momentum,float h) {
    vec4 mid=rotateOver(q,w,0.5*h);
    vec3 midRate=tensorProduct(mid,invI,momentum);
    return rotateOver(q,midRate,h);
}

// Integrate the Euler top at constant post-impulse world angular momentum.
// A midpoint orientation predicts the rate used in the exponential map.
void drift(uint id,vec3 invI,float h) {
    vec4 q=attitude[id];
    vec3 w=omega[id].xyz;
    centre[id].xyz+=h*velocity[id].xyz;
    if (invI.x==invI.y && invI.x==invI.z) {
        attitude[id]=rotateOver(q,w,h);
        return;
    }
    vec3 angularMomentum=tensorProduct(q,1.0/invI,w);
    vec4 next=orientationAt(q,w,invI,angularMomentum,h);
    attitude[id]=next;
    omega[id].xyz=tensorProduct(next,invI,angularMomentum);
}

void kick(uint id,uint column,uint body,vec4 domain,vec3 force,vec3 torque,float dt) {
    uint first=linkStart(body);
    vec4 q=attitude[id];
    vec4 settings=model[first+6u];
    uint begin=uint(settings.z);
    uint end=begin+uint(settings.w);
    for (uint d=begin; d<end; ++d) {
        uint k=driveStart(d);
        vec4 f=model[k], t=model[k+1u], point=model[k+2u];
        float command=domain.w*(point.w+driveValue[uint(f.w)*REPLICAS+column]);
        vec3 a=t.w!=0.0 ? turn(q,f.xyz) : f.xyz;
        vec3 b=t.w!=0.0 ? turn(q,t.xyz) : t.xyz;
        force+=command*a;
        torque+=command*(b+cross(turn(q,point.xyz),a));
    }
    mat3 invI=worldTensor(q,model[first+5u].xyz/domain.y);
    mobility[id]=invI;
    vec3 acc=domain.x*model[0].xyz+centre[id].w*force;
    if (SPLIT_DRIFT!=0u) {
        vec2 damping=exp(-0.5*dt*settings.xy);
        velocity[id].xyz=(velocity[id].xyz*damping.x+dt*acc)*damping.x;
        omega[id].xyz=(omega[id].xyz*damping.y+dt*(invI*torque))*damping.y;
    } else {
        velocity[id].xyz=(velocity[id].xyz+dt*acc)/(1.0+dt*settings.x);
        omega[id].xyz=(omega[id].xyz+dt*(invI*torque))/(1.0+dt*settings.y);
    }
}
