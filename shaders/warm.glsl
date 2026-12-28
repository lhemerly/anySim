// Optional temporal contact cache, indexed by topology pair and world.
// Match nearby witnesses with compatible normals one-to-one, so a clipped
// patch may reorder its vertices without duplicating old impulses.
const bool WARM=CACHE_STRIDE!=0u;
uint cacheIndex(uint worker) {
    return (COMPACT ? LOADS : SENSORS+LINKS)+(worker-uint(model[5].x))*CACHE_STRIDE;
}
void clearContacts(uint w,uint base) {
    for (uint k=0u;k<CACHE_STRIDE;++k) data[slot(w,base+k)]=vec4(0);
}

void warmPatch(inout Motion v,PairMass mass,Patch points,uint a,uint b,uvec2 bodies,
               uint base,uint w,float dt,inout Cache acc) {
    vec4 old=data[slot(w,base)];
    vec3 n=points.axis;
    if (old.w==0.0 || dot(old.xyz,n)<0.95) return;
    float radiusA=model[linkStart(bodies.x)+4u].w;
    float radiusB=model[linkStart(bodies.y)+4u].w;
    float radius=radiusA>0.0 ? min(radiusA,radiusB) : radiusB;
    float threshold=max(0.002,0.20*radius);
    float mu=sqrt(velocity[a].w*velocity[b].w);
    vec3 t=tangent(n), u=cross(n,t);
    uint used=0u;
    float least=1e30;
    vec3 net=vec3(0);
    for (uint j=0u;j<points.count;++j) {
        vec3 point=points.witness[j].xyz;
        float best=threshold*threshold;
        uint index=MAX_POINTS;
        float scale=0.0;
        for (uint k=0u;k<uint(old.w);++k) {
            if ((used&(1u<<k))!=0u) continue;
            vec4 prior=data[slot(w,base+1u+2u*k)];
            float distance=squared(point-prior.xyz);
            if (distance<best && dt>0.5*prior.w && dt<2.0*prior.w) {
                best=distance;
                index=k;
                scale=dt/prior.w;
            }
        }
        if (index>=MAX_POINTS) continue;
        used|=1u<<index;
        vec3 previous=data[slot(w,base+2u+2u*index)].xyz*(model[5].z*scale);
        float normal=max(0.0,dot(n,previous));
        vec2 friction=vec2(dot(t,previous),dot(u,previous));
        friction*=min(1.0,mu*normal*inversesqrt(max(1e-30,dot(friction,friction))));
        acc.lambda[j]=vec3(normal,friction);
        least=min(least,normal);
        vec3 impulse=normal*n+friction.x*t+friction.y*u;
        applyPair(v,mass,point-centre[a].xyz,point-centre[b].xyz,impulse);
        net+=impulse;
    }
    if (uint(bitCount(used))==points.count) acc.minNormal=least;
    if (mass.a>0.0) reaction[a].xyz-=net;
    if (mass.b>0.0) reaction[b].xyz+=net;
}

void cachePatch(Patch points,uint base,uint w,float dt,Cache acc) {
    if (points.count==0u) {
        data[slot(w,base)]=vec4(0);
        return;
    }
    vec3 n=points.axis,t=tangent(n),u=cross(n,t);
    data[slot(w,base)]=vec4(n,float(points.count));
    for (uint j=0u;j<points.count;++j) {
        vec3 lambda=acc.lambda[j];
        vec3 impulse=n*lambda.x+t*lambda.y+u*lambda.z;
        data[slot(w,base+1u+2u*j)]=vec4(points.witness[j].xyz,dt);
        data[slot(w,base+2u+2u*j)]=vec4(impulse,0);
    }
}
