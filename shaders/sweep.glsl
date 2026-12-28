// Optional continuous contacts. Each edge proposes an
// impact time. Positive floats sort like unsigned integers, so one shared
// atomicMin per hit is enough and all reductions stay local to a world.
shared uint impact[REPLICAS];
#include "rotational.glsl"

float movingBoxes(vec3 d,vec3 v,mat3 a,mat3 b,vec3 ha,vec3 hb,float horizon) {
    float enter=0.0, leave=horizon;
    bool near=true;
    for (int i=0;i<15;++i) {
        vec3 axis;
        if (i<3) axis=a[i];
        else if (i<6) axis=b[i-3];
        else {
            axis=cross(a[(i-6)/3],b[(i-6)%3]);
            if (squared(axis)<1e-10) continue;
            axis=normalize(axis);
        }
        float extent=supportRadius(a,ha,axis)+supportRadius(b,hb,axis);
        float start=dot(d,axis), rate=dot(v,axis);
        near=near && abs(start)<=extent+model[1].y;
        if (abs(rate)<1e-12) {
            if (abs(start)>extent) return horizon;
        } else {
            float x=(-extent-start)/rate, y=(extent-start)/rate;
            enter=max(enter,min(x,y));
            leave=min(leave,max(x,y));
            if (leave<enter) return horizon;
        }
    }
    return near ? horizon : enter;
}

// Conservative advancement of the closest features. The supporting plane
// at the current witnesses bounds how soon translating convex shapes meet.
float movingRounded(vec3 d,vec3 v,vec3 spineA,vec3 spineB,mat3 rot,vec3 ext,
                    float radius,bool boxShape,float horizon) {
    float time=0.0;
    for (int i=0;i<16;++i) {
        vec3 offset=d+time*v;
        vec3 nearest;
        if (boxShape) {
            vec3 x=transpose(rot)*(-offset);
            vec3 u=transpose(rot)*spineA;
            vec3 q=x;
            if (squared(u)>0.0) q+=u*nearestTime(x,u,ext);
            nearest=rot*(clamp(q,-ext,ext)-q);
        } else {
            vec3 a,b;
            segmentPair(vec3(0),spineA,offset,spineB,a,b);
            nearest=b-a;
        }
        float lengthAB=length(nearest);
        float distance=lengthAB-radius;
        if (i==0 && distance<=model[1].y) return horizon;
        if (distance<=0.0) return time;
        float speed=-dot(nearest,v)/lengthAB;
        if (speed<=0.0) return horizon;
        time+=distance/speed;
        if (time>=horizon) return horizon;
        if (distance<=max(radius*1e-6,1e-7)) return time;
    }
    return horizon;
}

float sweptTime(uint i,uint j,uvec2 pair,float horizon) {
    vec3 d=centre[j].xyz-centre[i].xyz;
    vec3 v=velocity[j].xyz-velocity[i].xyz;
    float speed2=squared(v);
    uint a=linkStart(pair.x), b=linkStart(pair.y);
    vec4 sa=model[a+4u], sb=model[b+4u];
    uint x=uint(model[a+5u].w), y=uint(model[b+5u].w);
    vec4 qa=attitude[i], qb=attitude[j];
    float radius=sa.w+sb.w;
    if (x!=0u) {
        float closest=clamp(-dot(d,v)/max(speed2,1e-20),0.0,horizon);
        if (squared(d+closest*v)>radius*radius) return horizon;
    }
    if (y>=2u && ((x>=2u && squared(omega[i].xyz)>1e-16) || squared(omega[j].xyz)>1e-16)) {
        SpinPath pathA=trajectory(i,x,sa,model[a+5u].xyz);
        SpinPath pathB=trajectory(j,y,sb,model[b+5u].xyz);
        return spinningTime(d,v,x,y,sa.xyz,sb.xyz,pathA,pathB,horizon);
    }
    if (speed2<1e-20) return horizon;
    if (x==0u) {
        vec3 normal=turn(qa,EZ);
        float speed=-dot(normal,v);
        if (speed<=0.0) return horizon;
        float support=sb.x;
        if (y==2u) support+=sb.y*abs(dot(normal,turn(qb,EZ)));
        if (y==3u) support=supportRadius(basis(qb),sb.xyz,normal);
        float gap=dot(d,normal)-support;
        return gap<=model[1].y ? horizon : min(horizon,gap/speed);
    }
    if (x==1u && y==1u) {
        float t=-dot(d,v);
        if (t<=0.0 || length(d)<=radius+model[1].y) return horizon;
        // Use the perpendicular distance to avoid subtracting two large
        // nearly equal squared distances in the quadratic discriminant.
        float perp=squared(d+(t/speed2)*v);
        return max(0.0,t/speed2-sqrt(max(0.0,radius*radius-perp)/speed2));
    }
    if ((VARIANTS&32768u)!=0u && x==3u)
        return movingBoxes(d,v,basis(qa),basis(qb),sa.xyz,sb.xyz,horizon);
    if ((VARIANTS&(64u|128u|1024u|2048u))!=0u) {
        vec3 spineA=x==2u ? turn(qa,EZ)*sa.y : vec3(0);
        vec3 spineB=y==2u ? turn(qb,EZ)*sb.y : vec3(0);
        return movingRounded(d,v,spineA,spineB,basis(qb),sb.xyz,sa.x+(y==3u ? 0.0 : sb.x),y==3u,horizon);
    }
    return horizon;
}

float firstImpact(uint column,bool lead,bool pair,uint a,uint b,uvec2 bodies,float horizon,float h) {
    if (lead) impact[column]=floatBitsToUint(horizon);
    barrier();
    if (pair) {
        float t=sweptTime(a,b,bodies,horizon);
        if (t<horizon) {
            // Step just inside the surface to absorb roundoff at impact.
            atomicMin(impact[column],floatBitsToUint(t+1e-6*h));
        }
    }
    barrier();
    float dt=uintBitsToFloat(impact[column]);
    barrier();
    return dt;
}
