// Each possible interacting pair owns exactly one patch. No append buffers,
// global counters or variable contact capacities can couple two worlds.
const uint MAX_POINTS=(VARIANTS & (8u|32768u))!=0u ? 4u :
                      (VARIANTS & (4u|1024u|2048u))!=0u ? 2u : 1u;
struct Patch {
    vec3 axis;         // A towards B
    uint count;
    vec4 witness[MAX_POINTS];   // midpoint.xyz, signed surface separation
};

void appendPoint(inout Patch p,vec3 world,float gap,float margin) {
    if (gap>margin || p.count>=MAX_POINTS) return;
    p.witness[p.count++]=vec4(world,gap);
}

// Closest points on segments a + s*u and b + t*v with s,t in [-1,1].
void segmentPair(vec3 a,vec3 u,vec3 b,vec3 v,out vec3 pa,out vec3 pb) {
    vec3 d=b-a;
    float aa=squared(u), bb=squared(v), ab=dot(u,v);
    float au=dot(d,u), bv=dot(d,v);
    float det=aa*bb-ab*ab;
    float s=det>1e-6*aa*bb ? clamp((bb*au-ab*bv)/det,-1.0,1.0) : 0.0;
    float t=clamp((s*ab-bv)/max(1e-24,bb),-1.0,1.0);
    s=clamp((au+t*ab)/max(1e-24,aa),-1.0,1.0);
    pa=a+u*s;
    pb=b+v*t;
}

#include "boxes.glsl"

void groundSample(inout Patch p,vec3 plane,vec3 x,float radius,float margin) {
    float gap=dot(x-plane,p.axis)-radius;
    appendPoint(p,x-(radius+0.5*gap)*p.axis,gap,margin);
}
void ground(inout Patch p,vec3 point,vec4 q,vec3 b,vec4 qb,vec3 dimensions,uint type,float margin) {
    p.axis=turn(q,EZ);
    if ((VARIANTS&2u)!=0u && type==1u) groundSample(p,point,b,dimensions.x,margin);
    if ((VARIANTS&4u)!=0u && type==2u) {
        vec3 direction=turn(qb,EZ)*dimensions.y;
        groundSample(p,point,b+direction,dimensions.x,margin);
        groundSample(p,point,b-direction,dimensions.x,margin);
    }
    if ((VARIANTS&8u)!=0u && type==3u) {
        mat3 r=basis(qb);
        vec3 n=transpose(r)*p.axis;
        float lowest=dot(b-point,p.axis)-dot(abs(n),dimensions);
        if (lowest>margin) return;
        // Test the four vertices on the supporting face.
        int k=largest(abs(n)), i=(k+1)%3, j=(k+2)%3;
        vec3 x=b-r[k]*(side(n[k])*dimensions[k]);
        vec3 u=r[i]*dimensions[i], v=r[j]*dimensions[j];
        groundSample(p,point,x-u-v,0,margin);
        groundSample(p,point,x+u-v,0,margin);
        groundSample(p,point,x+u+v,0,margin);
        groundSample(p,point,x-u+v,0,margin);
    }
}
void roundPair(inout Patch p,vec3 a,float ra,vec3 b,float rb,vec3 fallback,float margin) {
    vec3 d=b-a;
    float lengthAB=length(d);
    float gap=lengthAB-ra-rb;
    if (gap>margin) return;
    p.axis=lengthAB>1e-8 ? d/lengthAB : fallback;
    appendPoint(p,a+p.axis*(ra+0.5*gap),gap,margin);
}
void capsulePair(inout Patch p,vec3 a,vec4 qa,vec2 sa,vec3 b,vec4 qb,vec2 sb,float margin) {
    vec3 u=turn(qa,EZ), v=turn(qb,EZ);
    if (abs(dot(u,v))>0.999999) {
        float projected=dot(b-a,u);
        float lo=max(-sa.y,projected-sb.y), hi=min(sa.y,projected+sb.y);
        if (hi>lo+1e-5) {
            vec3 start=b-u*projected;
            roundPair(p,a+lo*u,sa.x,start+lo*u,sb.x,tangent(u),margin);
            roundPair(p,a+hi*u,sa.x,start+hi*u,sb.x,tangent(u),margin);
            return;
        }
    }
    vec3 pa,pb;
    segmentPair(a,sa.y*u,b,sb.y*v,pa,pb);
    roundPair(p,pa,sa.x,pb,sb.x,safeUnit(cross(u,v),tangent(u)),margin);
}

// Squared distance from the center line to an AABB is convex. Its derivative
// is piecewise linear. At most six slab crossings split the parameter domain.
float nearestTime(vec3 x,vec3 u,vec3 boxSize) {
    vec3 tMin, tMax;
    for (int j=0;j<3;++j) {
        tMin[j]=abs(u[j])>1e-10 ? (-boxSize[j]-x[j])/u[j] : -2.0;
        tMax[j]=abs(u[j])>1e-10 ? (boxSize[j]-x[j])/u[j] : -2.0;
    }
    float a=-1.0, where=-1.0, best=3.4e38;
    for (int k=0;k<=6;++k) {
        float b=1.0;
        for (int j=0;j<3;++j) {
            if (tMin[j]>a) b=min(b,tMin[j]);
            if (tMax[j]>a) b=min(b,tMax[j]);
        }
        vec3 mid=x+0.5*(a+b)*u;
        vec3 slope=mix(vec3(0),u,greaterThan(abs(mid),boxSize));
        float t=clamp(dot(clamp(mid,-boxSize,boxSize)-x,slope)/max(1e-24,squared(slope)),a,b);
        vec3 q=x+t*u;
        float score=squared(q-clamp(q,-boxSize,boxSize));
        if (score<best) { where=t; best=score; }
        if (b==1.0 || best==0.0) break;
        a=b;
    }
    return where;
}

void roundOnBox(inout Patch p,vec3 a,vec3 segment,float radius,vec3 b,mat3 r,vec3 halfSize,float margin) {
    vec3 x=transpose(r)*(a-b), u=transpose(r)*segment;
    vec3 excess=abs(x)-halfSize-abs(u);
    if (any(greaterThan(excess,vec3(radius+margin)))) return;
    bool capsule=squared(u)>0;
    vec3 spine=capsule ? x+nearestTime(x,u,halfSize)*u : x;
    vec3 delta=clamp(spine,-halfSize,halfSize)-spine;
    float distance=length(delta);
    vec3 axis;
    if (distance>1e-7) {
        axis=delta/distance;
    } else {
        // A witness inside a box must escape through its nearest face.
        int k=largest(excess);
        axis=vec3(0); axis[k]=-side(x[k]);
        distance=excess[k];
        spine=x+side(dot(axis,u))*u;
    }
    p.axis=r*axis;
    float gap=distance-radius;
    if (gap>margin) return;
    if (capsule && abs(dot(axis,u))<1e-6) {
        int face=largest(abs(axis));
        if (abs(axis[face])>0.99999) {
            float lo=-1.0,hi=1.0;
            for (int j=0;j<3;++j) if (j!=face && abs(u[j])>1e-9) {
                float t=(-halfSize[j]-x[j])/u[j];
                float s=(halfSize[j]-x[j])/u[j];
                lo=max(lo,min(t,s)); hi=min(hi,max(t,s));
            }
            if (hi-lo>1e-5) {
                vec3 origin=b+r*(x+0.5*(distance+radius)*axis);
                appendPoint(p,origin+lo*segment,gap,margin);
                appendPoint(p,origin+hi*segment,gap,margin);
                return;
            }
        }
    }
    appendPoint(p,b+r*(spine+0.5*(distance+radius)*axis),gap,margin);
}

void collide(inout Patch p,uint i,uint j,uint bodyA,uint bodyB) {
    vec3 a=centre[i].xyz, b=centre[j].xyz;
    vec4 qa=attitude[i],qb=attitude[j];
    uint ka=linkStart(bodyA),kb=linkStart(bodyB);
    vec4 sa=model[ka+4u],sb=model[kb+4u];
    uint x=uint(model[ka+5u].w), y=uint(model[kb+5u].w);
    float margin=model[1].y;
    if (x==0u) {
        ground(p,a,qa,b,qb,sb.xyz,y,margin);
        return;
    }
    float range=sa.w+sb.w+margin;
    if (squared(b-a)>range*range) return;
    if ((VARIANTS&32u)!=0u && y==1u)
        roundPair(p,a,sa.x,b,sb.x,EX,margin);
    if ((VARIANTS&64u)!=0u && x==1u && y==2u) {
        vec3 u=turn(qb,EZ);
        vec3 q=b+clamp(dot(a-b,u),-sb.y,sb.y)*u;
        roundPair(p,a,sa.x,q,sb.x,tangent(u),margin);
    }
    if ((VARIANTS&1024u)!=0u && x==2u && y==2u)
        capsulePair(p,a,qa,sa.xy,b,qb,sb.xy,margin);
    if ((VARIANTS&2176u)!=0u && x<3u && y==3u)
        roundOnBox(p,a,x==1u ? vec3(0) : turn(qa,EZ)*sa.y,sa.x,b,basis(qb),sb.xyz,margin);
    if ((VARIANTS&32768u)!=0u && x==3u)
        boxes(p,a,basis(qa),sa.xyz,b,basis(qb),sb.xyz,margin);
}
