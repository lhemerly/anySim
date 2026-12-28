// Rotating sweeps evaluate separating planes at the same midpoint
// orientation used by drift(). A circumscribed ball bounds each
// changing support function, including at face/edge transitions.
struct SpinPath {
    vec4 q;
    vec3 w, invI, momentum;
    float speed;
};

SpinPath trajectory(uint index,uint type,vec4 shape,vec3 invI) {
    vec4 q=attitude[index];
    vec3 w=omega[index].xyz;
    if (type<2u || squared(w)<1e-16 || invI.x==0.0)
        return SpinPath(q,vec3(0),vec3(0),vec3(0),0.0);
    // Uniform domain mass scaling cancels in invI * angular momentum.
    vec3 localL=turn(inverseQ(q),w)/invI;
    vec3 momentum=turn(q,localL);
    float radius=type==2u ? shape.y : shape.w;
    // For inverse principal moments l in [lo,hi], l*l <= (hi+lo)l-hi*lo.
    // Contract with each squared component of L. Both L.L and 2E=L.w
    // are invariant. Adding the slack avoids catastrophic cancellation
    // for long bodies and is exact for any axisymmetric free top.
    float hi=max(invI.x,max(invI.y,invI.z)),lo=min(invI.x,min(invI.y,invI.z));
    float slack=dot((hi-invI)*(invI-lo),localL*localL);
    float speed=radius*sqrt(squared(w)+slack);
    return SpinPath(q,w,invI,momentum,speed);
}

vec4 poseAt(SpinPath p,float t) {
    return p.speed==0.0 || t==0.0 ? p.q : orientationAt(p.q,p.w,p.invI,p.momentum,t);
}

// A positive support gap lower-bounds distance along a unit axis.
// The xyz components point from A to B. The last value is the gap.
vec4 separation(vec3 d,uint x,uint y,vec4 qa,vec4 qb,vec3 sa,vec3 sb) {
    if (x==0u) {
        vec3 n=turn(qa,EZ);
        float r=y==2u ? sb.x+sb.y*abs(dot(n,turn(qb,EZ))) : supportRadius(basis(qb),sb,n);
        return vec4(n,dot(d,n)-r);
    }
    if ((VARIANTS&32768u)!=0u && x==3u) {
        mat3 a=basis(qa),b=basis(qb);
        vec4 best=vec4(0,0,1,-1e30);
        for (int i=0;i<15;++i) {
            vec3 axis;
            if (i<3) axis=a[i];
            else if (i<6) axis=b[i-3];
            else {
                axis=cross(a[(i-6)/3],b[(i-6)%3]);
                if (squared(axis)<1e-10) continue;
                axis=normalize(axis);
            }
            float z=dot(d,axis);
            float gap=abs(z)-supportRadius(a,sa,axis)-supportRadius(b,sb,axis);
            if (gap>best.w) best=vec4(side(z)*axis,gap);
        }
        return best;
    }
    vec3 spine=x==2u ? turn(qa,EZ)*sa.y : vec3(0);
    vec3 nearest;
    float radius=sa.x;
    if ((VARIANTS&2176u)!=0u && y==3u) {
        mat3 b=basis(qb);
        vec3 q=transpose(b)*(-d),u=transpose(b)*spine;
        if (x==2u) q+=nearestTime(q,u,sb)*u;
        nearest=b*(clamp(q,-sb,sb)-q);
    } else {
        vec3 p,q;
        segmentPair(vec3(0),spine,d,turn(qb,EZ)*sb.y,p,q);
        nearest=q-p;
        radius+=sb.x;
    }
    float len=length(nearest);
    return vec4(nearest/max(len,1e-20),len-radius);
}

float spinningTime(vec3 d,vec3 v,uint x,uint y,vec3 sa,vec3 sb,
                   SpinPath a,SpinPath b,float horizon) {
    float t=0.0;
    float margin=model[1].y;
    float tolerance=max(1e-7,min(1e-5,0.25*margin));
    for (int i=0;i<48;++i) {
        vec4 plane=separation(d+t*v,x,y,poseAt(a,t),poseAt(b,t),sa,sb);
        if (i==0 && plane.w<=margin) return horizon; // Discrete manifold is active.
        if (plane.w<=tolerance) return t;
        float rate=a.speed+b.speed-dot(v,plane.xyz);
        if (rate<=0.0) return horizon;
        t+=plane.w/rate;
        if (t>=horizon) return horizon;
    }
    // Split at the last safe position when convergence is slow so that
    // the remaining interval can be tested again after the next solve.
    return t;
}
