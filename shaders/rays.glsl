// Primary and shadow rays share intersections and the exact same pose data.
// Distance is measured along a unit ray. Label zero belongs to the sky.
const float INF=1e8;
const float EPS=0.00008;
struct Ray { vec3 o, d; };
struct Hit { float t; vec3 n; uint id; vec3 color; };

void sphereHit(Ray ray,vec3 x,float r,uint id,vec3 color,inout Hit hit) {
    vec3 p=ray.o-x;
    float a=dot(p,ray.d);
    float discriminant=r*r-squared(p-a*ray.d);
    if (discriminant<0.0) return;
    float t=-a-sqrt(discriminant);
    if (t>EPS && t<hit.t) hit=Hit(t,normalize(p+t*ray.d),id,color);
}

void capsuleHit(Ray ray,vec3 a,vec3 b,float radius,uint id,vec3 color,inout Hit hit) {
    vec3 axis=b-a;
    float span=length(axis);
    if (span<1e-6) {
        sphereHit(ray,a,radius,id,color,hit);
        return;
    }
    axis/=span;
    vec3 x=ray.o-a;
    float slope=dot(ray.d,axis), along=dot(x,axis);
    vec3 d=ray.d-slope*axis, p=x-along*axis;
    float m=squared(d);
    if (m>1e-10) {
        float nearT=-dot(p,d)/m;
        float det=radius*radius-squared(p+nearT*d);
        if (det>=0.0) {
            float t=nearT-sqrt(det/m);
            float s=along+slope*t;
            if (t>EPS && t<hit.t && s>=0.0 && s<=span)
                hit=Hit(t,normalize(p+t*d),id,color);
        }
    }
    sphereHit(ray,a,radius,id,color,hit);
    sphereHit(ray,b,radius,id,color,hit);
}

void boxHit(Ray ray,vec3 o,vec4 q,vec3 extent,uint id,vec3 color,inout Hit hit) {
    vec3 x=turn(inverseQ(q),ray.o-o), d=turn(inverseQ(q),ray.d);
    vec3 inv=mix(vec3(-1),vec3(1),greaterThanEqual(d,vec3(0)))/max(abs(d),vec3(1e-15));
    vec3 t=-x*inv, span=extent*abs(inv);
    vec3 a=t-span,b=t+span;
    float before=max(a.x,max(a.y,a.z)), after=min(b.x,min(b.y,b.z));
    if (before>after || before<EPS || before>=hit.t) return;
    int index=a.x==before ? 0 : (a.y==before ? 1 : 2);
    vec3 n=vec3(0);
    n[index]=-side(d[index]);
    hit=Hit(before,turn(q,n),id,color);
}

void planeHit(Ray ray,vec3 x,vec3 normal,uint id,inout Hit hit) {
    float denom=dot(normal,ray.d);
    if (denom>=-1e-6) return;
    float t=dot(x-ray.o,normal)/denom;
    if (t>EPS && t<hit.t) hit=Hit(t,normal,id,vec3(-1));
}

vec3 paint(uint k) {
    switch (k%8u) {
        case 0u: return vec3(0.13,0.25,0.42);
        case 1u: return vec3(0.96,0.29,0.09);
        case 2u: return vec3(0.045,0.52,0.61);
        case 3u: return vec3(0.44,0.34,0.85);
        case 4u: return vec3(1.0,0.64,0.075);
        case 5u: return vec3(0.11,0.66,0.42);
        case 6u: return vec3(0.9,0.095,0.2);
        default: return vec3(0.20,0.38,0.9);
    }
}

void bodies(Ray ray,uint world,inout Hit hit) {
    for (uint i=0u;i<LINKS;++i) {
        uint start=linkStart(i);
        vec3 x=data[slot(world,4u*i)].xyz;
        vec4 q=data[slot(world,4u*i+1u)];
        vec3 size=model[start+4u].xyz;
        uint type=uint(model[start+5u].w);
        uint id=i+1u;
        vec3 color=model[start].w==0.0 ? vec3(0.07,0.105,0.17) : paint(i);
        if (type==0u) planeHit(ray,x,turn(q,EZ),id,hit);
        if (type==1u) sphereHit(ray,x,size.x,id,color,hit);
        if (type==2u) {
            vec3 along=turn(q,EZ)*size.y;
            capsuleHit(ray,x-along,x+along,size.x,id,color,hit);
        }
        if (type==3u) boxHit(ray,x,q,size,id,color,hit);
    }
}

void mechanisms(Ray ray,uint world,inout Hit hit) {
    vec2 q=data[world].xy;
    vec4 identity=vec4(0,0,0,1);
    vec3 joint=vec3(0.07,0.095,0.14);
    planeHit(ray,vec3(0),EZ,1u,hit);
    if (SYSTEM==4u) {
        vec3 p=vec3(q.x,0,0.32);
        vec3 tip=p+vec3(sin(q.y),0,cos(q.y));
        boxHit(ray,vec3(0,0,0.075),identity,vec3(2.6,0.095,0.065),2u,joint,hit);
        boxHit(ray,p-0.085*EZ,identity,vec3(0.23,0.135,0.095),3u,paint(2u),hit);
        capsuleHit(ray,p,tip,0.033,4u,paint(1u),hit);
        sphereHit(ray,p,0.058,5u,joint,hit);
        sphereHit(ray,tip,0.064,4u,paint(1u),hit);
    } else if (SYSTEM==5u) {
        vec3 p=1.2*EZ;
        vec3 tip=p+vec3(sin(q.x),0,cos(q.x));
        capsuleHit(ray,p,tip,0.048,2u,paint(2u),hit);
        sphereHit(ray,p,0.084,3u,joint,hit);
        sphereHit(ray,tip,0.12,4u,paint(1u),hit);
    } else {
        vec3 p=0.09*EZ;
        vec3 elbow=p+0.5*vec3(cos(q.x),sin(q.x),0);
        vec3 tip=elbow+0.5*vec3(cos(q.x+q.y),sin(q.x+q.y),0);
        capsuleHit(ray,p,elbow,0.048,2u,paint(2u),hit);
        capsuleHit(ray,elbow,tip,0.043,3u,paint(1u),hit);
        sphereHit(ray,p,0.073,4u,joint,hit);
        sphereHit(ray,elbow,0.06,5u,joint,hit);
    }
}

Hit castRay(Ray ray,uint world) {
    Hit hit=Hit(INF,vec3(0),0u,vec3(0));
    if (LINKS==0u) mechanisms(ray,world,hit);
    else bodies(ray,world,hit);
    if (run.policies!=0u && (SYSTEM==1u || SYSTEM==6u)) {
        vec3 goal=data[slot(world,GOAL)].xyz;
        if (SYSTEM==6u) goal.z=0.08;
        sphereHit(ray,goal,clamp(model[2].w,0.05,0.12),65535u,vec3(0.03,0.88,0.4),hit);
    }
    return hit;
}
