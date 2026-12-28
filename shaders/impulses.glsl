// Projected Gauss-Seidel over color classes. Only the current pair worker
// writes its dynamic endpoints. No floating-point atomics or global reductions.
struct Motion { vec3 va; vec3 wa; vec3 vb; vec3 wb; };
struct PairMass { float a; float b; mat3 ia; mat3 ib; };
struct Cache {
    vec4 targets;
    vec3 lambda[MAX_POINTS];  // accumulated normal and two tangent impulses
    vec3 normalK[MAX_POINTS]; // normal inverse and normal/tangent coupling
    vec4 tangentK[MAX_POINTS];// symmetric inverse tangent block and scalar step
    vec3 patchCenter;
    float centerMass, centerTarget, minNormal;
    float motor;
    float limit;
};

Motion loadMotion(uint a,uint b) {
    return Motion(velocity[a].xyz,omega[a].xyz,velocity[b].xyz,omega[b].xyz);
}
void storeMotion(Motion v, PairMass m, uint a, uint b) {
    if (m.a>0) { velocity[a].xyz=v.va; omega[a].xyz=v.wa; }
    if (m.b>0) { velocity[b].xyz=v.vb; omega[b].xyz=v.wb; }
}
vec3 relative(Motion v,vec3 r,vec3 s) {
    return v.vb-v.va+cross(v.wb,s)-cross(v.wa,r);
}
mat3 response(PairMass m,vec3 r,vec3 s) {
    mat3 a=hat(r), b=hat(s);
    return mat3(m.a+m.b)-a*m.ia*a-b*m.ib*b;
}
void applyPair(inout Motion v,PairMass m,vec3 r,vec3 s,vec3 j) {
    v.va-=j*m.a;
    v.vb+=j*m.b;
    v.wa-=m.ia*cross(r,j);
    v.wb+=m.ib*cross(s,j);
}
void applyAngular(inout Motion v,PairMass m,vec3 j) {
    v.wa-=m.ia*j;
    v.wb+=m.ib*j;
}
void preparePatch(Patch points,PairMass mass,uint a,uint b,float h,inout Cache acc) {
    Motion v=loadMotion(a,b);
    float bounce=max(omega[a].w,omega[b].w);
    vec3 n=points.axis, t=tangent(n), u=cross(n,t);
    vec3 sum=vec3(0);
    float targetSum=0.0;
    for (uint j=0u;j<points.count;++j) {
        vec4 p=points.witness[j];
        vec3 ra=p.xyz-centre[a].xyz, rb=p.xyz-centre[b].xyz;
        mat3 k=response(mass,ra,rb);
        vec3 kn=k*n, kt=k*t;
        float x=dot(t,kt), y=dot(u,kt), z=dot(u,k*u);
        acc.normalK[j]=vec3(1.0/max(dot(n,kn),1e-20),dot(t,kn),dot(u,kn));
        acc.tangentK[j]=vec4(vec3(z,-y,x)/max(x*z-y*y,1e-30),2.0/max(x+z,1e-20));
        vec3 approach=relative(v,ra,rb);
        float rate=dot(approach,points.axis);
        float recover=min(model[3].z,model[1].z*max(0.0,-p.w-model[1].x)/h);
        // A separated pair may approach until the remaining gap closes.
        float target=p.w>0.0 ? -p.w/h : recover;
        if (bounce>0.0 && rate < -model[1].w && p.w<=-rate*h) target=max(target,-bounce*rate);
        acc.targets[j]=target;
        acc.lambda[j]=vec3(0);
        sum+=p.xyz;
        targetSum+=target;
    }
    if (MAX_POINTS>1u && points.count>1u) {
        acc.patchCenter=sum/float(points.count);
        acc.centerTarget=targetSum/float(points.count);
        mat3 k=response(mass,acc.patchCenter-centre[a].xyz,acc.patchCenter-centre[b].xyz);
        acc.centerMass=1.0/max(dot(n,k*n),1e-20);
        acc.minNormal=0.0;
    }
}

void solvePatch(inout Motion v,PairMass mass,Patch points,uint a,uint b,inout Cache acc) {
    vec3 n=points.axis, t=tangent(n), u=cross(n,t);
    float mu=sqrt(velocity[a].w*velocity[b].w);
    vec3 net=vec3(0);
    // Solve the common normal mode of a face patch first. Equal load at
    // every point acts at its centroid, eliminating the spurious torque
    // of processing a flat supporting face one corner at a time.
    float share=0.0;
    if (MAX_POINTS>1u && points.count>1u) {
        vec3 ra=acc.patchCenter-centre[a].xyz,rb=acc.patchCenter-centre[b].xyz;
        float rate=dot(n,relative(v,ra,rb));
        share=max(-acc.minNormal,(acc.centerTarget-rate)*acc.centerMass/float(points.count));
        net=n*(share*float(points.count));
        applyPair(v,mass,ra,rb,net);
    }
    float least=1e30;
    for (uint j=0u;j<points.count;++j) {
        vec3 p=points.witness[j].xyz;
        vec3 ra=p-centre[a].xyz, rb=p-centre[b].xyz;
        vec3 speed=relative(v,ra,rb);
        vec3 prev=acc.lambda[j];
        prev.x+=share;
        vec3 kn=acc.normalK[j];
        vec4 kt=acc.tangentK[j];
        float next=max(0.0,prev.x+(acc.targets[j]-dot(speed,n))*kn.x);
        float dn=next-prev.x;
        // Solve the coupled block for sticking. When it exceeds the disk
        // use an isotropic projected step. Projecting a preconditioned
        // vector would rotate the sliding force away from -slip, even at
        // convergence. 2/trace(K) is the optimal constant step for 2D SPD K.
        vec2 residual=vec2(dot(speed,t),dot(speed,u))+dn*kn.yz;
        vec2 trial=prev.yz-mat2(kt.xy,kt.yz)*residual;
        float radius=mu*next;
        vec2 slip=prev.yz-kt.w*residual;
        vec2 friction=dot(trial,trial)<=radius*radius ? trial :
            slip*min(1.0,radius*inversesqrt(max(dot(slip,slip),1e-30)));
        vec2 df=friction-prev.yz;
        vec3 impulse=dn*n+df.x*t+df.y*u;
        acc.lambda[j]=vec3(next,friction);
        least=min(least,next);
        applyPair(v,mass,ra,rb,impulse);
        net+=impulse;
    }
    acc.minNormal=least;
    if (mass.a>0) reaction[a].xyz-=net;
    if (mass.b>0) reaction[b].xyz+=net;
}

// Joint geometry and the block effective masses are invariant during a
// velocity solve. Prepare them once per substep, in the owning edge lane.
struct JointRow {
    vec3 r, s;
    vec3 linearTarget, angularTarget;
    mat3 linear, angular;
    vec3 axis;
    vec4 drive;     // lower, upper, speed target, max impulse
    float effective;
    float mode;
};

// Invert a positive-definite two-dimensional block without a singular
// three-dimensional inversion. The result maps a world velocity residual
// directly to an impulse in the constrained plane.
mat3 planeInverse(mat3 k,vec3 x,vec3 y) {
    vec3 kx=k*x;
    float a=dot(x,kx), b=dot(y,kx), c=dot(y,k*y);
    float inv=1.0/max(a*c-b*b,1e-30);
    return outerProduct(inv*(c*x-b*y),x)+outerProduct(inv*(a*y-b*x),y);
}

void prepareJoint(out JointRow row,PairMass mass,uint a,uint b,uint index,uint type,
                  float h,float actuator,uint column) {
    uint k=jointStart(index);
    vec4 u=model[k], t=model[k+1u];
    vec4 qa=attitude[a], qb=attitude[b];
    vec3 r=turn(qa,u.xyz), s=turn(qb,t.xyz);
    vec3 diff=centre[b].xyz+s-centre[a].xyz-r;
    float beta=model[5].w/h;
    float recover=model[3].z;
    row.r=r; row.s=s;
    if ((VARIANTS & (1u<<18u))!=0u && type==2u) {
        vec3 line=safeUnit(diff,EX);
        row.linearTarget=line*clamp(beta*(u.w-length(diff)),-recover,recover);
        float k=dot(line,response(mass,r,s)*line);
        row.linear=outerProduct(line,line)/max(k,1e-20);
        return;
    }
    vec4 axisInfo=model[k+2u];
    vec3 axis=turn(qa,axisInfo.xyz);
    vec3 e=tangent(axis), f=cross(axis,e);
    bool slider=(VARIANTS & (1u<<21u))!=0u && type==5u;
    bool hinge=(VARIANTS & (1u<<19u))!=0u && type==3u;
    float position=dot(axis,diff);
    if (slider) {
        r+=axis*position;
        row.r=r;
        diff-=axis*position;
    }
    mat3 linear=response(mass,r,s);
    row.linearTarget=limitVector(-beta*diff,recover);
    row.linear=slider ? planeInverse(linear,e,f) : inverse(linear);
    if (type==1u) return;

    mat3 angular=mass.ia+mass.ib;
    vec4 errorQ=compose(qb,inverseQ(compose(qa,model[k+3u])));
    errorQ*=side(errorQ.w);
    if (hinge) {
        vec3 axisB=turn(errorQ,axis);
        vec3 error=cross(axis,axisB);
        if (dot(axis,axisB)<0) error=safeUnit(error,e)*(PI-asin(min(1.0,length(error))));
        row.angularTarget=-beta*error;
        row.angular=planeInverse(angular,e,f);
        position=2.0*atan(dot(errorQ.xyz,axis),max(1e-12,errorQ.w));
    } else {
        row.angularTarget=-2.0*beta*errorQ.xyz;
        row.angular=inverse(angular);
    }
    if (!hinge && !slider) return;

    vec4 limits=model[k+4u];
    float bound=model[k+5u].x*actuator*h;
    float control=0.0;
    if (t.w>0.0 && INPUTS>0u) control=driveValue[uint(axisInfo.w)*REPLICAS+column];
    float setpoint=clamp(control>=0.0 ? control*limits.y : -control*limits.x,limits.x,limits.y);
    float goal=t.w==2.0 ? control*limits.w : clamp((setpoint-position)*limits.z,-limits.w,limits.w);
    float lo=limits.x-position, hi=limits.y-position;
    row.axis=axis;
    row.mode=t.w;
    row.effective=max(1e-20,dot(axis,(slider ? linear : angular)*axis));
    row.drive=vec4(lo*(lo>0 ? model[1].z : 1.0)/h, hi*(hi<0 ? model[1].z : 1.0)/h,
                   t.w==1.0 ? bound*control : goal,bound);
}

float driveImpulse(JointRow row,float rate,inout Cache acc) {
    float delta=0.0;
    if (row.mode>0.0) {
        float request=row.mode==1.0 ? row.drive.z : acc.motor+(row.drive.z-rate)/row.effective;
        float next=clamp(request,-row.drive.w,row.drive.w);
        delta=next-acc.motor;
        acc.motor=next;
        rate+=row.effective*delta;
    }
    // Remove the previous impulse before projection so stops release immediately.
    float freeRate=rate-row.effective*acc.limit;
    float stop=(clamp(freeRate,row.drive.x,row.drive.y)-freeRate)/row.effective;
    delta+=stop-acc.limit;
    acc.limit=stop;
    return delta;
}

void solveJoint(inout Motion v,PairMass m,JointRow row,uint type,inout Cache acc) {
    vec3 residual=row.linearTarget-relative(v,row.r,row.s);
    applyPair(v,m,row.r,row.s,row.linear*residual);
    if (type<=2u) return;
    if ((VARIANTS & (1u<<21u))!=0u && type==5u) {
        float rate=dot(row.axis,relative(v,row.r,row.s));
        applyPair(v,m,row.r,row.s,driveImpulse(row,rate,acc)*row.axis);
    }
    applyAngular(v,m,row.angular*(row.angularTarget-(v.wb-v.wa)));
    if ((VARIANTS & (1u<<19u))!=0u && type==3u) {
        float rate=dot(row.axis,v.wb-v.wa);
        applyAngular(v,m,driveImpulse(row,rate,acc)*row.axis);
    }
}
