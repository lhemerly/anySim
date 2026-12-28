// Box-box narrow phase. All 15 candidate separating axes are considered.
// Face contacts clip the opposing quad to the reference rectangle. Edge
// contacts use the closest points on the two actual support edges.
float supportRadius(mat3 axes,vec3 halfSize,vec3 n) {
    return dot(halfSize,abs(transpose(axes)*n));
}
int largest(vec3 a) { return a.x>=a.y && a.x>=a.z ? 0 : (a.y>=a.z ? 1 : 2); }

void clipFace(inout Patch patchData,vec3 face,mat3 ref,vec3 extent,int axis,
              vec3 outward,vec3 other,mat3 opposing,vec3 halfSize,float margin) {
    vec3 dots=transpose(opposing)*outward;
    int k=largest(abs(dots));
    vec3 origin=other-side(dots[k])*halfSize[k]*opposing[k];
    vec3 dx=opposing[(k+1)%3]*halfSize[(k+1)%3];
    vec3 dy=opposing[(k+2)%3]*halfSize[(k+2)%3];
    // Local coordinates in the face plane, with Z the signed distance.
    int u=(axis+1)%3, v=(axis+2)%3;
    mat3 local=transpose(mat3(ref[u],ref[v],outward));
    vec3 plane=face+outward*extent[axis];
    vec3 a=local*(origin-plane), du=local*dx, dv=local*dy;
    vec3 polygon[8], nextPolygon[8];
    polygon[0]=a-du-dv; polygon[1]=a+du-dv;
    polygon[2]=a+du+dv; polygon[3]=a-du+dv;
    int lengthNow=4;
    for (int pass=0;pass<4;++pass) {
        int coord=pass/2;
        float edge=coord==0 ? extent[u] : extent[v];
        float signEdge=(pass&1)==0 ? 1.0 : -1.0;
        int size=0;
        vec3 prev=polygon[lengthNow-1];
        float p=signEdge*prev[coord]-edge;
        for (int j=0;j<lengthNow;++j) {
            vec3 current=polygon[j];
            float c=signEdge*current[coord]-edge;
            if (((p<0 && c>0)||(p>0 && c<0)) && size<8)
                nextPolygon[size++]=mix(prev,current,p/(p-c));
            if (c<=0 && size<8) nextPolygon[size++]=current;
            prev=current; p=c;
        }
        if (size==0) return;
        lengthNow=size;
        for (int j=0;j<size;++j) polygon[j]=nextPolygon[j];
    }
    int inside=0;
    for (int j=0;j<lengthNow;++j)
        if (polygon[j].z<=margin) nextPolygon[inside++]=polygon[j];

    // Prefer the deepest witness, then spread supports across the patch.
    uint taken=0u;
    for (int i=0; i<min(4,inside); ++i) {
        int index=i;
        if (inside>4) {
            float best=-3.4e38;
            for (int j=0;j<inside;++j) {
                if ((taken&(1u<<j))!=0u) continue;
                vec2 xy=nextPolygon[j].xy;
                float score=-nextPolygon[j].z;
                if (i>0) {
                    score=3.4e38;
                    for (int h=0;h<i;++h) {
                        vec2 diff=xy-polygon[h].xy;
                        score=min(score,dot(diff,diff));
                    }
                }
                if (score>best) { best=score; index=j; }
            }
        }
        taken|=1u<<index;
        vec3 p=nextPolygon[index];
        polygon[i]=p;
        vec3 world=plane+ref[u]*p.x+ref[v]*p.y+outward*(0.5*p.z);
        appendPoint(patchData,world,p.z,margin);
    }
}

vec3 edgeCenter(vec3 x,mat3 r,vec3 dims,int axis,vec3 toward) {
    vec3 s=transpose(r)*toward;
    for (int i=0;i<3;++i) if (i!=axis) x+=r[i]*(side(s[i])*dims[i]);
    return x;
}

void boxes(inout Patch hit,vec3 a,mat3 ar,vec3 ah,vec3 b,mat3 br,vec3 bh,float margin) {
    vec3 delta=b-a;
    int feature=-1;
    float sep=-3.4e38;
    for (int i=0;i<15;++i) {
        vec3 axis;
        if (i<3) axis=ar[i];
        else if (i<6) axis=br[i-3];
        else {
            axis=cross(ar[(i-6)/3],br[(i-6)%3]);
            if (squared(axis)<1e-10) continue;
            axis=normalize(axis);
        }
        float projected=dot(delta,axis);
        float gap=abs(projected)-supportRadius(ar,ah,axis)-supportRadius(br,bh,axis);
        if (gap>margin) return;
        // Prefer a face on numerical ties, important for resting stacks.
        if (gap>sep+(i<6 ? 0.0 : 0.00001)) {
            feature=i; sep=gap; hit.axis=side(projected)*axis;
        }
    }
    if (feature<0) return;
    if (feature<6) {
        if (feature<3) clipFace(hit,a,ar,ah,feature,hit.axis,b,br,bh,margin);
        else clipFace(hit,b,br,bh,feature-3,-hit.axis,a,ar,ah,margin);
    } else {
        int j=(feature-6)/3, k=(feature-6)%3;
        vec3 u=edgeCenter(a,ar,ah,j,hit.axis);
        vec3 v=edgeCenter(b,br,bh,k,-hit.axis);
        vec3 pa,pb;
        segmentPair(u,ah[j]*ar[j],v,bh[k]*br[k],pa,pb);
        appendPoint(hit,0.5*(pa+pb),sep,margin);
    }
}
