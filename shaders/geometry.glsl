uint linkStart(uint b) { return 6u+7u*b; }
uint edgeStart(uint i) { return linkStart(LINKS)+i; }
uint jointStart(uint j) { return edgeStart(PAIRS)+6u*j; }
uint driveStart(uint d) { return jointStart(uint(model[5].x))+3u*d; }
const vec3 EX=vec3(1,0,0), EY=vec3(0,1,0), EZ=vec3(0,0,1);

float squared(vec3 v) { return dot(v,v); }
float side(float v) { return v<0.0 ? -1.0 : 1.0; }
vec3 safeUnit(vec3 v,vec3 fallback) {
    return squared(v)<1e-16 ? fallback : normalize(v);
}
vec3 tangent(vec3 n) {
    return normalize(cross(n,abs(n.z)<0.75 ? EZ : EX));
}
vec3 limitVector(vec3 v,float maximum) {
    return v*min(1.0,maximum*inversesqrt(max(squared(v),1e-24)));
}
vec4 inverseQ(vec4 q) { return vec4(-q.xyz,q.w); }
vec4 compose(vec4 p,vec4 q) {
    return vec4(p.w*q.xyz+q.w*p.xyz+cross(p.xyz,q.xyz),p.w*q.w-dot(p.xyz,q.xyz));
}
vec3 turn(vec4 q,vec3 v) {
    vec3 t=2.0*cross(q.xyz,v);
    return v+q.w*t+cross(q.xyz,t);
}
mat3 basis(vec4 q) { return mat3(turn(q,EX),turn(q,EY),turn(q,EZ)); }
