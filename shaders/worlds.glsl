// Storage layout is shared by simulation, inference and optimization.
// Neighboring invocations on a given feature touch consecutive worlds.
layout(local_size_x_id=0) in;
layout(constant_id=1) const uint REPLICAS = 1u;
layout(constant_id=2) const uint SYSTEM = 0u;
layout(constant_id=3) const uint LINKS = 0u;
layout(constant_id=4) const uint PAIRS = 0u;
layout(constant_id=5) const uint PHASES = 0u;
layout(constant_id=6) const uint VARIANTS = 0u;
layout(constant_id=7) const uint OUTPUTS = 4u;
layout(constant_id=8) const uint INPUTS = 1u;
layout(constant_id=9) const uint CCD_EVENTS = 0u;
layout(constant_id=10) const uint CACHE_STRIDE = 0u;
layout(constant_id=11) const uint SPLIT_DRIFT = 0u;
layout(constant_id=12) const uint HIDDEN = 0u;
layout(constant_id=13) const uint REDUCED_STORAGE = 0u;
const bool COMPACT=REDUCED_STORAGE!=0u;

layout(std430,binding=0) readonly buffer Topology { vec4 model[]; };
layout(std430,binding=1) buffer Physics { vec4 data[]; };
layout(std430,binding=2) buffer Channels { float io[]; };
layout(std430,binding=3) buffer Trajectory { float history[]; };

layout(push_constant) uniform Parameters {
    uint n, operation, duration, first;
    uint seed, flags, limit, substeps;
    uint iterations, policies, actions, mask;
    uint weights, scores, option0, option1;
#ifdef CAMERA
    vec4 eye, gaze, right, up;
#endif
} run;

const uint INITIALIZE=0u, RESEED=1u, NEW_EPISODE=2u, REFRESH=3u;
const uint CONSTANT=4u, PLAYBACK=5u, EXPLORE=6u, POLICY=7u;
const uint POSES = LINKS==0u ? 1u : 4u*LINKS;
const uint SESSION=POSES, GOAL=POSES+1u, DOMAIN=POSES+2u;
const uint REWARD=POSES+3u, METRICS=POSES+4u, SUMS=POSES+5u;
const uint LOADS=POSES+6u, SENSORS=LOADS+2u*LINKS;
const uint WIDTH=2u*OUTPUTS+INPUTS+8u;
const float PI=3.141592653589793;
const float TAU=2.0*PI;

uint groupNumber() { return gl_WorkGroupID.x + gl_WorkGroupID.y*gl_NumWorkGroups.x; }
uint slot(uint w, uint s) { return s*run.n+w; }
bool autoplay() { return (run.flags&1u)!=0u; }
bool recording() { return (run.flags&2u)!=0u; }
bool subset(uint w) { return run.operation==INITIALIZE || io[run.mask+w]!=0.0; }
// Sticky until a user-initiated reset of this world. A later successful
// dispatch or automatic episode restart must not hide numerical faults.
void noteFailure(uint w,vec4 totals) {
    if (run.operation<REFRESH) io[run.mask+run.n+w]=0.0;
    else if (totals.w>0.0) io[run.mask+run.n+w]=1.0;
}
bool failed(vec4 v) { return any(isinf(v)) || any(isnan(v)); }
bool ended(vec4 r) { return r.y!=0.0 || r.z!=0.0; }

#include "random.glsl"
float sampleNoise(uint key, uint channel) {
    return float(scramble(key + 0x9e3779b9u * channel) >> 8u) * (1.0/8388608.0) - 1.0;
}
vec3 noise3(uint k, uint stream) {
    return vec3(sampleNoise(k,stream),sampleNoise(k,stream+1u),sampleNoise(k,stream+2u));
}

struct Episode {
    uint stream;
    uint serial;
    uint elapsed;
    float score;
};
Episode readEpisode(uint w) {
    vec4 v=data[slot(w,SESSION)];
    uvec3 u=floatBitsToUint(v.xyz);
    return Episode(u.x,u.y,u.z,v.w);
}
void storeEpisode(uint w, Episode e) {
    data[slot(w,SESSION)]=vec4(uintBitsToFloat(uvec3(e.stream,e.serial,e.elapsed)),e.score);
}
uint episodeSeed(Episode e) { return scramble(e.stream + 0x632be5abu*e.serial); }
void restart(uint w, inout Episode e) {
    if (run.operation<=RESEED) {
        uint id = (run.flags&4u)!=0u ? w%(run.n/run.policies) : w;
        e.stream=scramble(run.seed^scramble(id));
        e.serial=0u;
    } else {
        e.serial++;
    }
    e.elapsed=0u;
    e.score=0.0;
}
// Gravity, mass, friction, actuator strength. Drawn once per episode.
vec4 domainScale(uint k) {
    if (model[4].x==0.0) return vec4(1);
    return 1.0 + model[4].x * vec4(noise3(k,20u),sampleNoise(k,23u));
}
float externalAction(uint w, uint a, uint t, Episode e) {
    if (run.operation==EXPLORE) {
        uint k=scramble(episodeSeed(e)^run.seed) + e.elapsed*0x31415927u;
        return sampleNoise(k,a);
    }
    uint col = (run.operation==PLAYBACK ? t*INPUTS : 0u) + a;
    return clamp(io[run.actions+slot(w,col)],-1.0,1.0);
}
const uint INNER=HIDDEN*(OUTPUTS+1u);
const uint FAN_IN=HIDDEN==0u ? OUTPUTS : HIDDEN;
const uint PARAMS=INNER+INPUTS*(FAN_IN+1u);
uint network(uint w) { return run.weights + (w/(run.n/run.policies))*PARAMS; }
uint row(uint w,uint a) { return network(w)+INNER+a*(FAN_IN+1u); }
vec4 finish(inout Episode e, float reward, bool terminal) {
    e.elapsed++;
    e.score+=reward;
    bool timeout=run.limit>0u && e.elapsed>=run.limit;
    return vec4(reward,float(terminal),float(timeout),e.score);
}
uint baseIndex(uint w, uint t) { return t*WIDTH*run.n+w; }
void saveOutcomes(uint base, vec4 r, vec4 m) {
    for (uint j=0u;j<4u;++j) {
        history[base+(2u*OUTPUTS+INPUTS+j)*run.n]=r[j];
        history[base+(2u*OUTPUTS+INPUTS+4u+j)*run.n]=m[j];
    }
}
