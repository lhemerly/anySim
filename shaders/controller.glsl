// Interface for optional pre-physics compute controllers. Define
// void control(uint world, Episode episode) in the including .comp file.
// One invocation owns every action and memory channel of its world.
#include "worlds.glsl"

float observation(uint w,uint channel) { return io[slot(w,channel)]; }
void action(uint w,uint channel,float value) {
    io[run.actions+slot(w,channel)]=clamp(value,-1.0,1.0);
}
uint channelCount() { return run.option1; }
float recalled(uint w,uint channel) { return io[run.option0+slot(w,channel)]; }
void remember(uint w,uint channel,float value) { io[run.option0+slot(w,channel)]=value; }

void control(uint w,Episode episode);
void main() {
    uint w=groupNumber()*REPLICAS+gl_LocalInvocationIndex;
    if (w>=run.n) return;
    if (!autoplay() && ended(data[slot(w,REWARD)])) return;
    control(w,readEpisode(w));
}
