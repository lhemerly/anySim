// Stateless sample per (base seed, world, episode, control tick, channel).
// This avoids global RNG state and any race between independent resets.
uint scramble(uint v) {
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v>>28u)+4u)) ^ v) * 277803737u;
    return (v>>22u) ^ v;
}
