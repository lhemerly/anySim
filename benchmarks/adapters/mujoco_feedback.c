// Standalone benchmark client of the native MuJoCo C API.
// Only the competitor uses this file. No dependency or calls into anySim.
#include <math.h>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <stddef.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "This comparison uses double MuJoCo");

// One exclusive mjData per worker. Each worker evaluates an entire response
// trajectory in C, without interpreter callbacks or per-step synchronization.
int feedback(const mjModel *model, mjData **workers, int threads, int worlds, int steps,
             int substeps, const double *x0, const double *targets, double *last, double *returns,
             int probes, double *trace) {
    int failures = 0;
    const int gait = model->nq == 15 && model->nv == 14 && model->nu == 8;
    const int cart = model->nq == 2 && model->nv == 2 && model->nu == 1;
    const size_t stride = model->nq + model->nv;
    if ((!gait && !cart) || probes > worlds || threads < 1)
        return -1;
#pragma omp parallel for num_threads(threads) schedule(static)                                     \
    reduction(+ : failures) if (threads > 1)
    for (int i = 0; i < worlds; ++i) {
        mjData *d = workers[omp_get_thread_num()];
        mj_resetData(model, d);
        const double *in = x0 + stride * i;
        mju_copy(d->qpos, in, model->nq);
        mju_copy(d->qvel, in + model->nq, model->nv);
        double score = 0;
        int failed = 0;
        for (int t = 0; t < steps; ++t) {
            const double *q = d->qpos, *v = d->qvel;
            double effort = 0;
            if (gait) {
                for (int a = 0; a < 8; ++a) {
                    const double kp = a % 2 ? 14 : 24;
                    const double kd = a % 2 ? .15625 : .5625;
                    const double torque = kp * (targets[8 * t + a] - q[7 + a]) - kd * v[6 + a];
                    const double u = fmax(-1., fmin(1., torque / 8));
                    d->ctrl[a] = u;
                    effort += u * u;
                }
            } else {
                const double u = tanh(0.35 * q[0] + 4.6 * q[1] + 1.25 * v[0] + 2 * v[1]);
                d->ctrl[0] = u;
                effort = u * u;
            }
            for (int j = 0; j < substeps; ++j)
                mj_step(model, d);
            if (gait) {
                const double h = q[2] - .56;
                score += 1 - v[0] - h * h - q[1] * q[1] - .001 * effort;
                failed |= q[2] < .28;
            } else {
                score += 1 - (q[0] * q[0] + q[1] * q[1] + .01 * (v[0] * v[0] + v[1] * v[1]) +
                              .001 * effort);
                failed |= fabs(q[0]) > 2.4 || fabs(q[1]) > mjPI / 15;
            }
            if (i < probes)
                mju_copy(trace + model->nq * ((size_t)t * probes + i), q, model->nq);
        }
        for (int j = 0; j < mjNWARNING; ++j)
            failed |= d->warning[j].number != 0;
        failed |= !isfinite(score) || fabs(d->time - steps * substeps * model->opt.timestep) > 1e-8;
        failures += failed;
        returns[i] = score;
        mju_copy(last + stride * i, d->qpos, model->nq);
        mju_copy(last + stride * i + model->nq, d->qvel, model->nv);
    }
    return failures;
}
