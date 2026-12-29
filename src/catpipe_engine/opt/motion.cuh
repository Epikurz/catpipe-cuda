#pragma once
// Coefficients for v_next = keep*v + gain*force, x_next = x + dt*v_next.
// Damping is dimensionless friction per step, with unit fictitious masses.
enum Method { FIRE, QUICKMIN, DAMPED, SD, LBFGS };
struct Motion {
    double dt, mix, keep, gain;
    int good;
};
__device__ Motion motion(int method, bool restart, double power, double vv, double ff,
                         double dt, double dt0, double dtmax, double damping,
                         double mix, int good) {
    if (method==DAMPED) {
        double denom=1.+.5*damping;
        return {dt0,.1,restart ? 0. : (1.-.5*damping)/denom,dt0/denom,0};
    }
    if (method==QUICKMIN || method==SD) {
        double proj=method==QUICKMIN && !restart && power>0. && ff>0. ? power/ff : 0.;
        return {dt0,.1,0.,dt0+proj,0};
    }
    if (restart || power<=0. || ff==0.) {
        dt=restart ? dt0 : dt*.5;
        return {dt,.1,0.,dt,0};
    }
    double keep=1.-mix, gain=mix*sqrt(vv/ff);
    if (++good>5) { dt=fmin(dt*1.1,dtmax); mix*=.99; }
    return {dt,mix,keep,gain+dt,good};
}
