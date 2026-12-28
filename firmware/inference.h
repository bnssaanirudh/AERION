#pragma once
#include <stdint.h>
#include <math.h>
#include "weights.h"

namespace aerion {
// Input follows the Python feature order. Only the base prefix is computed.
inline void encode(const float* features, int8_t* q) {
    float h[96];
    for (int j=0; j<96; ++j) {
        float s=param_b1[j];
        for (int i=0; i<258; ++i) {
            float f=(features[i]-param_mean[i])/param_std[i];
            s += fmaxf(-10.f, fminf(10.f,f))*param_w1[i*96+j];
        }
        h[j]=tanhf(s);
    }
    for (int j=0; j<8; ++j) {
        float s=param_b2[j];
        for (int i=0; i<96; ++i) s+=h[i]*param_w2[i*8+j];
        q[j]=static_cast<int8_t>(nearbyintf(tanhf(s)*127.f));
    }
}
inline int classify(const int8_t* q) {
    int best=0;
    float highest=-INFINITY;
    for (int j=0; j<6; ++j) {
        float s=param_b8[j];
        for (int i=0; i<8; ++i) s+=q[i]/127.f*param_w8[i*6+j];
        if (s>highest) {best=j; highest=s;}
    }
    return best;
}
}
