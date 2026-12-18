// Offline conversion on Apple Silicon. Build with -framework Accelerate -fblocks.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <cmath>
#include <algorithm>

// For H=U U^T (upper triangular U), minimize ||(Q-W) U|| column by
// column. The caller has normalized U to unit diagonal and W to step units.
// Use matrix products between tiles and independent row solves within a tile.
extern "C" void feedback(float *w, const float *u, int m, int n, float *q) {
    constexpr int tile = 128;
    for (int b=0; b<n; b+=tile) {
        int end = std::min(n, b+tile);
        dispatch_apply((m+31)/32, DISPATCH_APPLY_AUTO, ^(size_t batch) {
            for (int i=int(batch)*32; i<std::min(m, int(batch+1)*32); ++i) {
                float *r = w+i*n;
                for (int j=b; j<end; ++j) {
                    float code = std::clamp(std::nearbyint(r[j]), -127.f, 127.f);
                    q[i*n+j] = code;
                    float e = w[m*n+i*n+j]-code;
                    for (int k=j+1; k<end; ++k) r[k] += e*u[j*n+k];
                }
            }
        });
        // The residual for off-diagonal blocks must use the original W.
        // Caller supplies an untouched copy immediately after W.
        if (end<n) {
            for (int i=0; i<m; ++i)
                for (int j=b; j<end; ++j) w[i*n+j]=w[m*n+i*n+j]-q[i*n+j];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        m,n-end,end-b,1.f,w+b,n,u+b*n+end,n,1.f,w+end,n);
        }
    }
}

extern "C" int reverse_chol(float *h, int n) {
    int info = 0;
    // Row-major lower triangular storage is column-major upper.
    char ul = 'U';
    spotrf_(&ul, &n, h, &n, &info);
    return info;
}
