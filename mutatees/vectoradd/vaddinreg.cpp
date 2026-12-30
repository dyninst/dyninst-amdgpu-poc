// vaddinreg — a vectoradd whose kernel calls a NON-INLINED device function with
// 'inreg' arguments. HIP cannot ask for 'inreg' in source, so the Makefile builds the
// device code through LLVM IR and adds 'inreg' to the first four i32 parameters of
// mix() (definition and call); see the vaddinreg rule. With 'inreg', CC_AMDGPU_Func
// assigns them SGPRs from s0 up, so on gfx940/gfx950 the caller sets s0-s3 right
// before s_swappc_b64 (on gfx908/gfx90a, LLVM 20 from ROCm 7 does the same).
//
// Mutatee for experiments/inreg_call.sh: liveness must report s0-s3 live before the
// call, and the kernel must still compute C = A + B with a probe inserted there.
// mix() returns x + y * (a + b - c - d) with the host passing a + b - c - d == 1,
// so any clobbered argument register changes the result.

#include "hip/hip_runtime.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define HIP_CHECK(cmd) do {                                                  \
    hipError_t _e = (cmd);                                                    \
    if (_e != hipSuccess) {                                                   \
        fprintf(stderr, "HIP error %s (%d) at %s:%d -- %s\n",                 \
                hipGetErrorString(_e), _e, __FILE__, __LINE__, #cmd);         \
        std::abort();                                                         \
    }                                                                         \
} while (0)

static int select_gfx9_device() {
    int n = 0; HIP_CHECK(hipGetDeviceCount(&n));
    for (int i = 0; i < n; i++) {
        hipDeviceProp_t p; HIP_CHECK(hipGetDeviceProperties(&p, i));
        if (strncmp(p.gcnArchName, "gfx9", 4) == 0 && strncmp(p.gcnArchName, "gfx900", 6) != 0) {
            printf("Selecting device %d: %s (%s)\n", i, p.name, p.gcnArchName);
            return i;
        }
    }
    fprintf(stderr, "No gfx9 compute device found.\n"); std::abort();
}

extern "C" __attribute__((noinline)) __device__ float mix(int a, int b, int c, int d, float x, float y) {
    return x + y * (float)(a + b - c - d);
}

__global__ void vaddinreg(float* C, const float* A, const float* B, int N,
                          int a, int b, int c, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = mix(a, b, c, d, A[i], B[i]);
}

int main() {
    HIP_CHECK(hipSetDevice(select_gfx9_device()));

    const int N = 1 << 20;
    const size_t bytes = (size_t)N * sizeof(float);

    float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes), *hC = (float*)malloc(bytes);
    for (int i = 0; i < N; i++) { hA[i] = (float)i; hB[i] = (float)(2 * i); }

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, bytes));
    HIP_CHECK(hipMalloc(&dB, bytes));
    HIP_CHECK(hipMalloc(&dC, bytes));
    HIP_CHECK(hipMemcpy(dA, hA, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB, bytes, hipMemcpyHostToDevice));

    const int block = 256;
    const int grid  = (N + block - 1) / block;
    // a + b - c - d == 1, so mix() returns x + y.
    hipLaunchKernelGGL(vaddinreg, dim3(grid), dim3(block), 0, 0, dC, dA, dB, N, 7, 11, 13, 4);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(hC, dC, bytes, hipMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N; i++) if (hC[i] != hA[i] + hB[i]) { if (errors < 5)
        fprintf(stderr, "mismatch at %d: %f != %f\n", i, hC[i], hA[i] + hB[i]); errors++; }
    printf(errors ? "FAILED with %d errors\n" : "PASSED (%d elements)\n", errors ? errors : N);

    hipFree(dA); hipFree(dB); hipFree(dC);
    free(hA); free(hB); free(hC);
    return errors ? 1 : 0;
}
