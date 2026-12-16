// Non-causal FP16 attention. Fixed B=1, N=1025, H=16, D=64.
// Each warp owns 16 rows; the K,V tile is shared across warps.
// Both matrix products use SM87 tensor cores with FP32 accumulators.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U = unsigned;
constexpr int N = 1025, H = 16, D = 64, S = 72;
__device__ __forceinline__ void mma(float *d, U a0, U a1, U a2, U a3, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ U pack(float a, float b) {
    half2 p = __floats2half2_rn(a, b);
    return __half_as_ushort(p.x) | (U(__half_as_ushort(p.y)) << 16);
}
__device__ __forceinline__ U get2(const half *p) { return *reinterpret_cast<const U *>(p); }
__device__ __forceinline__ float reduce4max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
}
__device__ __forceinline__ float reduce4sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v + __shfl_xor_sync(0xffffffff, v, 2);
}
template <int W, int B> __global__ void attn(const half *__restrict__ x, half *__restrict__ y) {
    __shared__ __align__(16) half sm[2][B][S];
    int tid = threadIdx.x, lane = tid % 32, r = lane / 4, c = lane % 4;
    int h = blockIdx.y, row = (blockIdx.x * W + tid / 32) * 16 + r;
    x += h * D;
    y += h * D;
    U q[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int a = row + 8 * (j & 1);
            q[i][j] = (a < N) ? get2(x + a * 3072 + 16 * i + 8 * (j >> 1) + c * 2) : 0;
        }
    }
    float o[8][4] = {}, m[2] = {-1e30f, -1e30f}, l[2] = {};
#pragma unroll 1
    for (int start = 0; start < N; start += B) {
        __syncthreads();
#pragma unroll
        for (int i = tid; i < B * 8; i += W * 32) {
            int a = i / 8, b = (i % 8) * 8;
#pragma unroll
            for (int t = 0; t < 2; t++) {
                const half *src = x + min(N - 1, start + a) * 3072 + (1 + t) * 1024 + b;
                *reinterpret_cast<uint4 *>(&sm[t][a][b]) = *reinterpret_cast<const uint4 *>(src);
            }
        }
        __syncthreads();
        float z[B / 8][4] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < B / 8; j++) {
                const half *k = &sm[0][j * 8 + r][i * 16 + c * 2];
                mma(z[j], q[i][0], q[i][1], q[i][2], q[i][3], get2(k), get2(k + 8));
            }
        }
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float mx = -1.e30f;
#pragma unroll
            for (int j = 0; j < B / 8; j++) {
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    float &p = z[j][2 * a + b];
                    p = (start + j * 8 + 2 * c + b < N) ? p * 0.18033688011112042f : -1.e30f;
                    mx = fmaxf(mx, p);
                }
            }
            float next = fmaxf(m[a], reduce4max(mx));
            float alpha = exp2f(m[a] - next);
            m[a] = next;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < B / 8; j++) {
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    float &p = z[j][2 * a + b];
                    p = exp2f(p - next);
                    sum += p;
                }
            }
            l[a] = l[a] * alpha + sum;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                o[j][2 * a] *= alpha;
                o[j][2 * a + 1] *= alpha;
            }
        }
#pragma unroll
        for (int i = 0; i < B / 16; i++) {
            U a0 = pack(z[i * 2][0], z[i * 2][1]), a1 = pack(z[i * 2][2], z[i * 2][3]);
            U a2 = pack(z[i * 2 + 1][0], z[i * 2 + 1][1]), a3 = pack(z[i * 2 + 1][2], z[i * 2 + 1][3]);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                U b0, b1;
                U addr = __cvta_generic_to_shared(&sm[1][i * 16 + lane % 16][j * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"(addr));
                mma(o[j], a0, a1, a2, a3, b0, b1);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        float inv = 1.f / reduce4sum(l[a]);
        if (row + a * 8 < N) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                *reinterpret_cast<U *>(y + (row + 8 * a) * 1024 + 8 * j + 2 * c) =
                    pack(o[j][2 * a] * inv, o[j][2 * a + 1] * inv);
        }
    }
}
extern "C" int run(const half *x, half *y, cudaStream_t stream, int mode) {
#define LAUNCH(W, B) attn<W, B><<<dim3((N + 16 * W - 1) / (16 * W), H), W * 32, 0, stream>>>(x, y)
    if (mode == 0)
        LAUNCH(4, 32);
    else if (mode == 1)
        LAUNCH(4, 64);
    else if (mode == 2)
        LAUNCH(8, 32);
    else if (mode == 3)
        LAUNCH(8, 64);
    else
        return -1;
    return cudaGetLastError();
}
