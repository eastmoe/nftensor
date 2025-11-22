// nofma_matmul.cu.txt
// High-performance no-FMA matmul for GA100 (Ampere family).
// Supports float, half, bfloat16. All multiplies and adds are explicitly separated
// to avoid fused multiply-add instruction emission.
//
// See conversation: this file pairs with binding.cpp which handles shape semantics.
//

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>   // ensure compiler & arch support bfloat16 (CUDA 11+, sm_80+)
#include <type_traits>
#include <cstring>
#include <cassert>

#define BLOCK_SIZE_M 128
#define BLOCK_SIZE_N 128
#define BLOCK_SIZE_K 32
#define THREADS_PER_BLOCK 256
#define MICRO_M 8
#define MICRO_N 8

// safe conversion and math helpers
template <typename T> __device__ __forceinline__ float to_float(const T x);
template <> __device__ __forceinline__ float to_float<float>(const float x) { return x; }
template <> __device__ __forceinline__ float to_float<half>(const half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(const __nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T> __device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ float from_float<float>(float x) { return x; }
template <> __device__ __forceinline__ half from_float<half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ float mul_no_fma(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_no_fma(float a, float b) { return __fadd_rn(a, b); }

// Kernel
template <typename scalar_t>
__global__ void matmul_nofma_kernel(
    const scalar_t* __restrict__ A, 
    const scalar_t* __restrict__ B, 
    scalar_t* __restrict__ C,
    const scalar_t* __restrict__ Bias,
    int M, int N, int K,
    long long stride_a, long long stride_b, long long stride_c,
    bool has_bias
) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int batch = blockIdx.z;

    const int tid = threadIdx.x;
    const int lane_x = tid % (BLOCK_SIZE_N / MICRO_N);
    const int lane_y = tid / (BLOCK_SIZE_N / MICRO_N);

    const int block_row = by * BLOCK_SIZE_M;
    const int block_col = bx * BLOCK_SIZE_N;
    const int local_row = lane_y * MICRO_M;
    const int local_col = lane_x * MICRO_N;

    const scalar_t* A_batch = A + batch * stride_a;
    const scalar_t* B_batch = B + batch * stride_b;
    scalar_t* C_batch = C + batch * stride_c;

    float acc[MICRO_M * MICRO_N];
    #pragma unroll
    for (int i = 0; i < MICRO_M * MICRO_N; ++i) acc[i] = 0.0f;

    extern __shared__ unsigned char smem_raw[];
    scalar_t* As = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* Bs = reinterpret_cast<scalar_t*>(smem_raw + sizeof(scalar_t) * BLOCK_SIZE_M * BLOCK_SIZE_K);

    for (int k0 = 0; k0 < K; k0 += BLOCK_SIZE_K) {
        // collaborative load A tile
        int totalA = BLOCK_SIZE_M * BLOCK_SIZE_K;
        int perA = (totalA + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        int a_start = tid * perA;
        int a_end = min(a_start + perA, totalA);
        int A_block_row = block_row;
        int A_block_col_k = k0;
        #pragma unroll
        for (int idx = a_start; idx < a_end; ++idx) {
            int r = idx / BLOCK_SIZE_K;
            int c = idx % BLOCK_SIZE_K;
            int global_r = A_block_row + r;
            int global_c = A_block_col_k + c;
            scalar_t val = static_cast<scalar_t>(0);
            if (global_r < M && global_c < K) val = A_batch[global_r * K + global_c];
            As[idx] = val;
        }

        // load B tile
        int totalB = BLOCK_SIZE_K * BLOCK_SIZE_N;
        int perB = (totalB + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        int b_start = tid * perB;
        int b_end = min(b_start + perB, totalB);
        int B_block_row_k = k0;
        int B_block_col = block_col;
        #pragma unroll
        for (int idx = b_start; idx < b_end; ++idx) {
            int r = idx / BLOCK_SIZE_N;
            int c = idx % BLOCK_SIZE_N;
            int global_r = B_block_row_k + r;
            int global_c = B_block_col + c;
            scalar_t val = static_cast<scalar_t>(0);
            if (global_r < K && global_c < N) val = B_batch[global_r * N + global_c];
            Bs[idx] = val;
        }

        __syncthreads();

        for (int kk = 0; kk < BLOCK_SIZE_K; ++kk) {
            float a_vals[MICRO_M];
            #pragma unroll
            for (int i = 0; i < MICRO_M; ++i) {
                int r = local_row + i;
                int idxA = r * BLOCK_SIZE_K + kk;
                float aval = to_float<scalar_t>(As[idxA]);
                a_vals[i] = aval;
            }

            float b_vals[MICRO_N];
            #pragma unroll
            for (int j = 0; j < MICRO_N; ++j) {
                int c = local_col + j;
                int idxB = kk * BLOCK_SIZE_N + c;
                float bval = to_float<scalar_t>(Bs[idxB]);
                b_vals[j] = bval;
            }

            #pragma unroll
            for (int i = 0; i < MICRO_M; ++i) {
                #pragma unroll
                for (int j = 0; j < MICRO_N; ++j) {
                    float prod = mul_no_fma(a_vals[i], b_vals[j]);
                    acc[i * MICRO_N + j] = add_no_fma(acc[i * MICRO_N + j], prod);
                }
            }
        }

        __syncthreads();
    }

    int g_row_base = block_row + local_row;
    int g_col_base = block_col + local_col;

    float bias_reg[MICRO_N];
    if (has_bias) {
        #pragma unroll
        for (int j = 0; j < MICRO_N; ++j) {
            int col = g_col_base + j;
            if (col < N) bias_reg[j] = to_float<scalar_t>(Bias[col]);
            else bias_reg[j] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < MICRO_N; ++j) bias_reg[j] = 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < MICRO_M; ++i) {
        int row = g_row_base + i;
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < MICRO_N; ++j) {
            int col = g_col_base + j;
            if (col >= N) continue;
            float res = acc[i * MICRO_N + j];
            if (has_bias) res = add_no_fma(res, bias_reg[j]);
            if constexpr (std::is_same<scalar_t, float>::value) {
                C_batch[row * N + col] = static_cast<float>(res);
            } else if constexpr (std::is_same<scalar_t, half>::value) {
                C_batch[row * N + col] = from_float<half>(res);
            } else if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
                C_batch[row * N + col] = from_float<__nv_bfloat16>(res);
            }
        }
    }
}

// Exported launcher (C-like name for easier linking)
extern "C" void launch_matmul_nofma(
    torch::Tensor& out,
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    int64_t B, int64_t M, int64_t N, int64_t K,
    int64_t stride_a, int64_t stride_b, int64_t stride_c
) {
    bool has_bias = bias.defined() && bias.numel() > 0;
    dim3 dimBlock(THREADS_PER_BLOCK);
    dim3 dimGrid((N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N, (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M, B);

    size_t smem_per_block = 0;
    auto dtype = input.scalar_type();
    if (dtype == at::kFloat) {
        smem_per_block = sizeof(float) * (BLOCK_SIZE_M * BLOCK_SIZE_K + BLOCK_SIZE_K * BLOCK_SIZE_N);
        const float* A_ptr = reinterpret_cast<const float*>(input.data_ptr());
        const float* B_ptr = reinterpret_cast<const float*>(weight.data_ptr());
        float* C_ptr = reinterpret_cast<float*>(out.data_ptr());
        const float* bias_ptr = has_bias ? reinterpret_cast<const float*>(bias.data_ptr()) : nullptr;
        matmul_nofma_kernel<float><<<dimGrid, dimBlock, smem_per_block>>>(A_ptr, B_ptr, C_ptr, bias_ptr, (int)M, (int)N, (int)K, stride_a, stride_b, stride_c, has_bias);
    } else if (dtype == at::kHalf) {
        smem_per_block = sizeof(half) * (BLOCK_SIZE_M * BLOCK_SIZE_K + BLOCK_SIZE_K * BLOCK_SIZE_N);
        const half* A_ptr = reinterpret_cast<const half*>(input.data_ptr());
        const half* B_ptr = reinterpret_cast<const half*>(weight.data_ptr());
        half* C_ptr = reinterpret_cast<half*>(out.data_ptr());
        const half* bias_ptr = has_bias ? reinterpret_cast<const half*>(bias.data_ptr()) : nullptr;
        matmul_nofma_kernel<half><<<dimGrid, dimBlock, smem_per_block>>>(A_ptr, B_ptr, C_ptr, bias_ptr, (int)M, (int)N, (int)K, stride_a, stride_b, stride_c, has_bias);
    } else if (dtype == at::kBFloat16) {
        smem_per_block = sizeof(__nv_bfloat16) * (BLOCK_SIZE_M * BLOCK_SIZE_K + BLOCK_SIZE_K * BLOCK_SIZE_N);
        const __nv_bfloat16* A_ptr = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr());
        const __nv_bfloat16* B_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
        __nv_bfloat16* C_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        const __nv_bfloat16* bias_ptr = has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()) : nullptr;
        matmul_nofma_kernel<__nv_bfloat16><<<dimGrid, dimBlock, smem_per_block>>>(A_ptr, B_ptr, C_ptr, bias_ptr, (int)M, (int)N, (int)K, stride_a, stride_b, stride_c, has_bias);
    } else {
        TORCH_CHECK(false, "launch_matmul_nofma: unsupported dtype; only float, half, bfloat16 supported.");
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        AT_ERROR("CUDA kernel launch failed");
    }
}
