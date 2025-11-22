// binding.cpp  （修正版）
// 主要修改点：1) linear_nofma：如果 input 是 2D，返回 2D（squeeze batch dim）
//               2) bmm_nofma：注释明确 bias 行为（broadcast across batches）
//               3) 其它保持一致（stride 单位为元素数）
//

#include <torch/extension.h>
#include <torch/nn/functional/padding.h>
#include <torch/nn/functional/fold.h>
#include <vector>
#include <cmath>

// declaration of the launcher (extern "C" name in .cu)
extern "C" void launch_matmul_nofma(
    torch::Tensor& out,
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    int64_t B, int64_t M, int64_t N, int64_t K,
    int64_t stride_a, int64_t stride_b, int64_t stride_c
);

// linear_nofma: support input 2D (M,K) -> output 2D (M,N) and 3D (B,M,K) -> (B,M,N)
torch::Tensor linear_nofma(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias_opt
) {
    torch::Tensor bias = bias_opt.has_value() ? bias_opt.value() : torch::Tensor();

    bool input_was_2d = (input.dim() == 2);
    torch::Tensor input_batched = input_was_2d ? input.reshape({1, input.size(0), input.size(1)}) : input;
    int64_t B = input_batched.size(0);
    int64_t M = input_batched.size(1);
    int64_t K = input_batched.size(2);

    auto weight_t = weight.t().contiguous(); // ensure layout (K, N)
    int64_t Kw = weight_t.size(0);
    int64_t N = weight_t.size(1);
    TORCH_CHECK(Kw == K, "linear_nofma: weight in-dim mismatch");

    auto out = torch::empty({B, M, N}, input.options());

    int64_t stride_a = M * K;
    int64_t stride_b = K * N;
    int64_t stride_c = M * N;

    // call launcher; note: bias is broadcast across batches if provided (shape (N,))
    launch_matmul_nofma(const_cast<torch::Tensor&>(out), const_cast<torch::Tensor&>(input_batched.contiguous()), const_cast<torch::Tensor&>(weight_t), const_cast<torch::Tensor&>(bias), B, M, N, K, stride_a, stride_b, stride_c);

    if (input_was_2d) {
        // squeeze batch dim to return 2D (M, N) to be compatible with torch.nn.Linear behavior
        return out.squeeze(0);
    }
    return out;
}

// bmm_nofma: A: (B, M, K), B: (B, K, N)
// Note: If bias is provided (shape (N,)), it is broadcast to all batches (same bias for each batch).
// If you want per-batch bias (shape (B,N)), we need to change kernel to accept per-batch bias pointer.
torch::Tensor bmm_nofma(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const c10::optional<torch::Tensor>& bias_opt
) {
    auto bias = bias_opt.has_value() ? bias_opt.value() : torch::Tensor();
    TORCH_CHECK(A.dim() == 3 && B.dim() == 3, "bmm_nofma expects 3D tensors");
    int64_t Bn = A.size(0);
    int64_t M = A.size(1);
    int64_t K = A.size(2);
    int64_t N = B.size(2);
    auto out = torch::empty({Bn, M, N}, A.options());

    int64_t stride_a = M * K;
    int64_t stride_b = K * N;
    int64_t stride_c = M * N;

    // NOTE: bias (if provided) must be shape (N,) to be broadcast across batches.
    launch_matmul_nofma(const_cast<torch::Tensor&>(out), const_cast<torch::Tensor&>(A.contiguous()), const_cast<torch::Tensor&>(B.contiguous()),
                        const_cast<torch::Tensor&>(bias), Bn, M, N, K, stride_a, stride_b, stride_c);
    return out;
}

torch::Tensor conv2d_nofma(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias_opt,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    auto bias = bias_opt.has_value() ? bias_opt.value() : torch::Tensor();
    auto unfolded = torch::nn::functional::unfold(input, torch::nn::functional::UnfoldFuncOptions({weight.size(2), weight.size(3)}).padding(padding).dilation(dilation).stride(stride));
    auto trans = unfolded.transpose(1, 2).contiguous(); // (B, L, in_dim)
    int64_t Bn = trans.size(0);
    int64_t L = trans.size(1);
    int64_t in_dim = trans.size(2);
    auto weight_t = weight.reshape({weight.size(0), -1}).t().contiguous(); // (in_dim, out_dim)
    auto out = linear_nofma(trans, weight_t, bias_opt);
    auto out_reshaped = out.transpose(1, 2);
    auto output = torch::nn::functional::fold(out_reshaped, torch::nn::functional::FoldFuncOptions({(int) (input.size(2)), (int) (input.size(3))}).kernel_size({weight.size(2), weight.size(3)}).padding(padding).stride(stride));
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear_nofma", &linear_nofma, "Linear No-FMA (CUDA)");
    m.def("bmm_nofma", &bmm_nofma, "BMM No-FMA (CUDA) -- bias (N,) broadcasts across batches");
    m.def("conv2d_nofma", &conv2d_nofma, "Conv2d No-FMA (CUDA)");
}
