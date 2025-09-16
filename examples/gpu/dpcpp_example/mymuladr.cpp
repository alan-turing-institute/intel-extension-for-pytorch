#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

//namespace sycl_extension {
    // MulAdd Kernel: result = a * b + c

    at::Tensor mymuladd_xpu(const at::Tensor& a, const at::Tensor& b, double c);
    at::Tensor mymuladd(const at::Tensor& a, const at::Tensor& b, double c){
        return mymuladd_xpu(a, b, c);
    }
 

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mymuladd", &mymuladd, "muladd (XPU)");
}
//}
