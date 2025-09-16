import torch
import intel_extension_for_pytorch
from torch.xpu.cpp_extension import load

lltm_xpu = load(
    name="mmma",
    sources=[
        "mymuladr.cpp",
        "mymuladr_kernel.cpp",
    ],
    verbose=True,
)

print(
    lltm_xpu.mymuladd(torch.ones((1, 1)).to("xpu"), torch.ones((1, 1)).to("xpu"), 8.0)
)
