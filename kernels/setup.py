"""Build MeltKV fused flash-decoding kernels (low/mid/high = 6+8+10).

Usage (from repo root or this directory):
  cd kernels && python setup.py install
"""

from itertools import product

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

float_list = ["f16"]
uint_list = ["u16"]  # packed high(10)+low(6) → uint16
Ns_list = [2, 4, 8, 16, 32]
d_list = [64, 128]
# Kernel.cuh channel map is specialized for M=32 (2-bit MeltKV groups).
M_list = [32]
C6_list = [64]
C8_list = [256]
C10_list = [1024]

cuda_template = "Interface.template.cu"
cuda_outfile = "Interface.cu"
cpp_template = "bindings.template.cpp"
cpp_outfile = "bindings.cpp"

with open(cuda_template, "r", encoding="utf-8") as fin, open(
    cuda_outfile, "w", encoding="utf-8"
) as fout:
    fout.write(fin.read())
    for f, u, Ns, d, M, C6, C8, C10 in product(
        float_list, uint_list, Ns_list, d_list, M_list, C6_list, C8_list, C10_list
    ):
        Lt = d
        fout.write(
            f"register_flash_decoding_allocated_buffer_multi("
            f"{f}, {u}, {Ns}, {Lt}, {d}, {M}, {C6}, {C8}, {C10});\n"
        )

with open(cpp_template, "r", encoding="utf-8") as fin, open(
    cpp_outfile, "w", encoding="utf-8"
) as fout:
    fout.write(fin.read())
    for f, u, Ns, d, M, C6, C8, C10 in product(
        float_list, uint_list, Ns_list, d_list, M_list, C6_list, C8_list, C10_list
    ):
        Lt = d
        fout.write(
            f"declare_flash_decoding_allocated_buffer_multi("
            f"{f}, {u}, {Ns}, {Lt}, {d}, {M}, {C6}, {C8}, {C10});\n"
        )
    fout.write("PYBIND11_MODULE(bindings, m) {\n")
    for f, u, Ns, d, M, C6, C8, C10 in product(
        float_list, uint_list, Ns_list, d_list, M_list, C6_list, C8_list, C10_list
    ):
        Lt = d
        name = (
            f"flash_decoding_allocated_buffer_multi_{f}{u}_"
            f"Ns{Ns}Lt{Lt}d{d}M{M}C{C6}C{C8}C{C10}"
        )
        fout.write(f'    m.def("{name}", &{name});\n')
    fout.write("}\n")

setup(
    name="meltkv_bindings",
    ext_modules=[
        CUDAExtension(
            name="bindings",
            sources=[cuda_outfile, cpp_outfile],
            include_dirs=["./", "./core"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    "-arch=sm_80",
                    "-O3",
                    "--threads=8",
                    "--use_fast_math",
                    "-ftz=true",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    install_requires=["torch", "pybind11"],
)
