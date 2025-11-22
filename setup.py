from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# 确保 setup.py 在同级目录下可以找到 .cu 文件
abs_path = os.path.dirname(os.path.abspath(__file__))

setup(
    name='nftensor',
    version='0.01',
    author="StarMoon",
    description="A NO-FMA realization pf torch.linear, torch.matmul, torch.bmm, torch.conv2d.",  # 简短描述（<200字符）
    long_description=open("README.md", encoding="utf-8").read(),  # 详细描述
    long_description_content_type="text/markdown",                 # README 格式
    python_requires=">=3.10",             # 要求 Python 版本
    install_requires=[
        "pytorch"
    ],                                   # 依赖
    ext_modules=[
        CUDAExtension(
            name='nofma_linear',
            sources=[
                os.path.join(abs_path, 'binding.cpp'),
                os.path.join(abs_path, 'nofma_matmul.cu')
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3', 
                    '-fmad=false',        # 核心：禁用 FMA
                    #'--use_fast_math', 
                    '-ftz=true',
                    '-gencode=arch=compute_86,code=sm_86', # CMP 170HX / RTX 3090
                    '-gencode=arch=compute_80,code=sm_80' 
                ]
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
