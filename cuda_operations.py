
"""
cuda_operations.py
CUDA 矩阵操作模块
其他 Notebook 可以导入这个模块使用 CUDAMatrixOperations 类
"""

import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import numpy as np

cuda_kernel_code = """
__global__ void matrix_add(float *A, float *B, float *C, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < height && col < width) {
        int idx = row * width + col;
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void matrix_mul(float *A, float *B, float *C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
"""

class CUDAMatrixOperations:
    def __init__(self):
        """初始化 CUDA 操作类"""
        self.block_size = (16, 16, 1)
        # 编译 CUDA 代码
        self.mod = SourceModule(cuda_kernel_code)
        self.matrix_add_kernel = self.mod.get_function("matrix_add")
        self.matrix_mul_kernel = self.mod.get_function("matrix_mul")

    def matrix_add(self, A, B):
        """矩阵加法"""
        if A.shape != B.shape:
            raise ValueError("矩阵形状不一致")

        height, width = A.shape
        A = A.astype(np.float32)
        B = B.astype(np.float32)
        C = np.empty_like(A)

        # 分配 GPU 内存
        A_gpu = cuda.mem_alloc(A.nbytes)
        B_gpu = cuda.mem_alloc(B.nbytes)
        C_gpu = cuda.mem_alloc(A.nbytes)

        # 数据传输
        cuda.memcpy_htod(A_gpu, A)
        cuda.memcpy_htod(B_gpu, B)

        # 计算网格大小
        grid_x = (width + self.block_size[0] - 1) // self.block_size[0]
        grid_y = (height + self.block_size[1] - 1) // self.block_size[1]
        grid_size = (grid_x, grid_y, 1)

        # 执行核函数
        self.matrix_add_kernel(A_gpu, B_gpu, C_gpu,
                              np.int32(width), np.int32(height),
                              block=self.block_size, grid=grid_size)

        # 获取结果
        cuda.memcpy_dtoh(C, C_gpu)

        # 清理
        A_gpu.free()
        B_gpu.free()
        C_gpu.free()

        return C

    def matrix_mul(self, A, B):
        """矩阵乘法"""
        if A.shape[1] != B.shape[0]:
            raise ValueError(f"矩阵维度不匹配: {A.shape} 和 {B.shape}")

        M, K = A.shape
        _, N = B.shape

        A = A.astype(np.float32)
        B = B.astype(np.float32)
        C = np.empty((M, N), dtype=np.float32)

        # 分配 GPU 内存
        A_gpu = cuda.mem_alloc(A.nbytes)
        B_gpu = cuda.mem_alloc(B.nbytes)
        C_gpu = cuda.mem_alloc(C.nbytes)

        # 数据传输
        cuda.memcpy_htod(A_gpu, A)
        cuda.memcpy_htod(B_gpu, B)

        # 网格大小
        grid_x = (N + self.block_size[0] - 1) // self.block_size[0]
        grid_y = (M + self.block_size[1] - 1) // self.block_size[1]
        grid_size = (grid_x, grid_y, 1)

        # 执行核函数
        self.matrix_mul_kernel(A_gpu, B_gpu, C_gpu,
                              np.int32(M), np.int32(K), np.int32(N),
                              block=self.block_size, grid=grid_size)

        # 获取结果
        cuda.memcpy_dtoh(C, C_gpu)

        # 清理
        A_gpu.free()
        B_gpu.free()
        C_gpu.free()

        return C
