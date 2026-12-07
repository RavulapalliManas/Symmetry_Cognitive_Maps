#include <cstdio>
#include <cuda_runtime.h>

__global__ void add_one(int *value) {
    if (threadIdx.x == 0) *value += 1;
}

int main() {
    int host = 41;
    int *device = nullptr;
    if (cudaMalloc(&device, sizeof(host)) != cudaSuccess) return 1;
    if (cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    add_one<<<1, 1>>>(device);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    if (cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
    cudaFree(device);
    if (host != 42) return 5;
    std::puts("PASS: CUDA source executed correctly");
    return 0;
}
