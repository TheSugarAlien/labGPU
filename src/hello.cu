// hello.cu — pierwszy kernel: każdy wątek GPU wypisuje swój numer
#include <cstdio>

__global__ void hello() {
    printf("Hello z GPU! blok %d, wątek %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s | SM: %d | compute capability %d.%d\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    hello<<<2, 4>>>();                        // 2 bloki po 4 wątki
    cudaError_t err = cudaGetLastError();     // błąd przy uruchomieniu kernela?
    if (err == cudaSuccess) err = cudaDeviceSynchronize();  // czekaj na GPU
    if (err != cudaSuccess) {
        printf("Błąd CUDA: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
