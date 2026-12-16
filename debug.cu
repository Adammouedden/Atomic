#include <cuda_runtime.h>
#include <stdio.h>

int main(){
    int* ptr;

    cudaError_t status = cudaMalloc(&ptr, 20);

    printf("%s\n", cudaGetErrorString(status));

    cudaFree(ptr);
}