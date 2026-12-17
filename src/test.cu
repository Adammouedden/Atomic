#include "tensor.cuh"

__global__ void display_kernel(Tensor t){
    display(t);
}

int main(){
    Tensor t = Tensor(10);
    display_kernel<<<1,1>>>(t);
    cudaDeviceSynchronize();

    cudaFree(t.data);
    return 0;
}