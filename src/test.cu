#include "tensor.cuh"

__global__ void display_kernel(Tensor t){
    display(t);
}

__global__ void display2D_kernel(Tensor2D t){
    display2DTensor(t);
}

int main(){
    Tensor t = Tensor(10);
    display_kernel<<<1,1>>>(t);
    cudaDeviceSynchronize();

    cudaFree(t.data);

    Tensor2D t2d = Tensor2D(2, 2);
    display2D_kernel<<<1,1>>>(t2d);
    cudaDeviceSynchronize();

    cudaFree(t2d.data);
    return 0;
}