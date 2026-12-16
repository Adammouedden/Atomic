#include "tensor.cuh"

int main(){
    Tensor t = Tensor(10);
    display<<<1,1>>>(t);
    cudaDeviceSynchronize();

    cudaFree(t.data);
    return 0;
}