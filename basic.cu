#include<thrust/device_vector.h>
#include<stdio.h>

// Declare a function with __device__ specifier so that it can be accessed by the device(gpu)
__device__ int fib(int n)
{
    if (n<=1){
        return 1;
    }
    return fib(n-1) + fib(n-2);
}

// Declare a kernel function, an entry point into the GPU execution. These functions are always async
__global__ void example_kernel(int* arr, int n){
    printf("Block (%d, %d, %d)\n", blockIdx.x, blockIdx.y, blockIdx.z);
    printf("Thread (%d, %d, %d)\n",threadIdx.x, threadIdx.y, threadIdx.z);

    for (int i = 0; i < n; i++)
    {
        arr[i] = fib(i);

    }

}

int main()
{

    int n = 5;
    thrust::device_vector<int> arr(n);
    printf("%lu\n", arr.size());

    // device_vector is stored on the host, so we cannot pass by reference to the kernel function (device code) directly
    // So we have to extract the raw device pointer 
    int * array_pointer = thrust::raw_pointer_cast(arr.data());

    // Call a kernel function with this launch configuration <<<num_thread_blocks, num_blocks_per_thread>>>
    example_kernel<<<1, 1>>>(array_pointer, n);
    cudaDeviceSynchronize();

    for(int i = 0; i < n; i++){
        printf("fib(%d) = %d\n", i, (int)arr[i]);
    }
}