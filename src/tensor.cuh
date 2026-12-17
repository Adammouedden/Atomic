#include <stdio.h>

class Tensor
{
    public:
        float* data = nullptr;
        int size = 0;

        Tensor() = default;

        Tensor(int size)
        {
            cudaError_t err = cudaMallocManaged((void**)&data, size * sizeof(float)); // managed: one pointer valid on host + device  
            if (err != cudaSuccess) 
            {
                // Use %s for the message and %d if you also want the numeric error code
                fprintf(stderr, "CUDA Error (%d): %s\n", err, cudaGetErrorString(err));
            }   
    
            this->size = size;
        }

        void free_memory(){
            cudaFree(data);
        }
};

__device__ void display(Tensor test)
{

    int n = test.size;
    // printf("Array of size: %d\n", n);

    printf("[");
    for (int i = 0; i < n; i++)
    {
        printf("arr[%d] = %f,", i, test.data[i]);
    }
    printf("]\n");

}
