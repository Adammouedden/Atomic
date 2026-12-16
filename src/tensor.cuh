#include <stdio.h>

class Tensor
{
    public:
        float* data = nullptr;
        int size = 0;

        Tensor() = default;

        Tensor(int size)
        {
            cudaError_t err = cudaMalloc((void**)&data, size * sizeof(float));  
            if (err != cudaSuccess) 
            {
                // Use %s for the message and %d if you also want the numeric error code
                fprintf(stderr, "CUDA Error (%d): %s\n", err, cudaGetErrorString(err));
            }   
    
            this->size = size;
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

// int main()
// {
//     Tensor test = Tensor(2);
//     display(test);

// }