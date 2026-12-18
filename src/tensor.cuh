#include <stdio.h>

class Tensor
{
    public:
        float *data = nullptr;
        int size = 0;

        // Declaration Constructor
        Tensor() = default;

        // Vector Constructor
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

        void free_memory()
        {
            cudaFree(data);
        }
};

class Tensor2D
{
    public:
        float **data = nullptr;
        int dim1;
        int dim2;

        Tensor2D() = default;

        // Matrix Constructor
        Tensor2D(int dim1, int dim2)
        {
            this->dim1 = dim1;
            this->dim2 = dim2;

            cudaError_t err = cudaMallocManaged((void**)&data, dim1 * sizeof(float*));
            if (err != cudaSuccess) 
                fprintf(stderr, "CUDA Error (%d): %s\n", err, cudaGetErrorString(err));

            for (int i = 0; i < dim1; i++)
            {
                cudaMallocManaged((void**)&data[i], dim2 * sizeof(float));
            }
        }

        void free_memory()
        {
            for (int i = 0; i < dim1; i++)
                cudaFree(data[i]);
            cudaFree(data);
        }

};

__device__ void display(Tensor test)
{

    int n = test.size;
    printf("Array of size: %d\n", n);

    printf("[");
    for (int i = 0; i < n; i++)
    {
        printf("arr[%d] = %f,", i, test.data[i]);
    }
    printf("]\n");

}

__device__ void display2DTensor(Tensor2D test)
{

    int n = test.dim1;
    int m = test.dim2;
    printf("Matrix of shape %d x %d\n", n, m);

    printf("[");
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < m; j++)
        {
            printf("arr[%d][%d] = %f\n,", i, j, test.data[i][j]);
        }
    }
    printf("]\n");

}
