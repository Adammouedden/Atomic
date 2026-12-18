#include <cmath>

__device__ float linear_dataset_1D(float x) { return x; }
__device__ float quadratic_dataset_1D(float x) { return x * x; }
__device__ float sigmoid_dataset_1D(float x) { return 1.0f/(1.0f + std::exp(-x)); }

__device__ void generate_1D_dataset_linear(Tensor2D dataset_tensor, int num_elements)
{
    for (int i = 0; i <= num_elements; i++)
    {
        dataset_tensor.data[0][i] = i;
        dataset_tensor.data[1][i] = linear_dataset_1D(i);
    }
}

__device__ void generate_1D_dataset_quadratic(Tensor2D dataset_tensor, int num_elements)
{
    for (int i = 0; i <= num_elements; i++)
    {
        dataset_tensor.data[0][i] = i;
        dataset_tensor.data[1][i] = quadratic_dataset_1D(i);
    }
}

__device__ void generate_1D_dataset_sigmoid(Tensor2D dataset_tensor, int num_elements)
{
    for (int i = 0; i <= num_elements; i++)
    {
        dataset_tensor.data[0][i] = i;
        dataset_tensor.data[1][i] = sigmoid_dataset_1D(i);
    }
}


