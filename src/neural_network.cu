#include "tensor.cuh"

class Neuron
{
    public:
    int layer_index;
    int network_index;

    Tensor weights;
    Tensor activations;

        Neuron(int num_inputs)
        {
            this->weights = Tensor(num_inputs);
            this->activations = Tensor(num_inputs);
        }
};

__device__ float power(float base, int exponent)
{
    float result = base;
    for (int i = 0; i < exponent - 1; i++)
    {
        result = result * base;
    }
    return result;
}


__device__ float loss_function(float prediction, float actual)
{
    return power((prediction - actual), 2);

}

__global__ void train(Neuron node)
{

    int epochs = 1;
    int linear_dataset = 10;
    float learning_rate = 0.1;
    float init_value = 0.5;

    node.weights.data[0] = init_value;
    printf("Training Begins. Initial Weight value = %f\n", node.weights.data[0]);

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        for (int i = 1; i <= linear_dataset; i++)
        {
            //Function to Approximate F(x)
            float x = i;
            float y = i;

            //Predict
            float prediction = node.weights.data[0] * x;
            node.activations.data[0] = prediction;

            //Update
            float loss = loss_function(prediction, y);
            float gradient = (prediction - y) * x; // dL/dw [ 1/2(w*x - y)^2 ] = 1/2 * 2 * (w*x - y) * (x) = (w*x - y) * x | where prediction = w*x, therefore grad = prediction - x * y
            float update = -1 * learning_rate * gradient;
            node.weights.data[0] += update;

            if (true || gradient > 0.0)
            {
                printf("___________________________________________________________________\n");
                printf("Epoch %d, x = %f, y = %f\n", epoch, x, y);
                printf("Prediction = %f, Loss = %f\n", prediction, loss);
                printf("Grad = %f\n", gradient);
                printf("New Weight = Old Weight + Update\n %f = %f + %f\n", node.weights.data[0], node.weights.data[0] - update, update);
                // display(node.weights);
                printf("___________________________________________________________________\n");

            }

        }

    }

    


}

int main()
{

    Neuron node = Neuron(1);
    train<<<1,1>>>(node);
    cudaDeviceSynchronize();
    

}