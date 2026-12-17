#include "tensor.cuh"
#include "plots.cuh"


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

// Device-side recording buffers: the kernel writes one row per training step,
// the host copies them back and plots them.
struct TrainLog
{
    Tensor x, y, prediction, loss, weight;

    TrainLog() = default;
    TrainLog(int n) : x(n), y(n), prediction(n), loss(n), weight(n) {}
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

__global__ void train(Neuron node, TrainLog log, int epochs, int dataset)
{

    float learning_rate = 0.01;
    float init_value = 0.5;

    node.weights.data[0] = init_value;
    printf("Training Begins. Initial Weight value = %f\n", node.weights.data[0]);

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        for (int i = 1; i <= dataset; i++)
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
                printf("Epoch %d, Step %d | x = %f, y = %f\n", epoch, i, x, y);
                printf("Prediction = %f, Loss = %f\n", prediction, loss);
                printf("Grad = %f\n", gradient);
                printf("New Weight = Old Weight + Update\n %f = %f + %f\n", node.weights.data[0], node.weights.data[0] - update, update);
                // display(node.weights);
                printf("___________________________________________________________________\n");

                // --- plot data: same values as the printfs above ---
                int step = epoch * dataset + (i - 1);
                log.x.data[step]          = x;
                log.y.data[step]          = y;
                log.prediction.data[step] = prediction;
                log.loss.data[step]       = loss;
                log.weight.data[step]     = node.weights.data[0] - update;
            }

        }

    }
}



int main()
{
    int epochs = 1;
    int dataset = 10;

    const int STEPS = epochs * dataset; // epochs * dataset, must match the kernel

    Neuron node = Neuron(1);
    TrainLog log = TrainLog(STEPS);
    train<<<1,1>>>(node, log, epochs, dataset);
    cudaDeviceSynchronize();

    // Managed memory: the kernel's buffers are already readable here, no copy.
    // show_charts("Training", 
    // {
    //     { "Function", "x", "f(x)", 
    //         {
    //             { "original  f(x) = x", log.y.data,         STEPS, log.x.data },
    //             { "approximated  w*x", log.prediction.data, STEPS, log.x.data },
    //         }
    //     },
    //     { "Loss per step", "step", "loss", 
    //         {
    //             { "loss", log.loss.data, STEPS },
    //         }, 
    //         true 
    //     },                                  // log_y
    //     { "Weight per step", "step", "w", 
    //         {
    //             { "w", log.weight.data, STEPS },
    //         }
    //     },
    // });

}
