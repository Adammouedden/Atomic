#include "tensor.cuh"
#include "plots.cuh"
#include "data_generation.cuh"

class NeuronHistory
{
    public:
        int num_training_steps;
        int neuron_size; // Number of weights/params
        const char *history_csv_filename;

        // Historical Logging for Training Dynamics
        Tensor activations;
        Tensor input_history;      // x
        Tensor target_history;     // y
        Tensor update_history;     // -lr * gradient
        Tensor gradient_history;
        Tensor prediction_history;
        Tensor loss_history;
        Tensor2D weight_history;

        NeuronHistory() = default;

        NeuronHistory(int num_training_steps, int neuron_size)
        {
            this->num_training_steps = num_training_steps;
            this->neuron_size = neuron_size;

            this->activations = Tensor(num_training_steps);
            this->input_history = Tensor(num_training_steps);
            this->target_history = Tensor(num_training_steps);
            this->update_history = Tensor(num_training_steps);
            this->gradient_history = Tensor(num_training_steps);
            this->prediction_history = Tensor(num_training_steps);
            this->loss_history = Tensor(num_training_steps);
            this->weight_history = Tensor2D(neuron_size, num_training_steps);
        }

        void free_neuron_history_memory()
        {
            this->activations.free_memory();
            this->input_history.free_memory();
            this->target_history.free_memory();
            this->update_history.free_memory();
            this->gradient_history.free_memory();
            this->prediction_history.free_memory();
            this->loss_history.free_memory();
            this->weight_history.free_memory();
        }
};

class Neuron
{
    public:
    int num_weights;
    int layer_index;
    int network_index;

    float weight_initialization_value;

    Tensor weights; // Learned slopes to alter default function

    NeuronHistory training_history;
    
        Neuron(int num_inputs, int num_training_steps, float init_value)
        {
            this->num_weights = num_inputs;
            this->weights = Tensor(num_inputs);
            this->training_history = NeuronHistory(num_training_steps, num_inputs);
            weight_initialization_value = init_value;
        }

        void initialize_weights()
        {
            for (int i = 0; i < weights.size; i++)
                weights.data[i] = weight_initialization_value;
        }

        void free_neuron_memory()
        {
            this->weights.free_memory();
            this->training_history.free_neuron_history_memory();
        }
};

__device__ float power(float base, int exponent)
{
    float result = base;
    for (int i = 0; i < exponent - 1; i++)
        result = result * base;

    return result;
}

__device__ float loss_function(float prediction, float actual) { return power((prediction - actual), 2); }


__global__ void train(Neuron node, Tensor2D training_dataset, int epochs, int dataset_size, float learning_rate, int batch_size)
{
    printf("Training Begins. Initial Weight value = %f\n", node.weight_initialization_value);

    generate_1D_dataset_linear(training_dataset, dataset_size);

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        float total_loss_for_epoch = 0;

        for (int i = 0; i < dataset_size; i += batch_size)
        {
            
            //Function to Approximate F(x)
            float x = 1e39f;
            float y = 1e39f;
            
            float prediction = 1e39f;
            float loss = 1e39f;
            float gradient = 1e39f;
            float update = 0;

            printf("___________________________________________________________________\n");
            printf("Epoch %d, Step %d, Batch Size = %d\n", epoch, i, batch_size);
            printf("------ Batch Stats:-------\n");
            
            for (int b = i; b < i + batch_size; b++)
            {
                printf("For sample %d in Batch %d\n", b - i, i);


                x = training_dataset.data[0][b];
                y = training_dataset.data[1][b];

                printf("\tx = %f, y = %f\n", x, y);


                //Predict
                prediction = node.weights.data[0] * x;

                //Update
                loss = loss_function(prediction, y);
                printf("Batch Prediction = %f, Loss = %f\n", prediction, loss);

                gradient = (prediction - y) * x; // dL/dw [ 1/2(w*x - y)^2 ] = 1/2 * 2 * (w*x - y) * (x) = (w*x - y) * x | where prediction = w*x, therefore grad = prediction - x * y
                printf("Batch Grad = %f\n", gradient);


                update += -1 * learning_rate * gradient;
                printf("Batch Contribution to Update = %f\n", -1 * learning_rate * gradient);

            }
            printf("----------------------\n");


            update /= batch_size;
            node.weights.data[0] += update;
            printf("New Weight = Old Weight + Update\n %f = %f + %f\n", node.weights.data[0], node.weights.data[0] - update, update);
            
            
            total_loss_for_epoch += loss;

            
            
            printf("___________________________________________________________________\n");

            int step = epoch * (dataset_size / batch_size) + (i / batch_size);
            node.training_history.activations.data[step]        = prediction;
            node.training_history.input_history.data[step]       = x;
            node.training_history.target_history.data[step]      = y;
            node.training_history.update_history.data[step]      = update;
            node.training_history.prediction_history.data[step] = prediction;
            node.training_history.gradient_history.data[step]   = gradient;
            node.training_history.loss_history.data[step]       = loss;
            node.training_history.weight_history.data[0][step]  = node.weights.data[0] - update;
        
            total_loss_for_epoch += loss;
        }
        
        printf("Total Loss for Epoch %d after %d steps is %f\n", epoch, dataset_size, total_loss_for_epoch);

    }
}



int main()
{
    int epochs = 1;
    int dataset = 100;
    int batch_size = 10;

    float learning_rate = 0.01;
    const int STEPS = epochs * (dataset / batch_size); 

    Neuron node = Neuron(1, STEPS, 0.5);
    node.initialize_weights();

    Tensor2D training_dataset = Tensor2D(2, dataset);

    train<<<1,1>>>(node, training_dataset, epochs, dataset, learning_rate, batch_size);
    cudaDeviceSynchronize();

    plot_neuron(node, dataset);   // dataset = steps per epoch

    node.free_neuron_memory();
    training_dataset.free_memory();

}
