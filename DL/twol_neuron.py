import random
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

# Step 1: Generate 3 random inputs
inputs = [round(random.uniform(-1, 1), 2) for _ in range(3)]
print("Inputs:", inputs)

# Step 2: First hidden layer (2 neurons, each with 3 weights and 1 bias)
hidden_weights = [
    [round(random.uniform(-1, 1), 2) for _ in range(3)],  # Neuron 1
    [round(random.uniform(-1, 1), 2) for _ in range(3)]   # Neuron 2
]
hidden_biases = [round(random.uniform(-1, 1), 2) for _ in range(2)]

print("\nHidden layer weights:", hidden_weights)
print("Hidden layer biases:", hidden_biases)

# Step 3: Calculate hidden layer outputs
hidden_outputs = []
for weights, bias in zip(hidden_weights, hidden_biases):
    z = sum(w * x for w, x in zip(weights, inputs)) + bias
    a = round(sigmoid(z), 2)
    hidden_outputs.append(a)

print("Hidden outputs:", hidden_outputs)

# Step 4: Output layer (1 neuron with 2 weights and 1 bias)
output_weights = [round(random.uniform(-1, 1), 2) for _ in range(2)]
output_bias = round(random.uniform(-1, 1), 2)

print("\nOutput layer weights:", output_weights)
print("Output bias:", output_bias)

# Step 5: Calculate final output
z = sum(w * h for w, h in zip(output_weights, hidden_outputs)) + output_bias
final_output = round(sigmoid(z), 3)

print("Final Output:", final_output)
