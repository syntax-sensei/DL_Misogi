import random
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def relu(x):
    return max(0, x)

n = int(input("Enter number of inputs: "))
h = int(input("Enter number of hidden neurons: "))
activation_choice = input("Enter activation (sigmoid/relu): ").lower()

if activation_choice == "sigmoid":
    activation_fn = sigmoid
elif activation_choice == "relu":
    activation_fn = relu
else:
    raise ValueError("Invalid activation function. Use 'sigmoid' or 'relu'.")

# Step 1: Generate n random inputs
inputs = [round(random.uniform(-1, 1), 2) for _ in range(n)]
print("\nInputs:", inputs)

# Step 2: Generate random weights and biases for hidden layer
hidden_weights = [[round(random.uniform(-1, 1), 2) for _ in range(n)] for _ in range(h)]
hidden_biases = [round(random.uniform(-1, 1), 2) for _ in range(h)]

print("\nHidden layer weights:", hidden_weights)
print("Hidden layer biases:", hidden_biases)

# Step 3: Calculate hidden layer outputs
hidden_outputs = []
for weights, bias in zip(hidden_weights, hidden_biases):
    z = sum(w * x for w, x in zip(weights, inputs)) + bias
    a = round(activation_fn(z), 2)
    hidden_outputs.append(a)

print(f"Hidden outputs ({activation_choice.upper()}):", hidden_outputs)

# Step 4: Output neuron (h weights + 1 bias)
output_weights = [round(random.uniform(-1, 1), 2) for _ in range(h)]
output_bias = round(random.uniform(-1, 1), 2)

print("\nOutput layer weights:", output_weights)
print("Output bias:", output_bias)

# Step 5: Final output
z = sum(w * h_out for w, h_out in zip(output_weights, hidden_outputs)) + output_bias
final_output = round(z, 3) 
print("\nFinal Output:", final_output)
