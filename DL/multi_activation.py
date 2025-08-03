import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
print("Random Seed: 42")

# Activation functions
def sigmoid(x): return 1 / (1 + np.exp(-x))
def tanh(x): return np.tanh(x)
def relu(x): return np.maximum(0, x)
def leaky_relu(x): return np.where(x > 0, x, 0.01 * x)

activations = {
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "Leaky ReLU": leaky_relu
}

n_inputs = np.random.randint(3, 7)
L = np.random.randint(1, 4)
hidden_layer_sizes = [np.random.randint(2, 6) for _ in range(L)]
layers = hidden_layer_sizes + [1]  

input_values = np.round(np.random.uniform(-10, 10, n_inputs), 2)

weights = []
biases = []
layer_input_size = n_inputs
for layer_size in layers:
    weights.append(np.round(np.random.uniform(-1, 1, (layer_size, layer_input_size)), 2))
    biases.append(np.round(np.random.uniform(-1, 1, (layer_size, 1)), 2))
    layer_input_size = layer_size  

print("\nGenerated Network:")
print(f"- Input Features: {n_inputs} - Values: {input_values.tolist()}")
print(f"- Hidden Layers: {L}")
for i in range(L):
    print(f". Layer {i+1}: {layers[i]} neurons")
print(f"- Output Layer: 1 neuron")

# Print weights and biases
for idx, (w, b) in enumerate(zip(weights, biases), 1):
    print(f"\nLayer {idx} weights:\n{w}")
    print(f"Layer {idx} biases:\n{b.flatten()}")

final_outputs = {}

for name, act_fn in activations.items():
    a = input_values.reshape(-1, 1)  # column vector
    for w, b in zip(weights, biases):
        z = np.dot(w, a) + b
        a = act_fn(z)
    final_outputs[name] = np.round(a.flatten()[0], 3)

# Print final outputs
print("\nFinal Outputs:")
for name, output in final_outputs.items():
    print(f"- {name}: [{output}]")

plt.figure(figsize=(8, 5))
plt.bar(final_outputs.keys(), final_outputs.values(), color=['orange', 'blue', 'green', 'red'])
plt.title("Final Output for Different Activation Functions")
plt.ylabel("Output Value")
plt.ylim(min(final_outputs.values()) - 0.5, max(final_outputs.values()) + 0.5)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
