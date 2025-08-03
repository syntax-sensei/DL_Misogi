import math

def sigmoid(z):
    
    return 1 / (1 + math.exp(-z))

def calculate_neuron_output():
    """
    Calculate the output of a single neuron using sigmoid activation
    """
    print("Enter x1, x2:", end=" ")
    x1, x2 = map(float, input().split())
    
    print("Enter w1, w2:", end=" ")
    w1, w2 = map(float, input().split())
    
    print("Enter bias:", end=" ")
    b = float(input())
    
    z = x1 * w1 + x2 * w2 + b
    
    output = sigmoid(z)
    
    print(f"Neuron output: {output:.3f}")
    
    return output

if __name__ == "__main__":
    calculate_neuron_output()