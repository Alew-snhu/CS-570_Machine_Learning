# Module6.py
import sys # required for command line arguments
from sklearn.neural_network import MLPClassifier  # required for MLPClassifier

def perceptron(weights, inputs):
    """
    Computes the output of a perceptron given weights and inputs.

    :param weights: List of weights for the perceptron.
    :param inputs: List of inputs to the perceptron.
    :return: Output of the perceptron (1 or 0).
    """
    if len(weights) != len(inputs):
        raise ValueError("Weights and inputs must have the same length.")

    # Sum each input multiplied by its matching weight.
    # X3 is always 1, so W3 acts as the bias/threshold.
    weighted_sum = sum(w * x for w, x in zip(weights, inputs))
    return 1 if weighted_sum > 0 else 0


def train_perceptron(training_data, learning_rate=0.1, epochs=100):
    """
    Trains a perceptron using the provided training data.

    :param training_data: List of tuples (inputs, expected_output).
    :param learning_rate: Learning rate for weight updates.
    :param epochs: Number of epochs to train the perceptron.
    :return: List of weights after training.
    """
    if not training_data:
        raise ValueError("Training data cannot be empty.")

    num_inputs = len(training_data[0][0])
    weights = [0.0] * num_inputs

    for epoch in range(epochs):
        errors = 0
        for inputs, expected in training_data:
            output = perceptron(weights, inputs)
            # Perceptron learning rule: error is 0 when the guess is right,
            # +1 when the output was too low, and -1 when it was too high
            error = expected - output
            if error != 0:
                errors += 1

            # Update weights: nudge each weight toward the correct answer,
            # scaled by the learning rate and by that input's value
            for i in range(num_inputs):
                weights[i] += learning_rate * error * inputs[i]

        # Stop early if a full pass over the data produced no mistakes
        if errors == 0:
            print(f"  Converged after {epoch + 1} epoch(s).")
            return weights

    print(f"  Did NOT converge after {epochs} epochs.")
    return weights


#------------------------------------------------------------------------
# Training Data
#------------------------------------------------------------------------
function1_training_data = [
        ([1, 0, 1], 0),
        ([0, 1, 1], 0),
        ([0, 0, 1], 0),
        ([1, 1, 1], 1)
    ]

function2_training_data = [
        ([1, 0, 1], 1),
        ([0, 1, 1], 1),
        ([0, 0, 1], 0),
        ([1, 1, 1], 1)
    ]

function3_training_data = [
        ([1, 0, 1], 1),
        ([0, 1, 1], 1),
        ([0, 0, 1], 0),
        ([1, 1, 1], 0)
    ]


#------------------------------------------------------------------------
# Create a MLP and train to solve function 3
#------------------------------------------------------------------------
def test_function3_on_mlp(p_verbose, p_solver, p_hidden_layer_nodes, p_activation):
    inputs = [data[0] for data in function3_training_data]
    outputs = [data[1] for data in function3_training_data]

    mlp = MLPClassifier(verbose=p_verbose, solver=p_solver, hidden_layer_sizes=(p_hidden_layer_nodes), activation=p_activation, max_iter=10000)
    mlp.fit(inputs, outputs)

    # Get the structure of the MLP model
    if p_verbose:
        print("Number of layers (including input and output):", mlp.n_layers_)
        print("Number of outputs:", mlp.n_outputs_)
        print("Hidden layer sizes:", mlp.hidden_layer_sizes)

        # Access weights and biases
        print("Weights for each layer:", [coef.shape for coef in mlp.coefs_])
        print("Biases for each layer:", [bias.shape for bias in mlp.intercepts_])

    # Test the trained MLP
    if p_verbose:
        print()
        print("Test the trained MLP for Function 3")
    passed = True
    for inputs, expected in function3_training_data:
        output = mlp.predict([inputs])[0]
        if output != expected:
            passed = False
        if p_verbose:
            print(f"Function 3 (MLP): Input {inputs} classified as: {output} (Expected: {expected})")
    return passed


#------------------------------------------------------------------------
# Train the perceptron manually from the command line
#------------------------------------------------------------------------
# Weights found by hand. X3 is always 1, so W3 is the bias/threshold.
# Function 1 is AND, Function 2 is OR, and Function 3 is XOR (no solution exists).
manual_weights = {
    1: [1.0, 1.0, -1.5],
    2: [1.0, 1.0, -0.5],
    3: [1.0, 1.0, -0.5],   # best effort only; XOR cannot be split by a single line
}

# Command line options:
#   python ModuleSixActivity.py X1 X2 X3 W1 W2 W3  -> print y for that one input/weight pair
#   python ModuleSixActivity.py W1 W2 W3           -> test those weights on all three functions
#   python ModuleSixActivity.py                    -> use the manual weights above and run everything
args = list(map(float, sys.argv[1:]))

if len(args) == 6:
    # Single perceptron evaluation: inputs first, then weights
    inputs = args[:3]
    weights = args[3:]
    print(f"Inputs  X1={inputs[0]}, X2={inputs[1]}, X3={inputs[2]}")
    print(f"Weights W1={weights[0]}, W2={weights[1]}, W3={weights[2]}")
    print(f"Weighted sum: {sum(w * x for w, x in zip(weights, inputs))}")
    print(f"y = {perceptron(weights, inputs)}")
    sys.exit(0)

if args and len(args) != 3:
    print("Usage: python ModuleSixActivity.py [X1 X2 X3] W1 W2 W3")
    sys.exit(1)

# Use weights passed on the command line if any were given, otherwise use the table above
cmd_weights = args

if 1: # set to 1 to test weights for function 1
    weights = cmd_weights if cmd_weights else manual_weights[1]
    print(f"Manual weights for Function 1: {weights}")
    for inputs, expected in function1_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 1: Input {inputs} classified as: {output} (Expected: {expected})")
    print()

if 1: # set to 1 to test weights for function 2
    weights = cmd_weights if cmd_weights else manual_weights[2]
    print(f"Manual weights for Function 2: {weights}")
    for inputs, expected in function2_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 2: Input {inputs} classified as: {output} (Expected: {expected})")
    print()

if 1: # set to 1 to test weights for function 3
    weights = cmd_weights if cmd_weights else manual_weights[3]
    print(f"Manual weights for Function 3: {weights}")
    for inputs, expected in function3_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 3: Input {inputs} classified as: {output} (Expected: {expected})")
    print()


#------------------------------------------------------------------------
# Test your algorithm to train the perceptron
#------------------------------------------------------------------------
if 1:
    print("Train the perceptron with the algorithm")
    print("Function 1:")
    function1_weights = train_perceptron(function1_training_data)
    print("Function 2:")
    function2_weights = train_perceptron(function2_training_data)
    print("Function 3:")
    function3_weights = train_perceptron(function3_training_data)

    print()
    print(f"Trained weights for Function 1: {function1_weights}")
    print(f"Trained weights for Function 2: {function2_weights}")
    print(f"Trained weights for Function 3: {function3_weights}")

    print()
    print("Test the trained perceptron")
    for inputs, expected in function1_training_data:
        output = perceptron(function1_weights, inputs)
        print(f"Function 1: Input {inputs} classified as: {output} (Expected: {expected})")

    print()
    for inputs, expected in function2_training_data:
        output = perceptron(function2_weights, inputs)
        print(f"Function 2: Input {inputs} classified as: {output} (Expected: {expected})")

    print()
    for inputs, expected in function3_training_data:
        output = perceptron(function3_weights, inputs)
        print(f"Function 3: Input {inputs} classified as: {output} (Expected: {expected})")


 #------------------------------------------------------------------------
 # Test the MLPClassifier on function 3 by calling test_function3_on_mlp()
 #------------------------------------------------------------------------
if 1:
    # Try every solver/activation pair and grow the hidden layer until Function 3 trains.
    # Each size gets several attempts because the MLP starts from random weights.
    print()
    print("MLPClassifier experiments on Function 3 (XOR)")
    print("Smallest hidden layer that learned all four rows, and how often it did")
    print(f"out of {20} tries at that size:")
    print(f"{'solver':<10}{'relu':<14}{'identity':<14}{'logistic':<14}{'tanh':<14}")

    solvers = ['lbfgs', 'sgd', 'adam']
    activations = ['relu', 'identity', 'logistic', 'tanh']
    max_nodes = 8
    attempts = 20

    for solver in solvers:
        row = f"{solver:<10}"
        for activation in activations:
            result = 'fails'
            for nodes in range(1, max_nodes + 1):
                passes = sum(test_function3_on_mlp(False, solver, nodes, activation)
                             for _ in range(attempts))
                if passes > 0:
                    result = f"{nodes} ({passes}/{attempts})"
                    break
            row += f"{result:<14}"
        print(row)

#------------------------------------------------------------------------
# Print the learned weights and biases for the smallest working combination
#------------------------------------------------------------------------
def show_mlp_parameters(p_solver, p_hidden_layer_nodes, p_activation):
    """Retrain until the MLP gets all four rows right, then print its parameters."""
    inputs = [data[0] for data in function3_training_data]
    outputs = [data[1] for data in function3_training_data]

    for attempt in range(100):
        mlp = MLPClassifier(solver=p_solver, hidden_layer_sizes=(p_hidden_layer_nodes),
                            activation=p_activation, max_iter=10000)
        mlp.fit(inputs, outputs)
        if list(mlp.predict(inputs)) == outputs:
            print(f"{p_solver} / {p_activation} / {p_hidden_layer_nodes} node(s):")
            for layer, (coef, bias) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
                print(f"  Layer {layer} weights: {coef.round(2).tolist()}")
                print(f"  Layer {layer} biases:  {bias.round(2).tolist()}")
            return
    print(f"{p_solver} / {p_activation} / {p_hidden_layer_nodes} node(s): never trained")


if 1:
    print()
    print("Weights and biases for each working combination")
    for solver, activation, nodes in [('lbfgs', 'relu', 2), ('lbfgs', 'logistic', 2),
                                      ('lbfgs', 'tanh', 2), ('sgd', 'relu', 3),
                                      ('sgd', 'tanh', 2), ('adam', 'relu', 2),
                                      ('adam', 'tanh', 2)]:
        show_mlp_parameters(solver, nodes, activation)
