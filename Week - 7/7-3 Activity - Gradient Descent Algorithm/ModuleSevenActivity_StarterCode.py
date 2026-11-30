# CS 570 - Module Seven Activity: Gradient Descent Algorithm
# 3-input perceptron trained with brute force, random search, and batch gradient descent
#

# Use verbose to control the output of the perceptron and test functions
# verbose = "perceptron"  outputs the perceptron calculations
# verbose = "test"  # outputs the test results
verbose = "" # verbose disabled

import numpy as np
import random

test_function_training_data = [
        ([1, 1, 1], 1),
        ([1, 0, 1], 1),
        ([0, 1, 1], 0),
        ([0, 0, 1], 0),
        ([1, 1, 1], 1),
        ([1, 0, 1], 1),
        ([0, 1, 1], 0),
        ([0, 0, 1], 0)
    ]

xor_training_data = [
        ([0, 0, 1], 0),
        ([0, 1, 1], 1),
        ([1, 0, 1], 1),
        ([1, 1, 1], 0)
    ]


#------------------------------------------------------------------------
# Linear activation function.
# Using a linear activation function, the output of the perceptron will not
# be limited to binary values (0 or 1), but will instead be a continuous value.
# The perceptron will get close to 1 and close to 0, but not exactly 1 or 0.
#
# f(x) = x  (identity).  The derivative is a constant 1, so the error signal
# passes through the activation untouched and the loss surface stays smooth.
# A step function would be flat everywhere with an undefined jump at 0, so its
# derivative is 0 (or undefined) and gradient descent would have no slope to follow.
#------------------------------------------------------------------------
def activation_function(weighted_sum):
    return weighted_sum


#------------------------------------------------------------------------
# A 3-input perceptron: dot product of the weight vector and the input
# vector, passed through the activation function.
#------------------------------------------------------------------------
def perceptron(weights, inputs):
    """
    Computes the output of a perceptron given weights and inputs.

    :param weights: List of weights for the perceptron.
    :param inputs: List of inputs to the perceptron.
    :return: Output of the perceptron (continuous value near 1 or 0).
    """
    if len(weights) != len(inputs):
        raise ValueError("Weights and inputs must have the same length.")

    # Weighted sum: w1*x1 + w2*x2 + w3*x3
    weighted_sum = 0.0
    for weight, value in zip(weights, inputs):
        weighted_sum += weight * value

    activate = activation_function(weighted_sum)
    if "perceptron" in verbose:
        print(f"Perceptron: Inputs: {inputs}, Weights: {weights}, Weighted sum: {weighted_sum}, Activate: {activate}")
    return activate


#------------------------------------------------------------------------
# Squared Error part of the Mean Squared Error (MSE)
#------------------------------------------------------------------------
def squared_error(expected, actual):
    se = (expected - actual) ** 2
    return se


#------------------------------------------------------------------------
# Test the weights on a single sample of the training set
#------------------------------------------------------------------------
def test_perceptron(weights, inputs, expected):
    """
    Tests the perceptron with given weights and inputs, returning the Squared Error (SE).

    :param weights: List of weights for the perceptron.
    :param inputs: List of inputs to the perceptron.
    :param expected: Expected output for the given inputs.
    :return: Squared Error (SE) between expected and actual output.
    """
    actual = perceptron(weights, inputs)

    se = squared_error(expected, actual)
    if "test" in verbose:
        print(f"Test: Expected: {expected}, Actual: {actual}, SE: {se}")
    return se


#------------------------------------------------------------------------
# Test the weights across the entire training set
#------------------------------------------------------------------------
def batch_test_perceptron(weights, training_data = test_function_training_data):
    results = []
    for inputs, expected in training_data:
        squared_error = test_perceptron(weights, inputs, expected)
        results.append((inputs, expected, squared_error))

    # Mean Squared Error (MSE) - average of all squared errors
    batch_mse = sum(result[2] for result in results) / len(results)
    return batch_mse


#------------------------------------------------------------------------
# Use this function to experiment with brute force training
#------------------------------------------------------------------------
def find_weights_using_brute_force(weight_range, learning_rate, training_data = test_function_training_data):
    epochs = 0
    for w1 in np.arange(weight_range[0], weight_range[1], learning_rate):
        for w2 in np.arange(weight_range[0], weight_range[1], learning_rate):
            for w3 in np.arange(weight_range[0], weight_range[1], learning_rate):
                epochs += 1
                weights = [w1, w2, w3]
                mse = batch_test_perceptron(weights, training_data=training_data)
                if "brute_force" in verbose:
                    print(f"Epoch {epochs}: Weights: {weights}, MSE: {mse}")
                if mse < 0.005:
                    print(f"Found weights: {weights} after {epochs} epochs with MSE: {mse}")
                    return weights, epochs
    print(f"No suitable weights found after {epochs} epochs.")
    return None, epochs


#------------------------------------------------------------------------
# Use this function to experiment with random search for weights
#------------------------------------------------------------------------
def find_weights_using_random_search(max_epochs=10000):
    epochs = 0
    num_inputs = 3  # Number of inputs to the perceptron
    best_weights = None
    best_mse = float('inf')
    while True:
        epochs += 1
        weights = [random.uniform(-1, 1) for _ in range(num_inputs)]
        mse = batch_test_perceptron(weights)
        if mse < best_mse:          # track the best guess seen so far
            best_mse = mse
            best_weights = weights
        if "random_search" in verbose:
            print(f"Epoch {epochs}: Weights: {weights}, MSE: {mse}")
        if mse < 0.005:  # If MSE is low enough, we consider it a success
            print(f"Found weights after {epochs} epochs: {weights} with MSE: {mse}")
            return weights, mse, epochs
        if epochs >= max_epochs:
            print(f"Reached maximum epochs ({max_epochs}) without finding suitable weights. "
                  f"Best MSE: {best_mse} with weights: {best_weights}")
            return None, best_mse, epochs


#------------------------------------------------------------------------
# no derivative batch gradient estimation
# are we walking uphill or downhill
# adjust the offset slightly up and down, compute the loss,
# and see which direction (up or down) reduces the loss.
#------------------------------------------------------------------------
def batch_gradient_estimation(weights, training_rate, training_data = test_function_training_data):
    """
    Estimates the gradient for each weight by adjusting the weights slightly up and down.

    :param weights: List of weights for the perceptron.
    :param training_data: Training data to test the perceptron.
    :param training_rate: Step size for adjusting weights.
    :return: List of gradients for each weight.
    """
    gradients = []
    if "gradient1" in verbose:
        print(f"Calculating gradients for weights: {weights} with training rate: {training_rate}")

    for i in range(len(weights)):
        # Adjust the weight slightly up and down
        weights_up = weights[:]
        weights_down = weights[:]
        weights_up[i] += training_rate
        weights_down[i] -= training_rate

        mse_up = batch_test_perceptron(weights_up, training_data=training_data)
        mse_down = batch_test_perceptron(weights_down, training_data=training_data)

        gradient = (mse_up - mse_down) / (2 * training_rate)  # Estimate the gradient
        gradients.append(gradient)

        if "gradient2" in verbose:
            print(f"Weight {i}: Up MSE: {mse_up}, Down MSE: {mse_down}, Gradient: {gradient}")

    return gradients


#------------------------------------------------------------------------
# Batch gradient descent training loop, wrapped so it can be called with
# different learning rates and training sets.
#------------------------------------------------------------------------
def find_weights_using_gradient_descent(training_rate, weights=None, max_epochs=10000,
                                        target_mse=0.005,
                                        training_data=test_function_training_data,
                                        show_progress=False):
    """
    Trains the perceptron with batch gradient descent.

    :return: (weights, mse, epochs, history) where history is the MSE per epoch.
    """
    if weights is None:
        weights = [random.uniform(-1, 1) for _ in range(3)]
    weights = list(weights)

    epochs = 0
    history = []
    while True:
        epochs += 1

        # Compute the Loss over the entire training set with the current weights
        mse_of_all_samples_using_current_weights = batch_test_perceptron(weights, training_data=training_data)
        history.append(mse_of_all_samples_using_current_weights)
        if show_progress:
            print(f"Epoch {epochs}: Weights: {weights}, MSE: {mse_of_all_samples_using_current_weights}")

        # Stop if the MSE is low enough or the maximum number of iterations is reached
        if mse_of_all_samples_using_current_weights < target_mse:
            break
        if epochs >= max_epochs:
            break
        if not np.isfinite(mse_of_all_samples_using_current_weights):
            break   # the learning rate diverged

        # Measure the gradient for each weight by adjusting the offset slightly up and down
        gradients = batch_gradient_estimation(weights, training_rate, training_data=training_data)

        # Update weights: weight = weight - learning_rate * gradient
        for i in range(len(weights)):
            weights[i] = weights[i] - training_rate * gradients[i]

    return weights, history[-1], epochs, history


#------------------------------------------------------------------------
#------------------------------------------------------------------------
#------------------------------------------------------------------------
#------------------------------------------------------------------------

# Test the perceptron and acivation function with some know good weights
if 0: # Set to one to test your perceptron and activation function
    verbose = "test"  # Enable verbose output for perceptron and test functions
    weights = [0.8999999999999995, -2.220446049250313e-16, 0.09999999999999964]
    batch_test_perceptron(weights)
    print()
    weights = [0.9498386580831919, -0.04052028630978577, 0.004611405977543281]
    batch_test_perceptron(weights)
    print()
    weights = [0.92758834748299, 0.052563750418611166, -0.002519118520321495]
    batch_test_perceptron(weights)
    print()
    verbose = ""

if __name__ == "__main__":

    random.seed(570)   # reproducible results for the report

    #------------------------------------------------------------------------
    # Experiment with step size and brute force search for weights
    # What is the impact of training size when searching for weights?
    #------------------------------------------------------------------------
    print()
    print("=" * 78)
    print("Experiment with step size and brute force search for weights")
    print("=" * 78)
    for weight_range in [(-1, 1), (-2, 2)]:
        for learning_rate in [0.5, 0.25, 0.2, 0.1, 0.05]:
            span = weight_range[1] - weight_range[0]
            grid = int(round(span / learning_rate))
            print(f"\nRange {weight_range}, step size {learning_rate} "
                  f"({grid} values per weight, {grid ** 3:,} total combinations):")
            find_weights_using_brute_force(weight_range, learning_rate)

    # Show how fast the brute force search space grows as the step size shrinks
    print("\nSize of the brute force search space over the range (-1, 1):")
    print(f"{'Step size':>10} {'Values/weight':>15} {'Combinations':>18}")
    for step in [0.5, 0.25, 0.2, 0.1, 0.05, 0.01, 0.001]:
        grid = int(round(2 / step))
        print(f"{step:>10} {grid:>15} {grid ** 3:>18,}")

    # Brute force on the XOR data set
    print()
    print("-" * 78)
    print("Brute force search on the XOR data set")
    print("-" * 78)
    for learning_rate in [0.2, 0.1, 0.05]:
        print(f"\nRange (-1, 1), step size {learning_rate}, XOR data:")
        find_weights_using_brute_force((-1, 1), learning_rate, training_data=xor_training_data)
    print(f"\nBest possible MSE for XOR with a single perceptron: "
          f"{batch_test_perceptron([0.0, 0.0, 0.5], training_data=xor_training_data):.4f} "
          f"(weights [0, 0, 0.5] - predicts 0.5 for every sample)")

    #------------------------------------------------------------------------
    # Can you get the perceptron to train if we just try random weights?
    #------------------------------------------------------------------------
    print()
    print("=" * 78)
    print("Experiment with random weights (10 calls)")
    print("=" * 78)
    random_results = []
    for call in range(1, 11):
        print(f"\nCall {call}:")
        found, mse, epochs = find_weights_using_random_search(max_epochs=10000)
        random_results.append((call, found is not None, mse, epochs))

    print("\nSummary of the 10 random search calls:")
    print(f"{'Call':>5} {'Success':>9} {'Final/Best MSE':>16} {'Epochs':>9}")
    for call, success, mse, epochs in random_results:
        print(f"{call:>5} {str(success):>9} {mse:>16.6f} {epochs:>9}")
    print(f"Lowest MSE across all calls: {min(r[2] for r in random_results):.6f}")

    #------------------------------------------------------------------------
    # Calculate the weights for the perceptron using Batch Gradient Descent
    # Batch Gradient Descent: Updates weights after computing the gradient
    # over the entire training set.
    #------------------------------------------------------------------------
    print()
    print("=" * 78)
    print("Calculate the weights for the perceptron using Batch Gradient Descent")
    print("=" * 78)

    verbose = ""

    # Initialize weights with random values
    start_weights = [random.uniform(-1, 1) for _ in range(3)]
    print(f"Starting weights: {start_weights}\n")

    # A single, fully traced run at a learning rate of 0.1
    weights, mse, epochs, history = find_weights_using_gradient_descent(
        training_rate=0.1, weights=start_weights, show_progress=True)

    # The final parameters are your optimized values.
    print(f"Current Weights: {weights}, MSE: {mse}, training epochs: {epochs}")

    # Experiment with learning rates, all from the same starting weights
    print()
    print("-" * 78)
    print("Batch gradient descent: learning rate experiment")
    print("-" * 78)
    print(f"{'Learning rate':>14} {'Epochs':>9} {'Final MSE':>14}  Final weights")
    for training_rate in [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5]:
        w, m, e, _ = find_weights_using_gradient_descent(
            training_rate=training_rate, weights=start_weights, max_epochs=10000)
        rounded = [round(v, 4) for v in w]
        print(f"{training_rate:>14} {e:>9} {m:>14.6f}  {rounded}")

    # Batch gradient descent on XOR
    print()
    print("-" * 78)
    print("Batch gradient descent on the XOR data set (learning rate 0.1)")
    print("-" * 78)
    w, m, e, _ = find_weights_using_gradient_descent(
        training_rate=0.1, weights=start_weights, max_epochs=10000,
        training_data=xor_training_data)
    print(f"Final weights: {[round(v, 4) for v in w]}, MSE: {m:.6f}, epochs: {e}")
