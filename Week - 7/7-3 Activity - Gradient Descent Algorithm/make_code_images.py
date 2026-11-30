"""Renders the key functions as code screenshots for the report appendix."""
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import ImageFormatter

SNIPPETS = {
    "code1_perceptron.png": '''def activation_function(weighted_sum):
    return weighted_sum                     # linear (identity) activation


def perceptron(weights, inputs):
    if len(weights) != len(inputs):
        raise ValueError("Weights and inputs must have the same length.")

    # Weighted sum: w1*x1 + w2*x2 + w3*x3
    weighted_sum = 0.0
    for weight, value in zip(weights, inputs):
        weighted_sum += weight * value

    activate = activation_function(weighted_sum)
    return activate


def squared_error(expected, actual):
    se = (expected - actual) ** 2
    return se


def test_perceptron(weights, inputs, expected):
    actual = perceptron(weights, inputs)
    se = squared_error(expected, actual)
    return se


def batch_test_perceptron(weights, training_data=test_function_training_data):
    results = []
    for inputs, expected in training_data:
        squared_error = test_perceptron(weights, inputs, expected)
        results.append((inputs, expected, squared_error))

    # Mean Squared Error (MSE) - average of all squared errors
    batch_mse = sum(result[2] for result in results) / len(results)
    return batch_mse
''',

    "code2_gradient.png": '''def batch_gradient_estimation(weights, training_rate,
                              training_data=test_function_training_data):
    gradients = []

    for i in range(len(weights)):
        # Adjust the weight slightly up and down
        weights_up = weights[:]
        weights_down = weights[:]
        weights_up[i]   += training_rate
        weights_down[i] -= training_rate

        mse_up   = batch_test_perceptron(weights_up,   training_data=training_data)
        mse_down = batch_test_perceptron(weights_down, training_data=training_data)

        gradient = (mse_up - mse_down) / (2 * training_rate)   # central difference
        gradients.append(gradient)

    return gradients
''',

    "code3_descent.png": '''def find_weights_using_gradient_descent(training_rate, weights=None,
                                        max_epochs=10000, target_mse=0.005,
                                        training_data=test_function_training_data,
                                        show_progress=False):
    if weights is None:
        weights = [random.uniform(-1, 1) for _ in range(3)]   # random start
    weights = list(weights)

    epochs = 0
    history = []
    while True:
        epochs += 1

        # 1. Compute the loss over the ENTIRE training set
        mse_of_all_samples_using_current_weights = batch_test_perceptron(
            weights, training_data=training_data)
        history.append(mse_of_all_samples_using_current_weights)

        # 2. Stop when the loss is low enough or the epoch cap is reached
        if mse_of_all_samples_using_current_weights < target_mse:
            break
        if epochs >= max_epochs:
            break
        if not np.isfinite(mse_of_all_samples_using_current_weights):
            break                                   # the learning rate diverged

        # 3. Measure the gradient for every weight
        gradients = batch_gradient_estimation(weights, training_rate,
                                              training_data=training_data)

        # 4. Update weights: weight = weight - learning_rate * gradient
        for i in range(len(weights)):
            weights[i] = weights[i] - training_rate * gradients[i]

    return weights, history[-1], epochs, history
''',
}

for name, code in SNIPPETS.items():
    fmt = ImageFormatter(
        font_name="Consolas", font_size=22, line_numbers=True,
        line_number_bg="#f2f1ec", line_number_fg="#9a9992",
        line_number_separator=False, line_number_pad=10,
        style="friendly", image_pad=18,
    )
    with open(name, "wb") as fh:
        fh.write(highlight(code, PythonLexer(), fmt))
    print("wrote", name)
