// Body text of the report. Exported as a function so build_report.js can
// supply the paragraph builders.
module.exports = function (P, L, H) {

  // ── Introduction ──
  P("A perceptron multiplies each input by a weight, adds the products, and passes the total through an activation function (Rosenblatt, 1958). Training it means finding the weights that make its output match the expected output. This activity implements a three-input perceptron in Python and trains it three ways, by brute force, by random weight selection, and by batch gradient descent, on a linearly separable test function and on XOR. All three reached the target mean squared error (MSE) of 0.005 on the separable data, but the work they needed differed by nearly two orders of magnitude.");

  // ── Coding the Perceptron ──
  H("Coding the Perceptron");
  P("The perceptron function multiplies each of the three inputs by its weight, sums the products, and returns the activation of that sum (Figure 1). Then squared_error() squares the difference between expected and actual output, test_perceptron() applies that to one sample, and batch_test_perceptron() averages those errors into a single MSE. All three algorithms score weights through that one function, so an epoch here means one evaluation of the full training set.");

  L("Why a linear activation function instead of a step function. ",
    "The linear activation returns the weighted sum unchanged, so f(x) = x and its derivative is a constant 1, which makes the MSE vary smoothly as the weights change. A step function returns only 0 or 1; its derivative is 0 everywhere it is defined and undefined at the threshold, turning the MSE into a flat staircase where small weight changes usually produce no change in error at all. Gradient descent measures a slope and walks down it, and a step function supplies none (Rumelhart et al., 1986). The trade-off is that the output never lands exactly on 1 or 0, returning values such as 0.95 and 0.04, so every method here stops on an MSE threshold.");

  // ── Brute force ──
  H("Learning Rate While Brute Force Training");
  P("Brute force walks a three-dimensional grid of weights and tests every combination. The weight_range argument sets the span of the grid and learning_rate sets the spacing between grid points, so here the learning rate is really a step size. I tested the ranges -1 to 1 and -2 to 2 at steps of 0.5, 0.25, 0.2, 0.1, and 0.05 (Figure 4). Over the range -1 to 1, the three coarsest steps exhausted the whole grid, 64, 512, and 1,000 weight sets, without finding anything under the threshold. A step of 0.1 succeeded after 7,812 of 8,000 sets with weights near [0.9, 0.0, 0.1] at an MSE of 0.005, and 0.05 succeeded after 61,543 of 64,000 at the same MSE.");

  P("Both stop at exactly 0.005 because the ideal weights are w1 = 1 and w2 = w3 = 0, and numpy's arange stops short of its upper bound, so 1.0 never appears on the grid. The range, not the resolution, was the binding constraint: widening it to -2 to 2 let a step of 0.5 find [1.0, 0.0, 0.0] at an MSE of 0.0 after only 421 tests. Step size itself trades resolution against cost, since halving the step multiplies the combinations by eight for three weights. Going from 0.1 to 0.01 grows the search from 8,000 combinations to 8,000,000. Epochs across the successful runs ranged from 421 to 374,283.");

  L("Training with the XOR data set. ",
    "Brute force could not train XOR. At steps of 0.2, 0.1, and 0.05 it exhausted 1,000, 8,000, and 64,000 weight sets without reaching 0.005. This is a limit of the model, not the search: a single perceptron draws one straight boundary, and the four XOR points cannot be split by any straight line (Figure 5), so the best it can do is predict 0.5 everywhere, an MSE of 0.25. Gradient descent confirmed this, converging to [0.0, 0.0, 0.5] and then running out the 10,000-epoch cap. XOR needs a hidden layer, not a better search (Minsky & Papert, 1969).");

  // ── Random search ──
  H("Training With Random Weights");
  P("The function find_weights_using_random_search() draws three weights uniformly from -1 to 1 and guesses until the MSE falls below 0.005 or it reaches 10,000 guesses. All ten calls succeeded, but the guess count ranged from 116 to 5,407 with a mean of 2,269, and the accepted MSE ranged from 0.001582 to 0.004773 (Figure 6). The lowest MSE was 0.001582, on call three after 693 guesses. Since the search stops at the first set that clears the threshold, that final MSE is random within the acceptable band rather than a measure of quality.");

  P("Random guessing is still not a usable way to select weights. Every guess is independent, so the method has no memory and no direction; it never improves, it only samples. Its success depends on how much of the space is acceptable, and with three weights roughly one guess in 2,000 lands in the target region. That fraction shrinks exponentially as weights are added, so a network with fifty weights would never stumble into a solution (Bergstra & Bengio, 2012).");

  // ── Batch gradient descent ──
  H("Training With Batch Gradient Descent");
  P("Batch gradient descent replaces searching with measuring. Each epoch computes the MSE over the entire training set, stops if it is below 0.005 or the epoch cap is reached, estimates the gradient for every weight, and updates each weight by subtracting the learning rate times its gradient (Figure 3). From the random start [-0.956, 0.885, 0.520] at a learning rate of 0.1, the perceptron trained in 61 epochs, ending at [0.8614, -0.0077, 0.0867] with an MSE of 0.004999 (Figure 8).");

  P("The same loop from the same start gave 6,129 epochs at a rate of 0.001, 613 at 0.01, 123 at 0.05, 61 at 0.1, 31 at 0.2, and 12 at 0.5. Rates of 0.8, 1.0, and 1.5 did not converge: the weights overshot the minimum by more than they started away from it and diverged to numerical overflow (Figure 7). Epoch count is roughly inversely proportional to the learning rate up to a stability limit near 0.6, past which training fails outright (LeCun et al., 1998).");

  P("Cost is where gradient descent earns its place (Figure 9). Each epoch costs seven evaluations of the training set, one for the current loss and six to probe the three weights up and down, so the 61-epoch run cost 427 evaluations and the 12-epoch run cost 84, against 7,812 for brute force and 2,269 for random search. Brute force cost also grows exponentially with the number of weights, while gradient descent adds only two probes per weight.");

  // ── Gradient estimation ──
  H("How batch_gradient_estimation() Determines the Gradient");
  P("A gradient is the vector of partial derivatives of the loss with respect to each weight. Each component answers one question: if this weight alone changes slightly, how fast does the error change? Together they point in the direction of steepest increase in error, which is why the update subtracts the gradient.");

  P("Rather than differentiating the loss symbolically, batch_gradient_estimation() measures it numerically (Figure 2). For each weight it copies the weight vector twice, adds the training rate to that weight in one copy and subtracts it in the other, scores both with batch_test_perceptron(), and divides the difference by twice the training rate. This central difference carries direction in its sign: positive means raising the weight raised the error, so the update lowers it, and negative means the reverse. The magnitude reports steepness, so weights far from their best value get larger corrections. The word batch matters because every probe runs the complete training set, so each slope reflects all eight samples at once.");

  // ── SGD ──
  H("Stochastic Gradient Descent");
  P("Stochastic gradient descent (SGD) computes a gradient from a single randomly chosen sample and updates immediately, so one pass over this eight-sample set produces eight updates instead of the one batch training makes (Ruder, 2016). Each step is noisy, because one sample is a poor estimate of the overall slope, but the steps are cheaper and the noise helps the weights escape flat regions (Bottou, 2010). Here the weights would still start random, but each pass would shuffle the samples and update after every one, following a jagged path to the same minimum.");

  L("What would have to change in the template. ",
    "First, batch_gradient_estimation() would become a single-sample version that takes the sample's inputs and expected output as arguments and scores its probes with test_perceptron(weights_up, inputs, expected) rather than batch_test_perceptron(weights_up); the probing and the central difference stay as they are. Second, the training loop would gain an inner loop that shuffles the data with random.shuffle() and calls that estimator once per sample, applying the update inside the inner loop instead of once per epoch. Third, the stopping test would still call batch_test_perceptron() once per pass, because a single sample's error is too noisy to decide convergence.");

  // ── Conclusion ──
  H("Conclusion");
  P("All three methods trained the perceptron on the separable data, and the difference between them was one of efficiency. Brute force tested 7,812 weight sets and only succeeded once the range was wide enough to contain the answer. Random search averaged 2,269 guesses and returned a different, unrepeatable answer each time. Gradient descent reached the same threshold in 61 epochs, because it measures the slope and moves rather than sampling. XOR then showed that no search strategy compensates for the wrong model.");
};
