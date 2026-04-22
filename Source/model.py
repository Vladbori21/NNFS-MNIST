import numpy as np


class Layer_Dense:

    def __init__(
        self,
        n_inputs,
        n_neurons,
        weight_regularizer_l1=0.,
        bias_regularizer_l1=0.,
        weight_regularizer_l2=0.,
        bias_regularizer_l2=0.,
    ):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        self.weight_regularizer_l1 = weight_regularizer_l1
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)

        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1

        if self.bias_regularizer_l1 > 0:
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1
            self.dbiases += self.bias_regularizer_l1 * dL1

        if self.weight_regularizer_l2 > 0:
            self.dweights += self.weight_regularizer_l2 * 2 * self.weights

        if self.bias_regularizer_l2 > 0:
            self.dbiases += self.bias_regularizer_l2 * 2 * self.biases


class Layer_Linear:

    def forward(self, inputs):
        self.output = inputs


class Activation_ReLU:

    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs.copy()
        self.output[inputs <= 0] = 0

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0


class SoftMax_CrossEntropy:

    def remember_trainable_layers(self, layers):
        self.trainable_layers = layers

    def forward(self, inputs, y_true):

        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)

        samples = len(y_true)

        if len(y_true.shape) == 1:
            correct_confidences = self.output[range(samples), y_true]
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(self.output * y_true, axis=1)

        correct_confidences_clipped = np.clip(correct_confidences, 1e-7, 1 - 1e-7)
        log_likelihood = -np.log(correct_confidences_clipped)
        data_loss = np.mean(log_likelihood)

        regularization_loss = 0.
        for layer in self.trainable_layers:
            if layer.weight_regularizer_l1 > 0:
                regularization_loss += layer.weight_regularizer_l1 * np.sum(
                    np.abs(layer.weights)
                )

        if layer.bias_regularizer_l1 > 0:
            regularization_loss += layer.bias_regularizer_l1 * np.sum(
                np.abs(layer.biases)
            )

        if layer.weight_regularizer_l2 > 0:
            regularization_loss += layer.weight_regularizer_l2 * np.sum(
                layer.weights**2
            )

        if layer.bias_regularizer_l2 > 0:
            regularization_loss += layer.bias_regularizer_l2 * np.sum(layer.biases**2)

        return data_loss, regularization_loss

    def backward(self, y_true):
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)

        samples = len(self.output)
        self.dinputs = self.output.copy()
        self.dinputs[range(samples), y_true] -= 1
        self.dinputs /= samples


class Adam:

    def __init__(self):
        self.iteration = 1

    def forward(self, layer, learning_rate=0.01, beta_1=0.9, beta_2=0.99, epsilon=1e-7):
        if not hasattr(layer, "weight_cache"):
            layer.weight_cache = 0
        if not hasattr(layer, "bias_cache"):
            layer.bias_cache = 0
        if not hasattr(layer, "weight_momentum"):
            layer.weight_momentum = 0
        if not hasattr(layer, "bias_momentum"):
            layer.bias_momentum = 0

        layer.weight_cache = (
            beta_2 * layer.weight_cache + (1 - beta_2) * layer.dweights**2
        )
        layer.weight_momentum = (
            beta_1 * layer.weight_momentum + (1 - beta_1) * layer.dweights
        )

        layer.bias_cache = beta_2 * layer.bias_cache + (1 - beta_2) * layer.dbiases**2
        layer.bias_momentum = (
            beta_1 * layer.bias_momentum + (1 - beta_1) * layer.dbiases
        )

        layer.weights -= (
            learning_rate
            / (epsilon + np.sqrt(layer.weight_cache / (1 - beta_2**self.iteration)))
            * layer.weight_momentum
            / (1 - beta_1**self.iteration)
        )
        layer.biases -= (
            learning_rate
            / (epsilon + np.sqrt(layer.bias_cache / (1 - beta_2**self.iteration)))
            * layer.bias_momentum
            / (1 - beta_1**self.iteration)
        )

    def after(self):
        self.iteration += 1


class Model:

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss=None, optimizer=None):
        self.loss = loss
        self.optimizer = optimizer

    def train(
        self,
        X,
        y,
        *,
        epochs=1,
        print_every=1,
        batch_size=None,
        learning_rate=0.01,
        beta_1=0.9,
        beta_2=0.99
    ):

        train_steps = 1

        if batch_size is not None:
            train_steps = len(X) // batch_size
            if train_steps * batch_size < len(X):
                train_steps += 1

        for epoch in range(1, epochs + 1):

            for step in range(train_steps):

                if batch_size is None:
                    batch_X = X
                    batch_y = y

                else:
                    batch_X = X[step * batch_size : (step + 1) * batch_size]
                    batch_y = y[step * batch_size : (step + 1) * batch_size]

                output = self.forward(batch_X)

                data_loss, regularization_loss = self.loss.forward(output, batch_y)
                predictions = np.argmax(self.loss.output, axis=1)
                accuracy = np.mean(predictions == batch_y)

                self.backward(batch_y)

                for layer in self.trainable_layers:
                    self.optimizer.forward(
                        layer, learning_rate=learning_rate, beta_1=beta_1, beta_2=beta_2
                    )
                self.optimizer.after()

            if not epoch % print_every:
                    print(
                        "epoch: ",
                        epoch,
                        "data_loss: ",
                        data_loss,
                        "regularization_loss: ",
                        regularization_loss,
                        "accuracy: ",
                        accuracy,
                    )

    def predict(self, X):
        output = self.forward(X)

        return np.argmax(output, axis=1)

    def finalize(self):
        self.trainable_layers = []

        self.input_layer = Layer_Linear()

        layers = len(self.layers)

        for i in range(layers):

            if i == 0:
                self.layers[i].prev = self.input_layer
                self.layers[i].next = self.layers[i + 1]
            elif i < layers - 1:
                self.layers[i].prev = self.layers[i - 1]
                self.layers[i].next = self.layers[i + 1]
            else:
                self.layers[i].prev = self.layers[i - 1]
                self.layers[i].next = self.loss

            if isinstance(self.layers[i], Layer_Dense):
                self.trainable_layers.append(self.layers[i])

        self.loss.remember_trainable_layers(self.trainable_layers)

    def forward(self, X):
        self.input_layer.forward(X)
        for layer in self.layers:
            layer.forward(layer.prev.output)
        return layer.output

    def backward(self, y_true):
        self.loss.backward(y_true)
        for layer in reversed(self.layers):
            layer.backward(layer.next.dinputs)
