import numpy as np

class Model:
    def __init__(self, layer_sizes, activation, activation_):
        """
        layer_sizes: dict, e.g., {"input":1, "hidden1":5, "hidden2":4, "output":1}
        activation: activation function for hidden layers
        activation_: derivative of activation function
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.activation_ = activation_
        self.param = {}
        keys = list(layer_sizes.keys())
        
        # Initialize weights and biases dynamically
        for i in range(len(keys)-1):
            in_size = layer_sizes[keys[i]]
            out_size = layer_sizes[keys[i+1]]
            self.param[f"w{i+1}"] = np.random.randn(out_size, in_size) * np.sqrt(1 / in_size)
            self.param[f"b{i+1}"] = np.zeros((out_size, 1))
            
    def forward(self, x):
        a = x
        cache = {"a0": x}
        L = len(self.param)//2
        
        for l in range(1, L):
            z = np.dot(self.param[f"w{l}"], a) + self.param[f"b{l}"]
            a = self.activation(z)
            cache[f"z{l}"] = z
            cache[f"a{l}"] = a
            
        # Output layer (linear)
        zL = np.dot(self.param[f"w{L}"], a) + self.param[f"b{L}"]
        aL = zL
        cache[f"z{L}"] = zL
        cache[f"a{L}"] = aL
        return aL, cache

    def backward(self, y_train, cache, alpha=0.01):
        L = len(self.param)//2
        m = y_train.shape[1]
        grads = {}
        
        # Output layer
        aL = cache[f"a{L}"]
        dz = aL - y_train
        grads[f"dw{L}"] = (1/m) * np.dot(dz, cache[f"a{L-1}"].T)
        grads[f"db{L}"] = (1/m) * np.sum(dz, axis=1, keepdims=True)
        da_prev = np.dot(self.param[f"w{L}"].T, dz)
        
        # Hidden layers
        for l in reversed(range(1, L)):
            dz = da_prev * self.activation_(cache[f"z{l}"])
            a_prev = cache[f"a{l-1}"]
            grads[f"dw{l}"] = (1/m) * np.dot(dz, a_prev.T)
            grads[f"db{l}"] = (1/m) * np.sum(dz, axis=1, keepdims=True)
            if l > 1:
                da_prev = np.dot(self.param[f"w{l}"].T, dz)
                
        # Update parameters
        for l in range(1, L+1):
            self.param[f"w{l}"] -= alpha * grads[f"dw{l}"]
            self.param[f"b{l}"] -= alpha * grads[f"db{l}"]



    def train(self, x_train, y_train, epochs=5000, alpha=0.01, print_every=500):
        for epoch in range(epochs):
            aL, cache = self.forward(x_train)
            self.backward(y_train, cache, alpha)
            
            if (epoch+1) % print_every == 0 or epoch == 0:
                y_pred = aL.flatten()
                mu = np.mean(y_pred - y_train.flatten())
                mse = np.mean((y_pred - y_train.flatten())**2)
                r2 = 1 - np.sum((y_pred - y_train.flatten())**2) / np.sum((y_train.flatten() - np.mean(y_train.flatten()))**2)
                print(f"Epoch {epoch+1}/{epochs} | Loss (mean error): {mu:.4f}, MSE: {mse:.6f}, R²: {r2:.4f}")
            
    
    def predict(self, x):
        aL, _ = self.forward(x)
        return aL.flatten()


class RandomSynapticFeedbackModel:
    def __init__(self, layer_sizes, activation, activation_):
        """
        Implements Feedback Alignment (Lillicrap et al., 2016)
        -----------------------------------------------------
        layer_sizes : dict 
            Example: {"input": 1, "hidden1": 5, "hidden2": 4, "output": 1}
        activation : callable 
            Activation function for hidden layers (e.g., tanh, sigmoid, relu)
        activation_ : callable 
            Derivative of activation function
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.activation_ = activation_
        self.param = {}
        self.feedback = {}
        
        keys = list(layer_sizes.keys())
        L = len(keys) - 1
        
        # Forward weights initialization (same as normal model)
        for i in range(L):
            in_size = layer_sizes[keys[i]]
            out_size = layer_sizes[keys[i + 1]]
            self.param[f"w{i+1}"] = np.random.randn(out_size, in_size) * np.sqrt(1 / in_size)
            self.param[f"b{i+1}"] = np.zeros((out_size, 1))
        
        # Fixed random feedback matrices B for feedback alignment
        for i in range(1, L):
            # B_i maps error from layer (i+1) -> layer (i)
            out_size = layer_sizes[keys[i + 1]]  # downstream
            in_size = layer_sizes[keys[i]]       # current layer
            self.feedback[f"B{i}"] = np.random.randn(in_size, out_size) * np.sqrt(1 / out_size)

    def forward(self, x):
        """Forward pass (same as standard model)"""
        a = x
        cache = {"a0": x}
        L = len(self.param) // 2
        
        for l in range(1, L):
            z = np.dot(self.param[f"w{l}"], a) + self.param[f"b{l}"]
            a = self.activation(z)
            cache[f"z{l}"] = z
            cache[f"a{l}"] = a
        
        # Linear output layer
        zL = np.dot(self.param[f"w{L}"], a) + self.param[f"b{L}"]
        aL = zL
        cache[f"z{L}"] = zL
        cache[f"a{L}"] = aL
        return aL, cache

    def backward(self, y_train, cache, alpha=0.01):
        """Backward pass using Feedback Alignment (fixed random feedback)"""
        L = len(self.param) // 2
        m = y_train.shape[1]
        grads = {}

        # Output layer (same as normal backprop)
        aL = cache[f"a{L}"]
        dz = aL - y_train
        grads[f"dw{L}"] = (1/m) * np.dot(dz, cache[f"a{L-1}"].T)
        grads[f"db{L}"] = (1/m) * np.sum(dz, axis=1, keepdims=True)
        
        # Random feedback used instead of Wᵀ
        da_prev = np.dot(self.feedback[f"B{L-1}"], dz)

        # Hidden layers
        for l in reversed(range(1, L)):
            dz = da_prev * self.activation_(cache[f"z{l}"])
            a_prev = cache[f"a{l-1}"]
            grads[f"dw{l}"] = (1/m) * np.dot(dz, a_prev.T)
            grads[f"db{l}"] = (1/m) * np.sum(dz, axis=1, keepdims=True)

            if l > 1:
                # Feedback alignment: use random fixed B instead of Wᵀ
                da_prev = np.dot(self.feedback[f"B{l-1}"], dz)
        
        # Parameter updates
        for l in range(1, L + 1):
            self.param[f"w{l}"] -= alpha * grads[f"dw{l}"]
            self.param[f"b{l}"] -= alpha * grads[f"db{l}"]

    def train(self, x_train, y_train, epochs=5000, alpha=0.01, print_every=500):
        for epoch in range(epochs):
            aL, cache = self.forward(x_train)
            self.backward(y_train, cache, alpha)

            if (epoch + 1) % print_every == 0 or epoch == 0:
                y_pred = aL.flatten()
                mu = np.mean(y_pred - y_train.flatten())
                mse = np.mean((y_pred - y_train.flatten()) ** 2)
                r2 = 1 - np.sum((y_pred - y_train.flatten()) ** 2) / np.sum((y_train.flatten() - np.mean(y_train.flatten())) ** 2)
                print(f"Epoch {epoch+1}/{epochs} | Loss (mean error): {mu:.4f}, MSE: {mse:.6f}, R²: {r2:.4f}")

    def predict(self, x):
        aL, _ = self.forward(x)
        return aL.flatten()
