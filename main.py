import gzip
import struct
import numpy as np
import torch
import matplotlib.pyplot as plt

def load_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Unexpected magic number: {magic}"
        # Keep a writable NumPy copy for downstream array consumers.
        data = np.frombuffer(f.read(), dtype=np.uint8).copy()
        return data.reshape(num, rows, cols)

def load_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Unexpected magic number: {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8)

train_images = load_images("train-images-idx3-ubyte.gz")
train_labels = load_labels("train-labels-idx1-ubyte.gz")
test_images = load_images("t10k-images-idx3-ubyte.gz")
test_labels = load_labels("t10k-labels-idx1-ubyte.gz")

# Learning note: MLX is Apple's framework for tensor computation on Apple silicon.
# It is designed around unified memory; this script uses PyTorch's MPS backend instead.
# MLX alternative (kept commented out; install `mlx` and use this instead of the
# PyTorch tensor setup below if you want to experiment with MLX):
#
# import mlx.core as mx
# mx.set_default_device(mx.gpu)
# train_images_mlx = mx.array(train_images, dtype=mx.float32) / 255.0
# test_images_mlx = mx.array(test_images, dtype=mx.float32) / 255.0
# train_labels_mlx = mx.array(train_labels, dtype=mx.int32)
# test_labels_mlx = mx.array(test_labels, dtype=mx.int32)
# mx.eval(train_images_mlx, test_images_mlx, train_labels_mlx, test_labels_mlx)

if torch.backends.mps.is_available():
    print("Using MPS backend for PyTorch on Apple silicon.") # MPS stands for Metal Performance Shaders. It is Apple's framework of pre-built, GPU-accelerated compute kernels, and PyTorch uses it as a backend (device="mps") to run deep learning math on Apple Silicon (M1–M4) GPUs.
    device = torch.device("mps")
elif torch.cuda.is_available(): # definetly not available on my macbook
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# NumPy decodes the files in CPU RAM; .to(device) moves tensors to the selected device.
train_images_tensor = torch.from_numpy(train_images).to(device=device, dtype=torch.float32).div_(255.0)
test_images_tensor = torch.from_numpy(test_images).to(device=device, dtype=torch.float32).div_(255.0)
train_labels_tensor = torch.from_numpy(train_labels.astype(np.int64)).to(device)
test_labels_tensor = torch.from_numpy(test_labels.astype(np.int64)).to(device)

# Each image supplies 784 input-neuron activations (one normalized value per pixel).
train_inputs = train_images_tensor.reshape(-1, 28 * 28)
test_inputs = test_images_tensor.reshape(-1, 28 * 28)

class SigmoidNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Linear layers initialize every connection weight and neuron bias randomly.
        self.hidden_layer = torch.nn.Linear(784, 30)
        self.output_layer = torch.nn.Linear(30, 10)
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, inputs):
        hidden_activations = self.sigmoid(self.hidden_layer(inputs))
        output_activations = self.sigmoid(self.output_layer(hidden_activations))
        return output_activations

network = SigmoidNetwork().to(device)

# Before training, test the same rule: the output neuron with the largest activation
# is our guess. We number the 10 outputs 0 through 9.
with torch.no_grad():
    before_test_outputs = network(test_inputs[:100])
    before_guesses = before_test_outputs.argmax(dim=1)
    before_incorrect = (before_guesses != test_labels_tensor[:100]).nonzero(as_tuple=True)[0]

    if before_incorrect.numel() > 0:
        example_index = before_incorrect[0].item()
        print(f'Before training: Testing "{test_labels_tensor[example_index].item()}" — guess: "{before_guesses[example_index].item()}"')
    else:
        print("Before training: no incorrect guess among the first 100 test images.")

# Autograd records differentiable operations while forward() runs.
# It can then calculate partial derivatives (gradients) for every trainable weight and bias.
# Autograd does not choose the cost or change parameters; this script defines both below.
training_set = torch.utils.data.TensorDataset(train_inputs, train_labels_tensor)
training_batches = torch.utils.data.DataLoader(training_set, batch_size=64, shuffle=True)

# CrossEntropyLoss is the cost function for digit classification:
# it compares the 10 outputs with the integer label and produces one scalar cost.
# The optimizer then uses autograd gradients to reduce that cost.
cost_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(network.parameters(), lr=0.1)

# One epoch is one complete pass through all 60,000 training images.
# A mini-batch is a small group of images processed together, reducing work per update.
# Start with one epoch; 60,000 / 64 gives about 938 weight updates.
number_of_epochs = 70

for epoch in range(number_of_epochs):
    network.train()

    # Track the cost across every mini-batch so we can print one average per epoch.
    epoch_cost = 0.0
    number_of_training_images = 0

    for image_batch, label_batch in training_batches:
        # Clear gradients from the previous mini-batch before this update.
        optimizer.zero_grad()

        # Forward pass: predict 10 values for each image in this batch.
        predicted_outputs = network(image_batch)

        # Cost: how wrong are the predictions compared with the known digit labels?
        cost = cost_function(predicted_outputs, label_batch)

        # Backward pass: autograd calculates the gradient of the cost for every parameter.
        cost.backward()

        # Optimizer step: subtract a small fraction of each gradient from each parameter.
        optimizer.step()

        # Weight the batch cost by its size because the final batch may contain fewer images.
        epoch_cost += cost.item() * image_batch.size(0)
        number_of_training_images += image_batch.size(0)

    average_epoch_cost = epoch_cost / number_of_training_images

    # Print the first epoch, then every 10 epochs, to keep the output readable.
    if epoch == 0 or (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/{number_of_epochs}: average cost={average_epoch_cost:.4f}")

# Evaluate the trained network over the test set. torch.no_grad() disables gradient
# recording because we are measuring rather than training; autograd is not needed here.
network.eval()
with torch.no_grad():
    test_outputs = network(test_inputs)
    guesses = test_outputs.argmax(dim=1)
    correct_guesses = (guesses == test_labels_tensor).sum().item()
    test_accuracy = 100.0 * correct_guesses / test_labels_tensor.numel()

    # Find the first incorrect image so we can print an easy-to-read example.
    incorrect_indices = (guesses != test_labels_tensor).nonzero(as_tuple=True)[0]

    if incorrect_indices.numel() > 0:
        example_index = incorrect_indices[0].item()
        print(f'Testing "{test_labels_tensor[example_index].item()}" — guess: "{guesses[example_index].item()}"')
    else:
        print("No incorrect test-image guess found.")

    print(f"Test accuracy after {number_of_epochs} epoch: {test_accuracy:.2f}% ({correct_guesses}/{test_labels_tensor.numel()})")

print(f"train_images: {train_images.shape}, {train_images.dtype}, range=[{train_images.min()}, {train_images.max()}]")
print(f"train_labels: {train_labels.shape}, counts={dict(zip(*np.unique(train_labels, return_counts=True)))}")
print(f"test_images:  {test_images.shape}, {test_images.dtype}")
print(f"PyTorch device: {device}")
print(f"Network: 784 -> 30 -> 10 sigmoid neurons; input batch: {train_inputs.shape}")
print(f"Test output shape: {test_outputs.shape}")
print(f"Mean pixel intensity (0-1 normalized): {train_images_tensor.mean().item():.4f}")
print(f"Std pixel intensity (0-1 normalized):  {train_images_tensor.std().item():.4f}")

# Plot 20 test images in a 4x5 grid and show the network's guess for each image.
fig, axes = plt.subplots(4, 5, figsize=(10, 8))
for ax, img, actual, guess in zip(
    axes.flat,
    test_images[:20],
    test_labels_tensor[:20].detach().cpu().tolist(),
    guesses[:20].detach().cpu().tolist(),
):
    ax.imshow(img, cmap="gray")
    ax.set_title(f"Actual: {actual} | Guess: {guess}")
    ax.axis("off")
plt.tight_layout()
plt.show()