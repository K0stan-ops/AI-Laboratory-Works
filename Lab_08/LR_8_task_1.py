
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent

# Random seed
np.random.seed(42)
tf.random.set_seed(42)

# Training parameters
n_samples = 1000
batch_size = 100
num_steps = 20000
display_step = 100
learning_rate = 0.0001

# Generate input data
X_data = np.random.uniform(
    1, 10, (n_samples, 1)
).astype(np.float32)

noise = np.random.normal(
    0, 2, (n_samples, 1)
).astype(np.float32)

y_data = 2 * X_data + 1 + noise

# Initialize trainable variables
k = tf.Variable(
    tf.random.normal((1, 1)),
    name="slope"
)

b = tf.Variable(
    tf.zeros((1, 1)),
    name="bias"
)

# Stochastic gradient descent
optimizer = tf.keras.optimizers.SGD(
    learning_rate=learning_rate
)

# Define the training step
@tf.function
def train_step(X, y):
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(X, k) + b
        loss = tf.reduce_sum(
            tf.square(y - y_pred)
        )

    gradients = tape.gradient(loss, [k, b])
    optimizer.apply_gradients(
        zip(gradients, [k, b])
    )

    return loss

# Store training history
steps = []
loss_history = []
k_history = []
b_history = []

print("Lab 08 - TensorFlow linear regression")
print("Student: Gubarenko K.I., KN-23-1")
print("TensorFlow:", tf.__version__)
print("Samples:", n_samples)
print("Batch size:", batch_size)
print("Training steps:", num_steps)

# Train the model
for i in range(num_steps):
    indices = np.random.choice(
        n_samples, batch_size
    )

    X_batch = tf.convert_to_tensor(
        X_data[indices]
    )

    y_batch = tf.convert_to_tensor(
        y_data[indices]
    )

    loss = train_step(X_batch, y_batch)

    if (i + 1) % display_step == 0:
        k_val = float(k.numpy()[0, 0])
        b_val = float(b.numpy()[0, 0])
        loss_val = float(loss.numpy())

        steps.append(i + 1)
        loss_history.append(loss_val)
        k_history.append(k_val)
        b_history.append(b_val)

        print(
            f"Step {i + 1}: "
            f"Loss={loss_val:.8f}, "
            f"k={k_val:.4f}, "
            f"b={b_val:.4f}"
        )

# Final model evaluation
k_final = float(k.numpy()[0, 0])
b_final = float(b.numpy()[0, 0])

predictions = X_data * k_final + b_final

mse = np.mean(
    (y_data - predictions) ** 2
)

r2 = 1 - (
    np.sum((y_data - predictions) ** 2)
    / np.sum((y_data - y_data.mean()) ** 2)
)

print("\n=== FINAL RESULTS ===")
print("True k: 2")
print("True b: 1")
print(f"Learned k: {k_final:.6f}")
print(f"Learned b: {b_final:.6f}")
print(f"MSE: {mse:.6f}")
print(f"R2: {r2:.6f}")
print(f"Model: y = {k_final:.4f}x + {b_final:.4f}")

# Save training history
np.savetxt(
    root / "training_history.csv",
    np.column_stack([
        steps,
        loss_history,
        k_history,
        b_history
    ]),
    delimiter=",",
    header="step,loss,k,b",
    comments=""
)

# Figure 1 - Linear regression
x_line = np.linspace(1, 10, 200)

plt.figure(figsize=(9, 6))

plt.scatter(
    X_data.ravel(),
    y_data.ravel(),
    alpha=0.4,
    s=15,
    label="Training data"
)

plt.plot(
    x_line,
    2 * x_line + 1,
    "--",
    linewidth=2,
    label="True function"
)

plt.plot(
    x_line,
    k_final * x_line + b_final,
    linewidth=2,
    label="TensorFlow regression"
)

plt.xlabel("X")
plt.ylabel("Y")
plt.title("TensorFlow - Linear regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    root / "linear_regression.png",
    dpi=180
)

# Figure 2 - Loss history
plt.figure(figsize=(9, 6))
plt.plot(steps, loss_history)
plt.xlabel("Training step")
plt.ylabel("Sum of squared errors")
plt.title("TensorFlow - Training loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    root / "training_loss.png",
    dpi=180
)

# Figure 3 - Parameter convergence
plt.figure(figsize=(9, 6))

plt.plot(steps, k_history, label="Learned k")
plt.plot(steps, b_history, label="Learned b")

plt.axhline(
    2, linestyle="--", label="True k = 2"
)

plt.axhline(
    1, linestyle="--", label="True b = 1"
)

plt.xlabel("Training step")
plt.ylabel("Parameter value")
plt.title("TensorFlow - Parameter convergence")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    root / "parameter_convergence.png",
    dpi=180
)

plt.show()
