"""
Pixel Coordinate Regression using Deep Learning
Author: Aditya Srivastava
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam


np.random.seed(42)
tf.random.set_seed(42)


def generate_dataset(num_samples=10000, img_size=50):
    """Generate synthetic dataset."""
    X = []
    y = []

    for _ in range(num_samples):
        image = np.zeros((img_size, img_size), dtype=np.float32)

        x_coord = np.random.randint(0, img_size)
        y_coord = np.random.randint(0, img_size)

        image[x_coord, y_coord] = 255.0

        X.append(image.flatten())
        y.append([x_coord, y_coord])

    X = np.array(X) / 255.0
    y = np.array(y)

    return X, y


def build_model(input_dim=2500):
    """Build regression model."""
    model = Sequential([
        Dense(512, activation="relu", input_shape=(input_dim,)),
        Dense(128, activation="relu"),
        Dense(2, activation="linear")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    return model


def plot_training_history(history):
    """Plot training and validation loss."""
    plt.figure()
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.show()


def plot_predictions(y_true, y_pred):
    """Plot true vs predicted coordinates."""
    plt.figure()
    plt.scatter(y_true[:, 0], y_true[:, 1], label="True", alpha=0.5)
    plt.scatter(y_pred[:, 0], y_pred[:, 1], label="Predicted", alpha=0.5)
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.title("True vs Predicted Pixel Coordinates")
    plt.legend()
    plt.show()


def show_sample_predictions(X_test, y_test, y_pred,
                            img_size=50, num_samples=5):
    """Visualize sample predictions."""
    for i in range(num_samples):
        image = X_test[i].reshape(img_size, img_size)

        plt.figure()
        plt.imshow(image, cmap="gray")
        plt.title(
            f"True: {y_test[i]} | Pred: {np.round(y_pred[i], 2)}"
        )
        plt.axis("off")
        plt.show()


def main():
    """Main execution pipeline."""
    print("Generating dataset...")
    X, y = generate_dataset(num_samples=10000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Building model...")
    model = build_model()
    model.summary()

    print("Training model...")
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=30,
        batch_size=64,
        verbose=1
    )

    print("Evaluating model...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test MSE: {test_loss:.4f}")
    print(f"Test MAE: {test_mae:.4f}")

    print("Making predictions...")
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, 49)

    plot_training_history(history)
    plot_predictions(y_test, y_pred)
    show_sample_predictions(X_test, y_test, y_pred)


if __name__ == "__main__":
    main()
