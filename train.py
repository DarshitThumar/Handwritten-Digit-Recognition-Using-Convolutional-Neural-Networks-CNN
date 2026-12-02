# Data preparation, CNN architecture, training, and evaluation.
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

os.makedirs("models", exist_ok=True)
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def generate_synthetic_non_digits(num_samples: int) -> np.ndarray:
    """Generates non-digit images: random shapes, lines, grids, and noise."""
    samples = np.zeros((num_samples, 28, 28), dtype=np.uint8)
    for i in range(num_samples):
        img = np.zeros((28, 28), dtype=np.uint8)
        choice = i % 4
        if choice == 0:
            # Random noise / textures
            img = np.random.randint(0, 256, (28, 28), dtype=np.uint8)
            img = cv2.GaussianBlur(img, (3, 3), 0)
        elif choice == 1:
            # Filled rectangles / polygons
            pt1 = (np.random.randint(2, 12), np.random.randint(2, 12))
            pt2 = (np.random.randint(15, 26), np.random.randint(15, 26))
            cv2.rectangle(img, pt1, pt2, 255, -1)
        elif choice == 2:
            # Cross-hatched / multi-line clutter
            for _ in range(np.random.randint(4, 8)):
                p1 = tuple(np.random.randint(0, 28, 2))
                p2 = tuple(np.random.randint(0, 28, 2))
                cv2.line(img, p1, p2, 255, np.random.randint(1, 3))
        else:
            # Solid filled circle / blob
            center = (np.random.randint(8, 20), np.random.randint(8, 20))
            radius = np.random.randint(5, 11)
            cv2.circle(img, center, radius, 255, -1)
        samples[i] = img
    return samples


def load_and_prepare_dataset():
    """Loads MNIST (classes 0-9) and adds Class 10 (Non-Digit OOD examples)."""
    (x_train_m, y_train_m), (x_test_m, y_test_m) = tf.keras.datasets.mnist.load_data()
    (x_train_f, _), (x_test_f, _) = tf.keras.datasets.fashion_mnist.load_data()

    # Sample 4,000 Fashion-MNIST items + 3,000 synthetic shapes for Train Class 10
    f_idx_train = np.random.choice(len(x_train_f), 4000, replace=False)
    synth_train = generate_synthetic_non_digits(3000)
    x_train_ood = np.concatenate([x_train_f[f_idx_train], synth_train], axis=0)
    y_train_ood = np.full((len(x_train_ood),), 10, dtype=np.uint8)

    # Sample 700 Fashion-MNIST items + 500 synthetic shapes for Test Class 10
    f_idx_test = np.random.choice(len(x_test_f), 700, replace=False)
    synth_test = generate_synthetic_non_digits(500)
    x_test_ood = np.concatenate([x_test_f[f_idx_test], synth_test], axis=0)
    y_test_ood = np.full((len(x_test_ood),), 10, dtype=np.uint8)

    # Combine datasets
    x_train = np.concatenate([x_train_m, x_train_ood], axis=0)
    y_train = np.concatenate([y_train_m, y_train_ood], axis=0)

    x_test = np.concatenate([x_test_m, x_test_ood], axis=0)
    y_test = np.concatenate([y_test_m, y_test_ood], axis=0)

    # Shuffle training set
    perm = np.random.permutation(len(x_train))
    x_train, y_train = x_train[perm], y_train[perm]

    # Normalize and reshape to (N, 28, 28, 1)
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)

    return (x_train, y_train), (x_test, y_test)


def build_cnn_model(num_classes: int = 11) -> tf.keras.Model:
    """Builds a high-accuracy CNN with BatchNormalization and Dropout."""
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def evaluate_and_plot(model, history, x_test, y_test):
    """Generates classification metrics and saves training & confusion matrix plots."""
    y_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    target_names = [str(i) for i in range(10)] + ["Non-Digit (10)"]
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, digits=4)

    print(f"\nOverall Test Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report (Precision, Recall, F1-Score):")
    print(report)

    # Save report to text file
    with open("models/classification_report.txt", "w") as f:
        f.write(f"Overall Test Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)

    # Plot Training History & Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Accuracy Curve
    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Model Accuracy Across Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names, ax=axes[1]
    )
    axes[1].set_title("Confusion Matrix (Digits 0-9 + Non-Digit Rejection)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig("models/evaluation_metrics.png", dpi=300)
    print("Saved evaluation plots to models/evaluation_metrics.png")


if __name__ == "__main__":
    print("Loading and preparing 11-class dataset...")
    (x_train, y_train), (x_test, y_test) = load_and_prepare_dataset()

    model = build_cnn_model(num_classes=11)
    model.summary()

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
    )

    print("\nTraining CNN model...")
    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=12,
        validation_split=0.1,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )

    model.save("models/digit_cnn_model.keras")
    print("Model saved to models/digit_cnn_model.keras")

    evaluate_and_plot(model, history, x_test, y_test)