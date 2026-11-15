from pathlib import Path

from aim import Run
from dataset_pipeline import compute_accuracy, load_dataset, split_data
from model_mlp import Network, get_parameters, get_state_dict, load_json, log_loss, save_model
from normalisation import STATS_PATH, fit_normalisation, save_normalisation, transform
from plot import plot_series

from dlf.optimizer import GD, Optimizer
from dlf.tensor import Tensor


def evaluate(model: Network, X: Tensor, Y: Tensor) -> tuple[float, float]:
    prediction = model(X)
    loss = log_loss(Y, prediction)
    accuracy = compute_accuracy(Y.data, prediction.data)
    return loss.data.item(), accuracy


def train(model: Network, optimizer: Optimizer, X: Tensor, Y: Tensor, batch_size: int) -> None:
    for element in range(0, len(X.data), batch_size):
        X_batch = X[element : element + batch_size]
        Y_batch = Y[element : element + batch_size]
        Prediction_tensor = model(X_batch)
        loss = log_loss(Y_batch, Prediction_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def fit(model: Network, optimizer: Optimizer, data: dict, epochs: int, batch_size: int, run: Run | None = None) -> dict:
    """
    what are good methods to fit ?
    i think this is where we should implement early stopping
    """
    X_train, Y_train = data["train"]
    X_validation, Y_validation = data["validation"]
    metrics = {"validation_loss": [], "train_loss": [], "train_accuracy": [], "validation_accuracy": []}

    for epoch in range(epochs):
        train(model, optimizer, X_train, Y_train, batch_size)
        train_loss, train_accuracy = evaluate(model, X_train, Y_train)
        metrics["train_loss"].append(train_loss)
        metrics["train_accuracy"].append(train_accuracy)

        validation_loss, validation_accuracy = evaluate(model, X_validation, Y_validation)
        metrics["validation_loss"].append(validation_loss)
        metrics["validation_accuracy"].append(validation_accuracy)

        print(f"Epoch {epoch + 1}/{epochs} | train loss: {train_loss:.4f} | validation loss: {validation_loss:.4f} | train acc = {train_accuracy:.2f}% | validation acc = {validation_accuracy:.2f}%")
        if run:
            run.track(train_loss, name="train_loss")
            run.track(train_accuracy, name="train_accuracy")
            run.track(validation_loss, name="validation_loss")
            run.track(validation_accuracy, name="validation_accuracy")
    return metrics


if __name__ == "__main__":
    output_file = "mlp.safetensors"

    config = load_json("config.json")

    # Architecture
    layers_sizes = config["layers"]
    seed = config["seed"]

    # Parameters
    weight_decay = config["weight_decay"]
    learning_rate = config["learning_rate"]
    epochs = config["epochs"]
    # caution with small batch_size resulting in log of 0 or divided by zero
    # also more subject to outlier in the batch
    # while big batch, having multiple examples and meaning them will result in a small step toward the truth
    batch_size = config["batch_size"]

    train_path, valid_path = split_data(seed=seed)
    X_train, Y_train = load_dataset(train_path)
    X_validation, Y_validation = load_dataset(valid_path)
    print(f"X {train_path} shape: {X_train.shape}, {Y_train.shape}")

    # Normalisation
    mean, std = fit_normalisation(X_train)
    X_train = transform(X_train, mean, std)
    X_validation = transform(X_validation, mean, std)
    save_normalisation(mean, std, STATS_PATH)

    for lr in learning_rate:
        run = Run()
        run.name = f"lr={lr}"
        run["hparams"] = config
        data = {"train": (Tensor(X_train), Tensor(Y_train)), "validation": (Tensor(X_validation), Tensor(Y_validation))}

        model = Network(layers_sizes, X_train.shape[1])

        params = get_parameters(model)
        print(f"Optimizer is tracking {len(params)} parameters from {layers_sizes=}")

        optimizer = GD(get_parameters(model), lr, weight_decay=weight_decay)

        metrics = fit(model, optimizer, data, epochs, batch_size, run)

    plot_series([("train", metrics["train_accuracy"]), ("validation", metrics["validation_accuracy"])], "Accuracy")
    plot_series([("train", metrics["train_loss"]), ("validation", metrics["validation_loss"])], "Loss")

    save_model(get_state_dict(model), output_file)
