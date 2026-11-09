from pathlib import Path

from dataset_pipeline import compute_accuracy, split_data, load_dataset
from model_mlp import Network, load_json, load_model
from train_mlp import evaluate
from normalisation import load_normalisation, transform, STATS_PATH

from dlf.tensor import Tensor

if __name__ == "__main__":
    assert Path("mlp.safetensors").exists(), f"mlp.safetensors not found, run `uv run python examples/train_mlp.py` to generate it"
    assert STATS_PATH.exists(), f"{STATS_PATH} not found, run `uv run python examples/train_mlp.py` to generate it"
    assert Path("config.json").exists(), "config.json not found, you have to create it"

    train_path, valid_path = split_data()
    X_validation, Y_validation = load_dataset(valid_path)
    mean, std = load_normalisation(STATS_PATH)
    X_validation = transform(X_validation, mean, std)

    # Reconstruct the model arch
    config = load_json("config.json")
    layers_sizes = config["layers"]
    model = Network(layers_sizes, X_validation.shape[1])

    # Load parameters
    load_model(model, "mlp.safetensors")

    # Evaluate
    validation_loss, validation_accuracy = evaluate(model, Tensor(X_validation), Tensor(Y_validation))
    print(f"BCE: {validation_loss:4f}")
    print(f"Validation accuracy: {validation_accuracy:.2f}%")
