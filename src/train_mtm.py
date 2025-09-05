# train_mtm.py
import os
import torch
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import logging
from datetime import datetime
from tqdm import tqdm
import argparse
import yaml

from mtm_ops import mask_taxa, build_knn_graph_from_train
from loss import WeightedMSELoss, MagnitudeWeightedMSELoss, BalancedMSELoss
from datasets import ParquetMatrixIterableDataset

# --------------------
# Config
# --------------------
def load_config():
    """
    Parse command line arguments and load YAML config.

    Returns
    -------
    dict
        Configuration dictionary loaded from YAML file.
    """
    parser = argparse.ArgumentParser(description="Train MTM model")
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    return config

config = load_config()

MODEL_TYPE = config["MODEL_TYPE"]
USE_METADATA = config.get("USE_METADATA", False)
SAVE_PATH = config.get("SAVE_PATH", "checkpoints")
EPOCHS = config.get("EPOCHS", 50)
BATCH_SIZE = config.get("BATCH_SIZE", 64)
LR = config.get("LR", 1e-3)
MASK_RATIO = config.get("MASK_RATIO", 0.2)
HIDDEN_DIM = config.get("HIDDEN_DIM", 256)
SEED = config.get("SEED", 42)

TAXA_TRAIN_PARQUET = config["TAXA_TRAIN_PARQUET"]
TAXA_VAL_PARQUET = config["TAXA_VAL_PARQUET"]
META_TRAIN_PARQUET = config.get("META_TRAIN_PARQUET", None)
META_VAL_PARQUET = config.get("META_VAL_PARQUET", None)
INDEX_COL_NAME = config.get("INDEX_COL_NAME", None)

LOSS_TYPE = config.get("LOSS_TYPE", "weighted")
ZERO_WEIGHT = config.get("ZERO_WEIGHT", 0.5)
NONZERO_WEIGHT = config.get("NONZERO_WEIGHT", 1.0)
MW_A = config.get("MW_A", 0.1)
MW_B = config.get("MW_B", 0.9)
MW_GAMMA = config.get("MW_GAMMA", 1.0)
BINS = config.get("BINS", 20)
MIN_COUNT = config.get("MIN_COUNT", 1.0)
POW = config.get("POW", 1.0)

KNN_TOPK = config.get("KNN_TOPK", 10)
GRAPH_CALIB_MAX_ROWS = config.get("GRAPH_CALIB_MAX_ROWS", 20000)

# Device selection and backend printout
print("PyTorch available backends:")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  MPS available: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using device: CUDA")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: MPS")
else:
    raise RuntimeError("No supported device backend found (CUDA or MPS required).")

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(SAVE_PATH, exist_ok=True)

# Logging setup
os.makedirs('logs', exist_ok=True)
log_file = f"logs/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

def iterate_minibatches_from_loader(loader, use_meta: bool):
    """
    Yield minibatches from a DataLoader.

    Parameters
    ----------
    loader : DataLoader
        DataLoader yielding batches.
    use_meta : bool
        Whether to yield metadata along with taxa data.

    Yields
    ------
    tuple or ndarray
        (taxa, metadata) if use_meta else taxa.
    """
    for batch in loader:
        if use_meta:
            xb, mb = batch
            yield xb, mb
        else:
            xb = batch
            yield xb

def build_criterion_from_stream(loss_type: str,
                                train_loader: DataLoader,
                                use_meta: bool):
    """
    Build loss criterion, possibly using a streaming sample for bin edges.

    Parameters
    ----------
    loss_type : str
        Loss type ("weighted", "magnitude", "balanced").
    train_loader : DataLoader
        Loader for training data.
    use_meta : bool
        Whether metadata is used.

    Returns
    -------
    nn.Module
        Loss criterion.
    """
    """
    For 'balanced' loss we need bin edges; derive min/max from a sample of y_true (X).
    """
    if loss_type == "weighted":
        return WeightedMSELoss(zero_weight=ZERO_WEIGHT, nonzero_weight=NONZERO_WEIGHT, reduction="mean")
    if loss_type == "magnitude":
        return MagnitudeWeightedMSELoss(a=MW_A, b=MW_B, gamma=MW_GAMMA, reduction="mean")

    # Balanced: estimate min/max from streaming sample
    collected = []
    rows_collected = 0
    for batch in train_loader:
        xb = batch[0] if use_meta else batch
        collected.append(xb)
        rows_collected += xb.shape[0]
        if rows_collected >= GRAPH_CALIB_MAX_ROWS:
            break
    y = np.concatenate(collected, axis=0)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    if y_min == y_max:
        y_max = y_min + 1e-6
    edges = torch.linspace(y_min, y_max, steps=BINS + 1, device=device, dtype=torch.float32)
    return BalancedMSELoss(bin_edges=edges, reduction="mean", min_count=MIN_COUNT, pow=POW)

def loss_on_mask(criterion, y_pred: torch.Tensor, y_true: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
    """
    Compute loss only on masked positions.

    Parameters
    ----------
    criterion : nn.Module
        Loss criterion.
    y_pred : torch.Tensor
        Predicted values.
    y_true : torch.Tensor
        Ground truth values.
    mask_bool : torch.Tensor
        Boolean mask (True for masked positions).

    Returns
    -------
    torch.Tensor
        Scalar loss.
    """
    m = mask_bool.bool()
    if m.sum().item() == 0:
        return (y_pred - y_true).detach().new_zeros(())
    return criterion(y_pred[m], y_true[m])

def collect_sample_for_graph(train_loader: DataLoader, use_meta: bool, max_rows: int) -> np.ndarray:
    """
    Collect up to max_rows rows from a streaming train loader for kNN graph construction.

    Parameters
    ----------
    train_loader : DataLoader
        Loader for training data.
    use_meta : bool
        Whether metadata is used.
    max_rows : int
        Maximum number of rows to collect.

    Returns
    -------
    np.ndarray
        Collected taxa matrix.
    """
    chunks = []
    rows = 0
    for batch in train_loader:
        xb = batch[0] if use_meta else batch
        chunks.append(xb)
        rows += xb.shape[0]
        if rows >= max_rows:
            break
    return np.concatenate(chunks, axis=0)

def create_loader(is_train: bool, use_metadata: bool, index_col_name: str = None):
    """
    Create a DataLoader for train or validation set.

    Parameters
    ----------
    is_train : bool
        If True, create loader for training data; else for validation data.
    use_metadata : bool
        Whether to include metadata.
    index_col_name : str or None
        Column name to drop, if any.

    Returns
    -------
    DataLoader
        DataLoader for the requested split.
    """
    parquet_file = TAXA_TRAIN_PARQUET if is_train else TAXA_VAL_PARQUET
    meta_file = META_TRAIN_PARQUET if is_train else META_VAL_PARQUET
    cols_to_drop = [index_col_name] if index_col_name else None
    
    dataset = ParquetMatrixIterableDataset(
        taxa_parquet=parquet_file,
        meta_parquet=(meta_file if use_metadata else None),
        batch_size=BATCH_SIZE,
        taxa_drop_cols=cols_to_drop,
        meta_drop_cols=cols_to_drop,
    )
    return DataLoader(dataset, batch_size=None, num_workers=0)

def process_batch(batch_data, use_metadata: bool, mask_ratio: float, device: torch.device):
    """
    Convert batch data to tensors and apply masking.

    Parameters
    ----------
    batch_data : tuple or ndarray
        Batch data from DataLoader.
    use_metadata : bool
        Whether metadata is included.
    mask_ratio : float
        Ratio of entries to mask.
    device : torch.device
        Device to move tensors to.

    Returns
    -------
    tuple
        (taxa_tensor, masked_taxa_tensor, mask_tensor, metadata_tensor)
    """
    if use_metadata:
        taxa_matrix, metadata_matrix = batch_data
    else:
        taxa_matrix = batch_data
        metadata_matrix = None

    # Mask and convert to tensors
    taxa_numpy = taxa_matrix.numpy()
    masked_taxa_matrix, mask_boolean_matrix = mask_taxa(taxa_numpy, mask_ratio)
    
    # Convert to tensors
    taxa_tensor = taxa_matrix.to(device)
    masked_taxa_tensor = torch.from_numpy(masked_taxa_matrix).to(device)
    mask_tensor = torch.from_numpy(mask_boolean_matrix).to(device)
    metadata_tensor = torch.from_numpy(metadata_matrix).to(device) if metadata_matrix is not None else None
    
    return taxa_tensor, masked_taxa_tensor, mask_tensor, metadata_tensor

def model_forward(model, masked_taxa, edge_index, metadata, model_type, use_metadata):
    """
    Unified model forward pass for all model types.

    Parameters
    ----------
    model : nn.Module
        The model.
    masked_taxa : torch.Tensor
        Masked taxa input.
    edge_index : torch.Tensor or None
        Edge index for graph models.
    metadata : torch.Tensor or None
        Metadata input.
    model_type : str
        Model type ("mlp", "resnet", "sgc").
    use_metadata : bool
        Whether metadata is used.

    Returns
    -------
    torch.Tensor
        Model output.
    """
    if use_metadata:
        if model_type == "sgc":
            return model(masked_taxa, edge_index, metadata)
        return model(masked_taxa, metadata)
    if model_type == "sgc":
        return model(masked_taxa, edge_index)
    return model(masked_taxa)

def main():
    """
    Main training loop for MTM model.

    Loads data, builds model, trains, validates, and saves checkpoints.
    Handles keyboard interrupts by saving a partial checkpoint.
    """
    # --------------------
    # Streaming datasets
    # --------------------
    taxa_drop = [INDEX_COL_NAME] if INDEX_COL_NAME else None
    meta_drop = [INDEX_COL_NAME] if INDEX_COL_NAME else None

    train_dataset = ParquetMatrixIterableDataset(
        taxa_parquet=TAXA_TRAIN_PARQUET,
        meta_parquet=(META_TRAIN_PARQUET if USE_METADATA else None),
        batch_size=BATCH_SIZE,
        taxa_drop_cols=taxa_drop,
        meta_drop_cols=meta_drop,
    )
    val_dataset = ParquetMatrixIterableDataset(
        taxa_parquet=TAXA_VAL_PARQUET,
        meta_parquet=(META_VAL_PARQUET if USE_METADATA else None),
        batch_size=BATCH_SIZE,
        taxa_drop_cols=taxa_drop,
        meta_drop_cols=meta_drop,
    )

    # Use pin_memory=False for MPS; num_workers=0 for deterministic iteration
    train_loader = DataLoader(train_dataset, batch_size=None, num_workers=0)
    
    # Peek a single batch to infer dims
    first_batch = next(iter(train_loader))
    if USE_METADATA:
        xb0, mb0 = first_batch
        number_of_taxa = xb0.shape[1]
        metadata_dimension = mb0.shape[1]
    else:
        xb0 = first_batch
        number_of_taxa = xb0.shape[1]
        metadata_dimension = 8  # fallback if needed by API

    # Graph for SGConv: build from a streaming sample
    if MODEL_TYPE == "sgc":
        sample_for_graph = collect_sample_for_graph(train_loader, USE_METADATA, GRAPH_CALIB_MAX_ROWS)
        edge_index = build_knn_graph_from_train(sample_for_graph, topk=KNN_TOPK, use_abs=True).to(device)
    else:
        edge_index = None

    # --------------------
    # Build model
    # --------------------
    if MODEL_TYPE == "mlp" and not USE_METADATA:
        from models.mlp import MLP_MTM
        model = MLP_MTM(input_dim=number_of_taxa, hidden_dim=HIDDEN_DIM)
    elif MODEL_TYPE == "mlp" and USE_METADATA:
        from models.mlp import MLPWithMetadata_MTM
        model = MLPWithMetadata_MTM(input_dim_taxa=number_of_taxa, input_dim_meta=metadata_dimension, hidden_dim=HIDDEN_DIM)
    elif MODEL_TYPE == "resnet" and not USE_METADATA:
        from models.resnet import ResNet_MTM
        model = ResNet_MTM(input_dim=number_of_taxa, hidden_dim=HIDDEN_DIM, n_blocks=3, dropout=0.1)
    elif MODEL_TYPE == "resnet" and USE_METADATA:
        from models.resnet import ResNetWithMetadata_MTM
        model = ResNetWithMetadata_MTM(input_dim_taxa=number_of_taxa, input_dim_meta=metadata_dimension,
                                       hidden_dim=HIDDEN_DIM, n_blocks_taxa=3, n_blocks_meta=2, dropout=0.1)
    elif MODEL_TYPE == "sgc" and not USE_METADATA:
        from models.sgc import SGConv_MTM
        model = SGConv_MTM(n_taxa=number_of_taxa, hidden_dim=64, k_hops=2, dropout=0.1)
    elif MODEL_TYPE == "sgc" and USE_METADATA:
        from models.sgc import SGConvWithMetadata_MTM
        model = SGConvWithMetadata_MTM(n_taxa=number_of_taxa, meta_dim=metadata_dimension, hidden_dim=64, meta_hidden=64, k_hops=2, dropout=0.1)
    else:
        raise ValueError("Invalid MODEL_TYPE/USE_METADATA combination")

    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Build criterion (stream-aware)
    # Use a fresh loader because we consumed from train_loader already
    train_loader_for_loss = DataLoader(ParquetMatrixIterableDataset(
        taxa_parquet=TAXA_TRAIN_PARQUET,
        meta_parquet=(META_TRAIN_PARQUET if USE_METADATA else None),
        batch_size=BATCH_SIZE,
        taxa_drop_cols=[INDEX_COL_NAME] if INDEX_COL_NAME else None,
        meta_drop_cols=[INDEX_COL_NAME] if INDEX_COL_NAME else None,
    ), batch_size=None, num_workers=0)
    criterion = build_criterion_from_stream(LOSS_TYPE, train_loader_for_loss, USE_METADATA)

    # --------------------
    # Training
    # --------------------
    logging.info(f"Starting training: {MODEL_TYPE} model {'with' if USE_METADATA else 'without'} metadata")
    logging.info(f"Loss type: {LOSS_TYPE}")
    
    try:
        epoch_pbar = tqdm(range(1, EPOCHS + 1), desc="Epochs")
        for epoch in epoch_pbar:
            model.train()
            losses = []

            train_loader_epoch = create_loader(is_train=True, use_metadata=USE_METADATA, index_col_name=INDEX_COL_NAME)
            batch_pbar = tqdm(iterate_minibatches_from_loader(train_loader_epoch, USE_METADATA),
                             desc=f"Train E{epoch}", leave=False)
            
            for batch in batch_pbar:
                taxa_tensor, masked_taxa_tensor, mask_tensor, metadata_tensor = \
                    process_batch(batch, USE_METADATA, MASK_RATIO, device)

                optimizer.zero_grad()
                output = model_forward(model, masked_taxa_tensor, edge_index, metadata_tensor, MODEL_TYPE, USE_METADATA)
                loss = loss_on_mask(criterion, output, taxa_tensor, mask_tensor)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                batch_pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            # -------------------- Validation (streaming) -------------------- #
            model.eval()
            val_losses = []
            with torch.no_grad():
                val_loader_epoch = create_loader(is_train=False, use_metadata=USE_METADATA, index_col_name=INDEX_COL_NAME)
                val_pbar = tqdm(iterate_minibatches_from_loader(val_loader_epoch, USE_METADATA),
                               desc=f"Val E{epoch}",
                               leave=False)
                
                for batch in val_pbar:
                    taxa_tensor, masked_taxa_tensor, mask_tensor, metadata_tensor = \
                        process_batch(batch, USE_METADATA, MASK_RATIO, device)
                    
                    output_val = model_forward(model, masked_taxa_tensor, edge_index, metadata_tensor, MODEL_TYPE, USE_METADATA)
                    val_loss = loss_on_mask(criterion, output_val, taxa_tensor, mask_tensor).item()
                    val_losses.append(val_loss)
                    val_pbar.set_postfix({'loss': f'{val_loss:.4f}'})

            # Epoch summary
            train_loss = np.mean(losses)
            val_loss = np.mean(val_losses)
            epoch_pbar.set_postfix({
                'train_loss': f'{train_loss:.4f}',
                'val_loss': f'{val_loss:.4f}'
            })
            logging.info(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    except KeyboardInterrupt:
        logging.warning("KeyboardInterrupt detected! Saving model checkpoint before exiting...")
        # Save partial model state
        save_name = f"{MODEL_TYPE}{'_meta' if USE_METADATA else ''}_mtm_{LOSS_TYPE}_INTERRUPTED.pt"
        save_path = os.path.join(SAVE_PATH, save_name)
        torch.save({
            "state_dict": model.state_dict(),
            "model_type": MODEL_TYPE,
            "use_metadata": USE_METADATA,
            "n_taxa": number_of_taxa,
            "meta_dim": metadata_dimension if USE_METADATA else 0,
            "hidden_dim": HIDDEN_DIM,
            "loss_type": LOSS_TYPE,
            "final_train_loss": float(np.mean(losses)) if losses else None,
            "final_val_loss": float(np.mean(val_losses)) if 'val_losses' in locals() and val_losses else None
        }, save_path)
        logging.info(f"Interrupted model saved to {save_path}")
        print(f"Interrupted model saved to {save_path}")
        return

    # Final summary and save
    save_name = f"{MODEL_TYPE}{'_meta' if USE_METADATA else ''}_mtm_{LOSS_TYPE}.pt"
    save_path = os.path.join(SAVE_PATH, save_name)
    
    logging.info("Training completed")
    logging.info(f"Final train loss: {train_loss:.4f}")
    logging.info(f"Final validation loss: {val_loss:.4f}")
    logging.info(f"Saving model to {save_path}")

    torch.save({
        "state_dict": model.state_dict(),
        "model_type": MODEL_TYPE,
        "use_metadata": USE_METADATA,
        "n_taxa": number_of_taxa,
        "meta_dim": metadata_dimension if USE_METADATA else 0,
        "hidden_dim": HIDDEN_DIM,
        "loss_type": LOSS_TYPE,
        "final_train_loss": float(train_loss),
        "final_val_loss": float(val_loss)
    }, save_path)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()