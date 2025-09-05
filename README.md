# Microbiomap

## Environment Setup

1. **Clone the repository**  
   ```bash
   git clone <your-repo-url>
   cd microbiomap
   ```

2. **Create a virtual environment (optional but recommended)**  
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```
   *If you don't have a `requirements.txt`, install the main dependencies manually:*
   ```bash
   pip install torch numpy pandas scikit-learn tqdm pyyaml
   ```

## Training Usage

1. **Prepare your config file**  
   Write a YAML config file (see `example_config.yaml` for structure).

2. **Run training**  
   ```bash
   python src/train_mtm.py --config path/to/your_config.yaml
   ```

   - The config file should specify all paths and hyperparameters.
   - The script will automatically select CUDA or MPS if available.

3. **Interrupt Handling**  
   - If you interrupt training (Ctrl+C), a checkpoint will be saved automatically.

## Notes

- Training and validation data should be in Parquet format and pre-normalized.
- Logs are saved in the `logs/` directory.
- Model checkpoints are saved in the `checkpoints/` directory.

