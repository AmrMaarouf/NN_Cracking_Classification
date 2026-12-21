# NN_Cracking_Classification

Binary concrete crack classification (Cracked vs. Non-Cracked) comparing four neural network families (FFNN, RNN/LSTM, Custom CNN, and Pretrained CNN) trained and evaluated on the same stratified Parquet splits (`train.parquet`, `validation.parquet`, `test.parquet`).

## Folders
- `CNN/`
  - `Amr.ipynb` - 4 custom CNN iterations in TensorFlow/Keras with Optuna hyperparameter tuning and a direct comparison against Moaaz's PyTorch CNN results.
  - `Moaaz.ipynb` - Custom CNN implementation in PyTorch.
- `CNN_pretrained/` - Pretrained CNN / ResNet50 notebooks (`resnet50_crack_classification.ipynb`, `Karizma.ipynb`, `Kero.ipynb`).
- `FFNN/` - Feed-forward neural network baselines (`Roaa.ipynb`, `Rahma.ipynb`).
- `RNN(LSTM)/` - Sequence-based LSTM experiments (`Layla.ipynb`, `Nabiel.ipynb`).
- `git.md` - Git commands reference used by the team.

## Data
All notebooks load the shared manifests in the root directory (`dataset.parquet`, `train.parquet`, `validation.parquet`, `test.parquet`) so every model is evaluated on the same split.
