# IITG.ai Square One — Chess Elo Prediction

**Author:** Arav Gupta  
**Branch:** Mathematics and Computing, IIT Guwahati

## Objective

Predict the Elo ratings of White and Black players using chess game moves and available game information, minimizing Mean Absolute Error (MAE).

## Methodology

### 1. Data Preprocessing
- Removed duplicate game records.
- Handled missing and invalid ratings.
- Normalized game results and time controls.
- Created an 80:20 training-validation split.

### 2. Feature Engineering
- Opening sequences and piece movement patterns.
- Captures, checks, castling and promotions.
- Opening, middlegame and endgame characteristics.
- Material advantage and undefended pieces.
- Stockfish-based centipawn loss, mistake rates and blunder rates.

### 3. Model Architecture
- TF-IDF vectorization of chess move sequences.
- Ridge regression for individual rating estimation.
- Cross-fitted stacking to reduce target leakage.
- CatBoost regression for estimating overall game strength.
- Validation-based blending of the material-enhanced and Stockfish-enhanced models.

## Results

| Model | Validation MAE |
|---|---:|
| Positional features with Stockfish | 177.42 |
| TF-IDF and Ridge stacking | 160.88 |
| Material-enhanced CatBoost | 158.63 |
| Final Stockfish-enhanced ensemble | Approximately 157 |

**Final Kaggle public score:** [Insert exact score]

## Repository Structure

- `task1/solution.ipynb` — Complete implementation and experiments.
- `task1/submission.csv` — Final predicted ratings.
- `task1/requirements.txt` — Python dependencies.

## How to Run

1. Open the notebook in Kaggle.
2. Attach the competition dataset.
3. Install the dependencies specified in `requirements.txt` and Stockfish 16.
4. Run the notebook cells sequentially using a CPU runtime.
5. Download the generated submission CSV.

Stockfish evaluations use sampled positions and a limited search budget to balance prediction quality and computational cost. The number of analyzed training games is determined by the runtime budget.

## Limitations

A single chess game does not fully represent a player's long-term skill. Predictions are particularly challenging for players at extreme rating levels. Limited engine search depth and sampled positions also restrict the precision of move-quality estimates.

AI assistance was used during development, experimentation and code organization.
