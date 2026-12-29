# MyAnimeList Seasonal ETL + EDA + ML Pipeline

This project extends the original Anime Tracker ETL + EDA project with a complete
scikit-learn regression Pipeline that predicts an anime's average MyAnimeList rating.

## Existing Project 1 functionality

- **Extract:** downloads seasonal anime from the MyAnimeList API using Requests,
  validates records with Pydantic, and caches raw JSON in `cache/`.
- **Transform:** cleans data and creates features such as genre count, studio count,
  score category and episode category using Pandas.
- **Load:** saves the transformed dataset to SQLite (`anime_tracker.db`).
- **EDA:** performs six analyses using Pandas and NumPy.
- **Existing analytics website:** `build_site.py` generates `public/index.html`.
  The existing Vercel configuration continues to serve this static website.

## New Project 2 machine-learning functionality

The ML task is a regression problem:

- **Input features:** `year`, `num_episodes`, `genre_count`, `studio_count`,
  `season`, `genres`, and `studios`.
- **Target:** `mean` (the historical average anime rating).
- **Preprocessing:** numerical missing-value imputation and scaling; categorical
  imputation and one-hot encoding.
- **Pipeline:** a `ColumnTransformer` is connected to a `RandomForestRegressor`
  inside one scikit-learn `Pipeline`.
- **Hyperparameter search:** `GridSearchCV` performs five-fold cross-validation
  on training data only.
- **Test evaluation:** a held-out test set is kept out of tuning and used for
  MAE, MSE, RMSE and R².
- **Model saving:** the complete fitted Pipeline is saved with Joblib.
- **Prediction UI:** `app.py` provides a Streamlit interface.

The algorithm, 80/20 split, five-fold CV and evaluation metrics are implementation
choices for this project; the assignment screenshot only requires an end-to-end
scikit-learn Pipeline, cross-validated hyperparameter search and held-out test evaluation.

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Copy `.env.example` to `.env` and add your MyAnimeList Client ID.

## Run the original ETL pipeline and website

```powershell
python main.py
```

Run ETL + website + the original six EDA analyses:

```powershell
python main.py --eda
```

## Train and evaluate Project 2

Run ETL, rebuild the existing analytics website, train the ML model and evaluate it:

```powershell
python main.py --train-ml
```

Alternatively, after the SQLite database has been created:

```powershell
python train.py
python evaluate.py
```

Training creates:

- `models/anime_rating_model.joblib`
- `results/held_out_test_data.csv`
- `results/best_parameters.json`
- `results/model_info.json`

Evaluation creates:

- `results/evaluation_metrics.json`

The held-out test rows are saved by the training script so the evaluation script
uses the exact same test split. Do not use this test set to tune hyperparameters.

## Make a prediction from Python

After training:

```powershell
python predict.py
```

The example in `predict.py` is illustrative. Replace its feature values with
characteristics for the anime you want to estimate.

## Run the prediction web app locally

After training and evaluating:

```powershell
streamlit run app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`.

The original static analytics site remains available at `public/index.html`.
The Streamlit prediction app is a separate web app and can be deployed separately
(for example, through Streamlit Community Cloud). Do not confuse the static Vercel
analytics page with the Python-backed prediction app.

## Important limitations

- The model predicts a rating estimate from historical patterns; it cannot guarantee
  an actual future audience rating.
- `score_category` and `is_highly_rated` are excluded from model inputs because
  they are calculated from the target rating and would cause target leakage.
- The saved model is trained on the dataset available at training time. Retrain it
  after collecting materially new data.
- Prediction quality depends on the quantity, quality and representativeness of
  historical anime records.

## Deployment

The original Vercel static analytics website is still generated in `public/` and
served using the existing `vercel.json`. Commit the updated `public/index.html`
when you want to publish refreshed analytics.

The Streamlit prediction app is deployed separately. Before deployment, train the
model and ensure `models/anime_rating_model.joblib` is available to the deployed
app. Keep `.env` and all API credentials private.


## Project 3: PyTorch + MLflow

Project 3 extends the existing Anime Tracker and keeps its MyAnimeList data
collection, Pandas transformation, SQLite database, analytics website, and
Streamlit prediction interface. It adds a PyTorch neural-network regression
model and MLflow experiment tracking.

### What was added

- **PyTorch model:** a small feed-forward neural network predicts the existing
  target column `mean` (MyAnimeList average rating).
- **Same project data:** uses `year`, `num_episodes`, `genre_count`,
  `studio_count`, `season`, `genres`, and `studios` from `anime_seasonal`.
- **Preprocessing:** numeric median imputation and scaling; categorical
  imputation and one-hot encoding. The preprocessor is fitted on training data,
  not on the held-out test data.
- **Tuning:** Optuna runs 10 trials and searches learning rate, hidden-layer
  size, batch size, and number of training epochs. Each trial is logged as a
  separate MLflow run. The configuration with the lowest validation MAE is
  selected; the held-out test set is not used during tuning.
- **Evaluation:** uses a held-out test partition only after model selection and
  records MAE, MSE, RMSE, and R².
- **MLflow:** records every Optuna trial, hyperparameters, validation/test metrics,
  the final PyTorch model, preprocessing artifact, and model metadata.
- **Streamlit:** uses the Project 3 PyTorch model for predictions once it exists.
  The original Project 2 scikit-learn model remains as a fallback.

### Install and run Project 3 (Windows PowerShell)

Use the same project virtual environment. Install the updated requirements:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

First make sure the existing ETL database exists. If it does not, copy
`.env.example` to `.env`, add the MyAnimeList Client ID, and run:

```powershell
python main.py
```

Train, tune, evaluate, and log the PyTorch model:

```powershell
python torch_training.py
```

The same training can be run after the ETL step with:

```powershell
python main.py --train-torch
```

### View MLflow experiments

Keep the terminal in the project folder and run:

```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` in your browser. Select the
`Anime_Rating_PyTorch_Experiments` experiment to inspect the 10 Optuna trial runs,
parameters, validation metrics, the final run, and its model artifact.

### Run the updated prediction app

After training:

```powershell
streamlit run app.py
```

The app uses the PyTorch model when `models/anime_rating_pytorch.pth` and
`models/anime_rating_preprocessor.joblib` exist. If the Project 3 model has not
been trained yet, it can still use the existing Project 2 scikit-learn model.

###  The Project 3 generated files

- `torch_model.py` — PyTorch neural-network architecture.
- `torch_training.py` — data preparation, Optuna objective, final training,
  evaluation, and MLflow logging.
- `optuna_tuning.py` — creates and runs the 10-trial Optuna hyperparameter study.
- `torch_predict.py` — loads the saved PyTorch model for Streamlit predictions.
- `mlflow_config.py` — local model, metrics, and MLflow tracking paths.
- `models/anime_rating_pytorch.pth` — final PyTorch model weights and dimensions.
- `models/anime_rating_preprocessor.joblib` — fitted feature preprocessor.
- `results/pytorch_evaluation_metrics.json` — held-out test metrics.
- `results/pytorch_model_info.json` — selected parameters and model metadata.
- `mlruns/` — local MLflow experiment history and logged model artifacts.

Keep `.env` private. The `mlruns/` directory can become large; it is local
experiment history and does not need to be committed for the Streamlit app.
