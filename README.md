# CodeAlpha Machine Learning Tasks

Machine-learning tasks covering regression, classification, and deep learning.

| Project | Task | Approach | Result |
|---|---|---|---|
| [Car_Price_Prediction](Car_Price_Prediction/) | Predict used-car selling price | Regression on `car data.csv` | See notebook |
| [Iris-Flower-Classification-RandomForest](Iris-Flower-Classification-RandomForest/) | Classify iris species | scikit-learn Random Forest | 95.56% test accuracy |
| [Leaf Disease prediction](Leaf%20Disease%20prediction/) | Classify leaf images (Healthy / Powdery / Rust) | Keras CNN + Flask app | 91.33% test accuracy |
| [Sales_prediction](Sales_prediction/) | Predict sales from advertising spend | Regression on `Advertising.csv` | See notebook |

## Highlights

- **Iris** — updated notebook with EDA, pairplot, 70/30 split, classification
  report, and feature-importance plot; outputs and plots preserved. See the
  project [README](Iris-Flower-Classification-RandomForest/README.md).
- **Leaf Disease** — CNN trained on 224×224 images (1,322 train / 60 validation
  / 150 test), portable `kagglehub` dataset paths, and a Flask app for image
  upload and prediction. The old notebook outputs (which contained local paths)
  were cleared, and `app.py` was fixed to resize inputs to 224×224. See the
  project [README](Leaf%20Disease%20prediction/README.md).
- **Car Price** and **Sales** projects are included as originally submitted.

## Repository notes

- Model weights (`*.h5`, ~118 MB) are not committed; train them with the
  notebooks or point the Leaf Flask app at your own file with `MODEL_PATH`.
- Virtual environments, `__pycache__`, `uploads/`, archives, and IDE folders are
  ignored via `.gitignore`.
- Each project folder has its own `README.md` and `requirements.txt`.
