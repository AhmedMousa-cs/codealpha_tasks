# Iris Flower Classification (Random Forest)

A complete scikit-learn pipeline that classifies iris flowers into three
species — **Setosa**, **Versicolor**, and **Virginica** — using a Random Forest
classifier.

## Files

```
Iris_Flower_Classification_RandomForest.ipynb   # notebook with outputs and plots
requirements.txt
```

## Dataset

The Iris dataset bundled with scikit-learn (`load_iris`): 150 samples, 4
numerical features (sepal length, sepal width, petal length, petal width), and
3 balanced species.

## Pipeline

- Loads the dataset into a pandas DataFrame and inspects it (`head`).
- Visualizes feature relationships with a Seaborn pairplot.
- Splits the data 70/30 with `random_state=1`.
- Trains `RandomForestClassifier(random_state=1)`.
- Reports accuracy and a classification report on the test set.
- Plots feature importance — petal length and petal width are the strongest
  predictors.

**Result:** test accuracy **95.56%** (`0.9556`). The notebook's outputs and
plots are preserved.

## Run

```bash
pip install -r requirements.txt
jupyter lab
```

Open `Iris_Flower_Classification_RandomForest.ipynb` and run the cells in
order.

## Notes

- The notebook file was renamed to a filesystem-friendly name (the previous
  name had a trailing space before `.ipynb`); the pipeline itself is unchanged.
- The earlier empty `requirements.txt` now lists the actual dependencies.
