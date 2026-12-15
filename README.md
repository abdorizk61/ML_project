# End-to-End Machine Learning Project

A four-part university project for numerical prediction, flower-image classification, English and Arabic news classification, and a Streamlit inference interface. Training and evaluation are documented in Jupyter notebooks; the app loads saved model artifacts and does not retrain on startup.

**GitHub repository:** [abdorizk61/ML_project](https://github.com/abdorizk61/ML_project)

**Team:** member names and student IDs are intentionally left for the team to provide.

## Project results

| Part | Task and current supported models | Test-set result |
|---|---|---|
| A, numerical | Car price regression: Linear Regression (`raw` & `log1p`), Ridge, NumPy GD, KNN, Decision Tree, Random Forest, Gradient Boosting, Voting, Stacking | Validation-selected **Linear Regression (`log1p` target)**: Val MAE 142,419.45; Test MAE 144,221.02, RMSE 304,581.55, R² 0.7120. Best raw-target ensemble (Voting): Test MAE 151,964.32, R² 0.6055. |
| B, images | Five-class flower recognition, Logistic Regression, KNN, K-Means | Logistic Regression: accuracy 0.6265, macro-F1 0.6196. KNN: accuracy 0.5494, macro-F1 0.5394. K-Means mapped accuracy: 0.2840. |
| C, text | English BBC: Logistic Regression and LinearSVC. Arabic SANAD: Logistic Regression and LinearSVC. | English: both models accuracy 0.9713 and macro-F1 0.9697. Arabic Logistic Regression: accuracy 0.9730, macro-F1 0.9730. Arabic LinearSVC: accuracy 0.9778, macro-F1 0.9778. |
| D, interface | Streamlit app for car prices, flowers, English news, and Arabic news | Uses saved artifacts; no training is performed in the app. |

Part B K-Means is unsupervised clustering. Its mapped accuracy is shown for context and is not directly equivalent to supervised classification accuracy. Full metrics, tuning details, and limitations are in [`submission/ML_Project_Final_Report.md`](submission/ML_Project_Final_Report.md) and [`submission/FINAL_SUBMISSION_CHECKLIST.md`](submission/FINAL_SUBMISSION_CHECKLIST.md).

**Bonus work:** Part A includes Voting and Stacking Regressors plus a NumPy gradient-descent regressor (`0.7115` Test R², matching scikit-learn's `0.7120`). Part C includes a NumPy softmax classifier evaluated on the real BBC corpus (0.9841 test accuracy, 0.9834 macro-F1 under its separate preprocessing workflow).

## Repository structure

```text
app.py                              Streamlit inference app
part_a_numerical/                   EDA, regression, comparison, ensemble notebooks
part_b_images/                      Image preprocessing, KNN/K-Means, comparison notebooks
part_c_text/                       English and Arabic preprocessing, SVM and comparison notebooks
data/                               Car, BBC and SANAD data plus processed splits
models/                             Saved preprocessors, models and evaluation artifacts
docs/                               Existing plots and project diagnostics
submission/                         Final report, cover sheet, comparison, and checklist
requirements.txt                    Runtime and notebook dependencies
```

The flower image archive is not committed because it is large and is excluded by `.gitignore`. Saved flower models are committed, so image inference in the app only needs an uploaded image. To rerun image-training notebooks, download the [Flowers Recognition dataset](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) and place its five class directories under `data/archive (1)/flowers/`:

```text
data/archive (1)/flowers/daisy/
data/archive (1)/flowers/dandelion/
data/archive (1)/flowers/rose/
data/archive (1)/flowers/sunflower/
data/archive (1)/flowers/tulip/
```

## Setup

Use Python 3.12, which matches the saved scikit-learn artifacts.

```bash
git clone https://github.com/abdorizk61/ML_project.git
cd ML_project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
```

The NLTK downloads provide English and Arabic stopwords and English lemmatization data. The app does not need NLTK tokenizers.

## Run the application

```bash
streamlit run app.py
```

The app exposes car-price prediction, flower-image prediction, and a text section with a language selector. Both English and Arabic text offer Logistic Regression and Linear SVM. If an uploaded image or text is invalid or empty, the app displays an input error.

## Run notebooks

Start Jupyter from the repository root:

```bash
jupyter lab
```

Run notebooks in numbered order within each part. Part A Notebook 04 is the current validation-based model comparison. Part C Notebook 02 tunes LinearSVC on validation macro-F1; Notebook 03 compares the saved English models on the same held-out test rows. The flower training notebooks require the separately downloaded image archive.

## Data sources

- CarDekho used-car data: [Kaggle vehicle dataset](https://www.kaggle.com/nehalbirla/vehicle-dataset-from-cardekho)
- Flowers Recognition: [Kaggle image dataset](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- BBC News: [Kaggle BBC News Archive](https://www.kaggle.com/hgultekin/bbcnewsarchive)
- SANAD Arabic news corpus: [original dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6700340/)

Dataset records included in this repository are described by their local file names and notebook metadata; independent source-file provenance checks were not performed.

## Known limitations

- The flower training archive is excluded from Git; reproducing Part B training requires downloading it separately.
- Flower supervised test accuracy is moderate, and K-Means mapped accuracy is low.
- Arabic text classification supports both Logistic Regression and LinearSVC trained on the 21,000-article SANAD corpus (`part_c_text/01_arabic_text_preprocessing_logistic.ipynb` and `part_c_text/02_arabic_linear_svm_and_comparison.ipynb`).
- Metrics are from the recorded seeded splits and saved artifacts. Earlier notebook exploration may have inspected the test set; these are not claimed to be a newly collected blind benchmark.
- The university cover sheet still needs the team to type member IDs and Arabic names and add handwritten signatures.
