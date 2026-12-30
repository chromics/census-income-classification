# Census income classification

How much does model choice matter when predicting whether annual income exceeds $50,000? This project compares a Random Forest trained on one-hot encoded features with CatBoost trained on the original categorical columns.

On a public split of the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult), CatBoost achieved **87.06% validation accuracy** and an **F1 score of 0.6971** for the higher-income class.

[Read the CS303 project report (PDF)](report.pdf) for the original course experiment, feature rankings and hyperparameter analysis. The report uses the course split described below.

## Run the comparison

Use Python 3.10 in a virtual environment. From the repository root, install the dependencies and download [adult.data](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data) into a new `data/` directory.

```bash
python -m pip install -r requirements.txt
mkdir data
curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data -o data/adult.data
python train.py
```

In Windows PowerShell, use `curl.exe` for the download. Run `python train.py --sweep` to also vary forest size, tree depth and learning rate. Each run replaces the previous output files.

| File under `outputs/` | Contents |
| --- | --- |
| `validation.csv` | Accuracy, positive-class F1, ROC AUC and fit time for each configuration |
| `*_importance.csv` | Ranked features for each main model |
| `*_testlabel.txt` | Binary predictions on the reserved rows, one per line |

## Public data results

| Model | Accuracy | F1 | ROC AUC |
| --- | ---: | ---: | ---: |
| Random Forest | 85.76% | 0.6542 | 0.9120 |
| CatBoost | 87.06% | 0.6971 | 0.9210 |

[train.py](train.py) reserves 30% of the 32,561 rows for prediction, then splits the remaining 22,792 rows 80/20 for training and validation. Both splits use seed 42. Missing category markers become `Unknown`. The forest encoder learns categories from training rows only and ignores unseen categories during inference.

The forest uses 100 trees with maximum depth 15. CatBoost uses depth 6 and a learning rate of 0.05, with up to 1,000 iterations and early stopping after 50 rounds without validation improvement. Because validation guides early stopping and parameter selection, these figures describe validation performance. An independent test would be needed to estimate generalization after tuning.

Capital gain and relationship were the two highest-ranked CatBoost features in this run. The forest ranks individual indicator columns, so its feature rankings are difficult to compare directly with CatBoost's. Feature importance describes predictive associations and cannot establish causality.

## Original CS303 experiment

The original course split produced 86.14% validation accuracy for Random Forest and 87.19% for CatBoost. A rerun with this repository's preprocessing and dependencies yielded 86.51% and 87.19%, respectively. The public split above uses a different row assignment.

To use the original format, run `python train.py --data PATH_TO_FOLDER` with headered `traindata.csv` and `testdata.csv` in UCI column order and a headerless `trainlabel.txt` containing one binary label per row. If `adult.data` is present it takes precedence.

## Data and limitations

Source: Becker and Kohavi, [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository. Data is downloaded separately. The dataset includes sensitive demographic attributes and historical income patterns. This educational comparison does not evaluate fairness across groups and should not be used for individual eligibility decisions.
