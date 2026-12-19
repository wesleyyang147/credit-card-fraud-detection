# credit-card-fraud-detection
A Random Forest project exploring the trade-off between catching credit card fraud and raising false alarms.
# Credit Card Fraud Detection

I’m Wesley, a Grade 10 student exploring how machine learning
can detect fraudulent payments while limiting false alarms.

## What I built
A Random Forest model with 100 decision trees, trained on a
public credit card transaction dataset.

## My experiment
I tested two alert cutoffs on the same test set, which contained
98 fraudulent transactions.

| Alert cutoff | Fraud detected | False alarms |
|---|---:|---:|
| 0.7 | 74 | 2 |
| 0.3 | 83 | 17 |

Lowering the cutoff caught nine additional fraud cases but
flagged 15 more legitimate transactions.

## What I learned
Accuracy alone can be misleading when fraud is rare.
Precision, recall, and false alarms help explain the trade-off.

## Limitations and next steps
Most features are anonymized, making interpretation difficult.
I explored multiple cutoffs on the same test set, so future
improvements need evaluation on fresh, untouched data.

Next, I plan to investigate missed fraud and explore datasets
with more understandable features.

## Tools
Python, pandas, scikit-learn, and Matplotlib.
